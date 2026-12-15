//! Superdirective beams towards regions, for any layout of microphones.
//!
//! One stage on the stage protocol, the `brenn_stage` crate:
//! [`SuperdirectiveBeams`] steers beams at [`crate::region::Region`]s in
//! a [`crate::array::Layout`]'s frame, each beam a filter per microphone
//! designed from a model of the noise field that depends on the layout and
//! on a [`crate::calibration::Calibration`] of the microphones alone. It
//! learns nothing from the audio. Channels are the layout's microphones,
//! microphone `m` being channel `m`. It reads each region's centre through
//! [`crate::array::Layout::arrivals`] and never its width, and
//! [`SuperdirectiveBeams::regions`] hands each back as given, width
//! included.
//!
//! **Clocks.** One input stream, so one clock: every microphone channel is a
//! channel of it, and the layout's frames per metre is frames of that clock
//! at its nominal rate, per metre, taken as stated. The output is on that
//! clock and epoch, frame `n` being what the layout's centre would hear at
//! frame `n`. The stage reads no rate: `half_width`, `lag` and every "cycles
//! per frame" are of that clock, and the hertz figures are at a nominal
//! 16 kHz. Its `lost` is for any frames it will not be given, a loss of known
//! length or a break alike, and takes no index.

use crate::array::{ArrivalError, Layout};
use crate::beam_design::{self, Design};
use crate::calibration::{Calibration, Mismatch};
use crate::filter_bank::{Bank, BankError};
use crate::region::Region;
use brenn_stage::{FrameSink, FrameSource, Span, SpanError, Timing};
use std::fmt;

/// The range of [`SuperdirectiveConfig::half_width`].
const HALF_WIDTH_MIN: usize = 8;
const HALF_WIDTH_MAX: usize = 512;

/// How a [`SuperdirectiveBeams`] designs its filters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuperdirectiveConfig {
    /// Half the length of each microphone's filter about its delay, in frames
    /// of the microphones' clock: 8 to 512. The tested value is 64.
    pub half_width: usize,
    /// The least white noise gain, a power ratio within (0, 1], relative to
    /// the level towards the region, `L`, as [`SuperdirectiveBeams`] states
    /// it. The tested value is 0.1, −10 dB.
    pub min_white_noise_gain: f32,
}

/// Why a [`SuperdirectiveBeams`] refused its configuration, an operation or
/// its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuperdirectiveError {
    /// No region was given.
    NoRegions,
    /// `half_width` is not within 8 to 512.
    HalfWidthOutOfRange { half_width: usize },
    /// `min_white_noise_gain` is not within (0, 1].
    FloorOutOfRange,
    /// A calibration of `got` microphones on a layout of `expected`.
    CalibrationMics { expected: usize, got: usize },
    /// A calibration at `got` grid points where the stage's is at
    /// `expected`.
    CalibrationPoints { expected: usize, got: usize },
    /// The layout refused the region of beam `beam`.
    Region { beam: usize, error: ArrivalError },
    /// Beam `beam` was named where there are `beams`.
    BeamOutOfRange { beam: usize, beams: usize },
    /// The microphones have `got` channels where the layout has `expected`.
    MicCount { expected: usize, got: usize },
    /// The output has `got` channels where the stage writes `expected`.
    OutputCount { expected: usize, got: usize },
    /// A span does not continue, the microphones do not hold it, or the
    /// output has no room for the frames to be written: indices of the
    /// microphones' clock.
    Span(SpanError),
    /// A microphone sample is NaN or infinite.
    NonFinite,
}

impl fmt::Display for SuperdirectiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SuperdirectiveError::NoRegions => write!(f, "no region was given"),
            SuperdirectiveError::HalfWidthOutOfRange { half_width } => write!(
                f,
                "half width {half_width} is not within {HALF_WIDTH_MIN} to {HALF_WIDTH_MAX} frames"
            ),
            SuperdirectiveError::FloorOutOfRange => {
                write!(f, "the least white noise gain is not within (0, 1]")
            }
            SuperdirectiveError::CalibrationMics { expected, got } => write!(
                f,
                "a calibration of {got} microphones where there are {expected}"
            ),
            SuperdirectiveError::CalibrationPoints { expected, got } => write!(
                f,
                "a calibration at {got} grid points where the stage's is at {expected}"
            ),
            SuperdirectiveError::Region { beam, error } => {
                write!(f, "beam {beam}'s region: {error}")
            }
            SuperdirectiveError::BeamOutOfRange { beam, beams } => {
                write!(f, "beam {beam} where there are {beams}")
            }
            SuperdirectiveError::MicCount { expected, got } => write!(
                f,
                "{got} microphone channels where the layout has {expected}"
            ),
            SuperdirectiveError::OutputCount { expected, got } => {
                write!(f, "{got} output channels where there are {expected}")
            }
            SuperdirectiveError::Span(error) => error.fmt(f),
            SuperdirectiveError::NonFinite => write!(f, "a sample is not finite"),
        }
    }
}

impl std::error::Error for SuperdirectiveError {}

impl From<Mismatch> for SuperdirectiveError {
    fn from(m: Mismatch) -> Self {
        match m {
            Mismatch::Mics { expected, got } => Self::CalibrationMics { expected, got },
            Mismatch::Points { expected, got } => Self::CalibrationPoints { expected, got },
        }
    }
}

impl From<BankError> for SuperdirectiveError {
    fn from(error: BankError) -> SuperdirectiveError {
        match error {
            BankError::MicCount { expected, got } => {
                SuperdirectiveError::MicCount { expected, got }
            }
            BankError::OutputCount { expected, got } => {
                SuperdirectiveError::OutputCount { expected, got }
            }
            BankError::Span(error) => SuperdirectiveError::Span(error),
            BankError::NonFinite => SuperdirectiveError::NonFinite,
        }
    }
}

/// Superdirective beams towards regions, consumed in spans of the
/// microphones' frames.
///
/// **The model.** Frequency `v` is in cycles per frame. For a region the
/// layout gives each microphone `m` an advance `a_m` in frames and a gain
/// `g_m` ([`Layout::arrivals`]), and the [`Calibration`] gives it a response
/// `c_m(v)`, a gain and a phase ([`Calibration::at`]), read for how the
/// microphones differ: `r_m(v) = c_m(v) / ρ(v)`, with
/// `ρ(v) = sqrt((1 / M) Σ_m |c_m(v)|^2)` their root-mean-square gain, so a gain
/// common to every microphone changes nothing. The steering vector is
/// `d_m(v) = r_m(v) g_m exp(+2 pi i v a_m)`. Sound arriving equally from
/// every direction has between microphones `m` and `n`, `t_mn` frames of
/// travel apart, the coherence `G_mn(v) = r_m(v) conj(r_n(v)) sinc(2 v t_mn)`
/// on the microphones as they are. With a loading `e`, the
/// weights `w = (G + e I)^-1 d / (d^H (G + e I)^-1 d)` pass the region at
/// gain 1 (`w^H d = 1`) and put out the least power of that field among the
/// weights that do; their white noise gain `1 / (w^H w)` is how they treat
/// noise independent in each microphone, relative to the level towards the
/// region `L(v) = Σ_m |r_m|^2 g_m^2 / Σ_m g_m^2`: 1 being the nearest
/// microphone alone, and with a calibration the microphones as it states
/// them against their root-mean-square. `L` is 1 with a calibration that
/// states no difference and wherever the region is far. Everything is said
/// of the raw channels: with no loading the weights are those of microphones
/// that match, divided by each microphone's `conj(r_m)`, and a beam's output
/// is the source as a microphone of the array's root-mean-square response
/// would record it. What the microphones have in common is kept, and how they
/// differ is undone; a caller that wants the output as a reference outside
/// the array would record it filters the output by `1 / ρ(v)`.
///
/// **The calibration** is in the weights before they are realised, so the
/// filters carry it and nothing is applied per frame. The filters keep the
/// real part of their taps, so at `v = 0` and `v = 1/2` they realise the
/// real part of the calibrated weights. Microphone `m`'s filter is windowed
/// about `lag + a_m - τ_m`, where `τ_m` is the delay the calibration states
/// for it, in frames of the microphones' clock: the slope of the
/// least-squares line through its stated phases over the whole grid,
/// `τ_m = -(1 / 2 pi) Σ_j (v_j - 1/4) φ_m[j] / Σ_j (v_j - 1/4)^2`, zero where
/// it states no phase. A stated delay, a fraction of a frame or a few
/// frames, either way, is undone whole. A response whose delay varies with
/// frequency is windowed about that one centre, and where its delay strays
/// from it the window weighs the filter unevenly: the pass band ripples by
/// tenths of a dB where the delay varies by a few frames at a `half_width`
/// of 64, and a longer `half_width` lowers that. `lag`, the taps and the
/// timing do not change with the calibration; what of a window passes the
/// taps' ends is cut, and a microphone late by the order of `half_width` is
/// a matter for the caller's alignment, not for a calibration. Its
/// frequencies are cycles per frame of the microphones' clock at its nominal
/// rate.
///
/// [`SuperdirectiveBeams::set_calibration`] designs every beam again from
/// the region it holds, at the call.
///
/// **The loading**, per frequency, with the floor
/// `min_white_noise_gain * L(v)`: `e = 1e-4`, against the model field's mean
/// diagonal of 1, where that meets the floor; the matched weights
/// `d / (d^H d)` where `e = 100` does not; else the loading that meets it,
/// found by 40 halvings of `ln e` and taking the end that meets it. The
/// matched weights' white noise gain, `|d|^2`, is never under `L(v)`, so the
/// white noise gain is at or above the floor at every frequency.
///
/// **The filters.** With `lag = ceil(reach) + half_width` and `N` the
/// smallest power of two at or above `4 * lag`, the weights at
/// `v = k / N`, `k = 0..=N/2`, give microphone `m` the spectrum
/// `conj(w_m) exp(-2 pi i v lag)`, real at `N/2`, whose inverse transform,
/// windowed by `0.5 + 0.5 cos(pi t / half_width)` for `|t| < half_width`
/// about `lag + a_m - τ_m`, `τ_m` the delay the calibration states for the
/// microphone as **The calibration** defines it and zero with a calibration
/// that states no phase, is its filter of `2 * lag + 1` taps. Output frame
/// `n` is `sum_m sum_k h_m[k] x_m[n + lag - k]`. The window keeps the beam's
/// gain towards its region at 1 whatever `half_width` is, to its own band
/// limit, where the calibration states for each microphone a gain and a
/// delay; a calibration whose delay varies with frequency keeps the cost in
/// the pass band that **The calibration** states. A shorter filter costs directivity and white noise gain at the
/// lowest frequencies. The weights are solved in `f64` by Cholesky, the
/// transform is in `f32`.
///
/// **Indices.** Output frame `n` of a beam is what the layout's centre would
/// hear of a source at its region at frame `n`, at the level of the
/// microphone nearest it, through `ρ(v)` under a calibration. Frame `n` is written once microphone frame
/// `n + lag` has been consumed. The first span consumed after construction or
/// [`SuperdirectiveBeams::lost`] anchors the stage, and the first frame
/// written is the anchor's own, the frames before the anchor taken as zero.
///
/// **Timing**: `lag` both ways.
///
/// **No state per beam.** Each beam is a fixed filter over the microphones'
/// frames, kept once for all beams. A region set with
/// [`SuperdirectiveBeams::set_region`] applies to every frame written after
/// the call, the `lag` frames consumed and waiting included. Glue that wants
/// a clean boundary calls [`SuperdirectiveBeams::lost`] first.
///
/// **A beam over a past span** `[s, e)` of microphones glue has retained: a
/// fresh state, or any state after [`SuperdirectiveBeams::lost`];
/// [`SuperdirectiveBeams::set_region`]; [`SuperdirectiveBeams::process`]
/// over `[s - lag, e + lag)`; the frames `[s, e)` of what is written. Where
/// the retained frames end at `e`, [`SuperdirectiveBeams::lost`] writes the
/// tail with zeros after it.
///
/// **The tested setting** is `half_width` 64 and `min_white_noise_gain` 0.1:
/// on four microphones 1.54 frames apart, `lag` 67 and 135 taps. Directivity
/// over the model field, the mean of dB over each band at a nominal 16 kHz,
/// as the tests measure it:
///
/// | look | band | this beam | delay-and-sum | least white noise gain |
/// |---|---|---|---|---|
/// | along the axis | 300–1500 Hz | 9.00 dB | 1.95 dB | −10.00 dB |
/// | along the axis | 1500–4000 Hz | 10.69 dB | 6.06 dB | −10.00 dB |
/// | along the axis | 100–300 Hz | 5.34 dB | 0.11 dB | −9.64 dB |
/// | broadside | 300–1500 Hz | 2.50 dB | 0.58 dB | −10.05 dB |
/// | broadside | 1500–4000 Hz | 4.28 dB | 3.43 dB | −5.05 dB |
/// | 48° from the axis | 300–1500 Hz | 4.14 dB | 1.19 dB | −9.99 dB |
///
/// **What the figures are not.** They are against the model field, with
/// microphones that match. Differences in gain and phase that a calibration
/// states are in the design; differences it does not state, and errors of
/// position, are not, and the floor guards against them: a lower floor that
/// buys directivity in the model loses it to what is not modelled in a
/// room. At a floor of −10 dB, noise independent in
/// each microphone comes out at up to ten times its power in one microphone
/// at the level `L`.
/// Above the layout's spatial aliasing the model field's coherence is near
/// zero, the weights are near the matched beam's, and the beam has the
/// grating lobes its layout gives it.
///
/// **Heard through a transcriber.** Recordings of a line of four microphones
/// 33.3 mm apart in a furnished room, a synthesised voice saying a wake
/// phrase and a command from a loudspeaker, were rendered by this beam at the
/// tested setting on the line's layout at 16000/343 frames per metre, steered
/// at the talker's angle as measured from the recordings' delays; by
/// [`crate::beam::FixedBeams`] at that angle; and as the first microphone
/// alone. No echo canceller ran. Each utterance, wake phrase and command,
/// was cut from each render and transcribed by Whisper's small model at
/// temperature 0, and its words scored against the script after English
/// text normalisation:
///
/// | sound | utterances | words | first microphone | delay-and-sum | this beam |
/// |---|---|---|---|---|---|
/// | talker alone, 98° | 12 | 128 | 2.3 % | 0.0 % | 0.8 % |
/// | talker alone, 32° | 6 | 61 | 0.0 % | 0.0 % | 1.6 % |
/// | talker alone, 139° | 6 | 61 | 0.0 % | 0.0 % | 1.6 % |
/// | the three pooled | 24 | 250 | 1.2 % | 0.0 % | 1.2 % |
/// | talker 98°, pink noise 32° | 12 | 128 | 21.1 % | 14.1 % | 8.6 % |
/// | talker 98°, a voice 32° | 12 | 128 | 89.1 % | 139.1 % | 31.2 % |
/// | talker 139°, a voice 66° | 12 | 128 | 75.0 % | 53.1 % | 18.0 % |
///
/// The figures are word error rates. The talker-alone rows show that the
/// beam does not damage speech; the rows with a second source are one
/// position pair each and say little about which beam is better.
///
/// **Cost** per frame: `beams * M * (2 * lag + 1)` multiply-adds, for `M`
/// microphones. On four microphones at the tested setting that is 540 for
/// one beam, 2160 for four and 3780 for seven: 8.6, 35 and 60 million a
/// second at a nominal 16 kHz. The cost grows with every beam.
// TODO(superdirective-from-block-spectra): apply the filters a block at a
// time from the canceller's block spectra, for a caller that runs several
// beams continuously.
///
/// [`SuperdirectiveBeams::set_region`], and construction per beam, solve
/// `N/2 + 1` frequencies of at most 42 factorings of order `M` and one
/// `N`-point transform per microphone: of the order of a million
/// floating-point operations for four microphones at the tested setting
/// (`N = 512`). The work grows as `M^3` and with the layout's reach; at the
/// caps (64 microphones, 1024 frames of travel) it is seconds. It is not
/// per-frame work.
///
/// [`SuperdirectiveBeams::set_calibration`] is every beam's design at once.
///
/// **Memory**, allocated at construction and never per call:
/// `beams * M * (2 * lag + 1)` filter values, `M * (2 * lag + 256)` frames
/// of history, the working space of the design, `M * N` complex values
/// and a few `M * M`, and the calibration, `8 M P` bytes at `P` grid points.
/// It emits no message.
///
/// **Clocks.** One input stream, so one clock: every microphone channel is a
/// channel of it. The layout's frames per metre is frames of that clock at
/// its nominal rate, per metre, taken as stated; it is copied at
/// construction, so another scale is another state. The output is on that
/// clock and epoch, frame `n` the layout centre's frame `n`. `lag` and
/// `half_width` are in frames of that clock, and "cycles per frame" is of
/// that clock; the stage reads no rate.
///
/// **State.** A clone continues as the original would.
#[derive(Clone, Debug)]
pub struct SuperdirectiveBeams {
    bank: Bank,
    design: Design,
    regions: Vec<Region>,
}

impl SuperdirectiveBeams {
    /// One beam per region of `regions`, in that order, over `layout`'s
    /// microphones as `calibration` states them, nothing consumed. `layout`
    /// and `calibration` are copied. A caller with no calibration to state
    /// hands [`Calibration::identity`]`(layout.mics(), 2)`; one that will
    /// hand [`SuperdirectiveBeams::set_calibration`] a calibration at `P`
    /// points builds the stage with one at `P`. Refuses, in this order: an
    /// empty `regions`, a `half_width` not within 8 to 512, a
    /// `min_white_noise_gain` not finite and within (0, 1], a calibration of
    /// other microphones than the layout's, and a region
    /// [`Layout::arrivals`] refuses, reported with the beam's index.
    pub fn new(
        layout: &Layout,
        calibration: &Calibration,
        regions: &[Region],
        config: SuperdirectiveConfig,
    ) -> Result<SuperdirectiveBeams, SuperdirectiveError> {
        if regions.is_empty() {
            return Err(SuperdirectiveError::NoRegions);
        }
        if !(HALF_WIDTH_MIN..=HALF_WIDTH_MAX).contains(&config.half_width) {
            return Err(SuperdirectiveError::HalfWidthOutOfRange {
                half_width: config.half_width,
            });
        }
        let floor = config.min_white_noise_gain;
        if !(floor > 0.0 && floor <= 1.0) {
            return Err(SuperdirectiveError::FloorOutOfRange);
        }
        calibration.of_mics(layout.mics())?;
        let n = (4 * beam_design::lag(layout, config.half_width)).next_power_of_two();
        let mut design = Design::new(layout, calibration, config.half_width, floor, n, 0);
        let mut bank = Bank::new(layout.mics(), regions.len(), design.lag);
        for (beam, region) in regions.iter().enumerate() {
            design
                .steer(&mut bank, beam, region)
                .map_err(|error| SuperdirectiveError::Region { beam, error })?;
        }
        Ok(SuperdirectiveBeams {
            bank,
            design,
            regions: regions.to_vec(),
        })
    }

    /// The count of beams.
    pub fn beams(&self) -> usize {
        self.bank.beams
    }

    /// Each beam's region, in the order of the beams, in the layout's
    /// frame.
    pub fn regions(&self) -> &[Region] {
        &self.regions
    }

    /// The stage's lag and context, both `lag`, as the
    /// [type's documentation](SuperdirectiveBeams) states them.
    pub fn timing(&self) -> Timing {
        self.bank.timing()
    }

    /// Designs beam `beam`'s filters for `region`, in the layout's frame,
    /// from the next frame written on, the frames waiting included. Allocates
    /// nothing. Refuses a `beam` not below [`SuperdirectiveBeams::beams`] and
    /// a region [`Layout::arrivals`] refuses (reported at the beam's
    /// index), changing nothing. It takes effect by the order of calls, at no
    /// stated index.
    pub fn set_region(&mut self, beam: usize, region: &Region) -> Result<(), SuperdirectiveError> {
        let beams = self.bank.beams;
        if beam >= beams {
            return Err(SuperdirectiveError::BeamOutOfRange { beam, beams });
        }
        self.design
            .steer(&mut self.bank, beam, region)
            .map_err(|error| SuperdirectiveError::Region { beam, error })?;
        self.regions[beam] = *region;
        Ok(())
    }

    /// The calibration every beam is designed with.
    pub fn calibration(&self) -> &Calibration {
        self.design.calibration()
    }

    /// Replaces the calibration and designs every beam's filters again from
    /// the region it holds, from the next frame written on, the frames
    /// waiting included, as [`SuperdirectiveBeams::set_region`]'s take
    /// effect. Allocates nothing; the cost is every beam's design. Refuses,
    /// changing nothing, a calibration of other microphones than the
    /// layout's and one at other grid points than the stage's. It takes
    /// effect by the order of calls, at no stated index.
    pub fn set_calibration(
        &mut self,
        calibration: &Calibration,
    ) -> Result<(), SuperdirectiveError> {
        self.design.set_calibration(calibration)?;
        for (beam, region) in self.regions.iter().enumerate() {
            self.design
                .steer(&mut self.bank, beam, region)
                .expect("a region the layout took");
        }
        Ok(())
    }

    /// Consumes `span` of `mics`, one channel per microphone of the layout,
    /// continuing from the last span consumed, and writes to `out`, one
    /// channel per beam in the order of the regions, every frame whose
    /// `lag` later frames are now consumed. Returns the span written: it
    /// starts where the last one ended, or at the anchor; a call that writes
    /// nothing returns the empty span at the frame it would write next. A
    /// span of no frames returns at once, having checked and changed nothing.
    ///
    /// Refuses, in this order and before anything changes: microphones of
    /// other than the layout's count of channels, an output of other than
    /// [`SuperdirectiveBeams::beams`] channels, a span that does not start
    /// where the last one ended (unless it is the first since construction
    /// or [`SuperdirectiveBeams::lost`]), a source that does not hold the
    /// span, an output without room for the frames to be written, and a
    /// sample in the span that is not finite.
    pub fn process(
        &mut self,
        mics: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        out: &mut (impl FrameSink<f32> + ?Sized),
    ) -> Result<Span, SuperdirectiveError> {
        Ok(self.bank.process_beams(mics, span, out)?)
    }

    /// States a discontinuity: frames after the last frame consumed that the
    /// stage will not be given, a loss of known length or a break alike. It
    /// takes no index. The frames waiting, at most `lag`, are written to
    /// `out` at their own indices with the frames that never came taken as
    /// zero, and belong to the side before the discontinuity; their span is
    /// returned, empty when none waited. The history is cleared and the next
    /// span consumed anchors the stage at whatever index it starts. Called
    /// twice, or before anything is consumed, it writes nothing.
    ///
    /// Refuses an output of other than [`SuperdirectiveBeams::beams`]
    /// channels, and an output without room for the waiting frames, before
    /// anything changes.
    pub fn lost(
        &mut self,
        out: &mut (impl FrameSink<f32> + ?Sized),
    ) -> Result<Span, SuperdirectiveError> {
        Ok(self.bank.lost_beams(out)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::Arrival;
    use crate::beam_design::sinc;
    use crate::complex64::times;
    use crate::fft::Fft;
    use crate::region::{Ball, Cone};
    use crate::spectrum::Complex;
    use crate::test_signals::{
        DEGREE, MISMATCH_DELAYS, MISMATCH_GAINS, SCALE, STREAM, arrivals, arriving_wave, bits,
        cases, common_gain, corners, gain_and_delay, identity, in_frames, late, line_frames,
        mean_square, metres, mismatch, power_db, read_response, rms_gain, run_stage, shaped,
        test_array, through_shaped, two_blocks, views, white, with_noise,
    };
    use brenn_stage::{Pieces, Planar, PlanarMut};
    use std::f64::consts::PI;

    const TESTED: SuperdirectiveConfig = SuperdirectiveConfig {
        half_width: 64,
        min_white_noise_gain: 0.1,
    };

    /// The model's bands, in hertz at a nominal 16 kHz.
    const BANDS: [(f64, f64); 4] = [
        (100.0, 300.0),
        (300.0, 1500.0),
        (1500.0, 4000.0),
        (4000.0, 7000.0),
    ];

    /// Beam `beam`'s filter for each microphone, `h_m[k]`, in `f64`.
    fn taps(beams: &SuperdirectiveBeams, beam: usize) -> Vec<Vec<f64>> {
        let taps = beams.bank.taps();
        beams
            .bank
            .filters(beam)
            .chunks_exact(taps)
            .map(|reversed| reversed.iter().rev().map(|&h| f64::from(h)).collect())
            .collect()
    }

    /// What one beam does at a frequency: the steering vector and the
    /// realised response `R_m = sum_k h_m[k] exp(-2 pi i v (k - lag))`,
    /// which is `conj(w_m)` for the ideal weights.
    struct At {
        d: Vec<[f64; 2]>,
        r: Vec<[f64; 2]>,
    }

    fn at(beams: &SuperdirectiveBeams, h: &[Vec<f64>], arrivals: &[Arrival], v: f64) -> At {
        let lag = beams.design.lag as f64;
        let d = arrivals
            .iter()
            .map(|a| {
                let phase = 2.0 * PI * v * a.advance;
                [a.gain * phase.cos(), a.gain * phase.sin()]
            })
            .collect();
        let r = h
            .iter()
            .map(|filter| {
                filter
                    .iter()
                    .enumerate()
                    .fold([0.0, 0.0], |[re, im], (k, &x)| {
                        let phase = -2.0 * PI * v * (k as f64 - lag);
                        [re + x * phase.cos(), im + x * phase.sin()]
                    })
            })
            .collect();
        At { d, r }
    }

    impl At {
        /// `|sum_m d_m R_m|^2`: the power passed from the region.
        fn passed(&self) -> f64 {
            let [re, im] = self
                .d
                .iter()
                .zip(&self.r)
                .fold([0.0, 0.0], |[re, im], (d, r)| {
                    [
                        re + d[0] * r[0] - d[1] * r[1],
                        im + d[0] * r[1] + d[1] * r[0],
                    ]
                });
            re * re + im * im
        }

        /// The white noise gain, as a ratio.
        fn white_noise_gain(&self) -> f64 {
            self.passed()
                / self
                    .r
                    .iter()
                    .map(|r| r[0] * r[0] + r[1] * r[1])
                    .sum::<f64>()
        }

        /// The gain over the model field, as a ratio.
        fn directivity(&self, field: &[f64]) -> f64 {
            self.passed() / field_power(&self.r, field)
        }

        /// Delay-and-sum's gain over the model field: `(d^H d)^2 / d^H G d`.
        fn matched_directivity(&self, field: &[f64]) -> f64 {
            let power: f64 = self.d.iter().map(|d| d[0] * d[0] + d[1] * d[1]).sum();
            power * power / field_power(&self.d, field)
        }
    }

    /// `sum_mn G_mn Re(x_m conj(x_n))`.
    fn field_power(x: &[[f64; 2]], field: &[f64]) -> f64 {
        let mics = x.len();
        let mut power = 0.0;
        for m in 0..mics {
            for n in 0..mics {
                power += field[m * mics + n] * (x[m][0] * x[n][0] + x[m][1] * x[n][1]);
            }
        }
        power
    }

    fn field(beams: &SuperdirectiveBeams, v: f64) -> Vec<f64> {
        beams
            .design
            .weights
            .travel
            .iter()
            .map(|&t| sinc(2.0 * v * t))
            .collect()
    }

    /// The frequencies of the band from `low` to `high` cycles per frame,
    /// every `step`.
    fn band(low: f64, high: f64, step: f64) -> impl Iterator<Item = f64> {
        let count = ((high - low) / step).round() as usize;
        (0..=count).map(move |i| low + i as f64 * step)
    }

    fn db(ratio: f64) -> f64 {
        10.0 * ratio.log10()
    }

    /// Per band of [`BANDS`], the mean of dB over the model's grid (50 Hz
    /// and every 12.5 Hz on) of this beam's and delay-and-sum's directivity,
    /// and this beam's least white noise gain in dB.
    fn figures(layout: &Layout, region: &Region) -> Vec<(f64, f64, f64)> {
        let beams =
            SuperdirectiveBeams::new(layout, &identity(layout.mics()), &[*region], TESTED).unwrap();
        let h = taps(&beams, 0);
        let arrivals = arrivals(layout, region);
        BANDS
            .iter()
            .map(|&(low, high)| {
                let (mut ours, mut matched, mut least, mut count) = (0.0, 0.0, f64::MAX, 0);
                let mut hz = 50.0;
                while hz < 7600.0 {
                    if (low..high).contains(&hz) {
                        let v = hz / 16000.0;
                        let field = field(&beams, v);
                        let here = at(&beams, &h, &arrivals, v);
                        ours += db(here.directivity(&field));
                        matched += db(here.matched_directivity(&field));
                        least = least.min(db(here.white_noise_gain()));
                        count += 1;
                    }
                    hz += 12.5;
                }
                (ours / count as f64, matched / count as f64, least)
            })
            .collect()
    }

    #[test]
    fn the_filters_pass_the_location_and_hold_the_floor() {
        for (name, layout, region) in cases() {
            let beams =
                SuperdirectiveBeams::new(&layout, &identity(layout.mics()), &[region], TESTED)
                    .unwrap();
            let h = taps(&beams, 0);
            let arrivals = arrivals(&layout, &region);
            for v in band(0.006, 0.44, 0.001) {
                let here = at(&beams, &h, &arrivals, v);
                let gain = db(here.passed());
                assert!(gain.abs() < 0.02, "{name} at {v}: gain {gain} dB");
                let white = db(here.white_noise_gain());
                assert!(
                    white >= -10.0 - 0.5,
                    "{name} at {v}: white noise gain {white} dB"
                );
            }
        }
    }

    #[test]
    fn the_beams_are_directive_in_the_model_field() {
        for (name, layout, region) in cases() {
            for (&(low, high), (ours, matched, _)) in BANDS.iter().zip(figures(&layout, &region)) {
                assert!(
                    ours >= matched,
                    "{name}, {low}-{high} Hz: {ours} dB against delay-and-sum's {matched} dB"
                );
            }
        }
        let on_line = test_array().layout(SCALE).unwrap();
        let axis = figures(
            &on_line,
            &test_array().cone(0.0, 0.0).map(Region::from).unwrap(),
        );
        assert!(
            axis[1].0 >= 8.9,
            "along the axis, 300-1500 Hz: {}",
            axis[1].0
        );
        assert!(
            axis[2].0 >= 10.6,
            "along the axis, 1500-4000 Hz: {}",
            axis[2].0
        );
        let broadside = figures(
            &on_line,
            &test_array()
                .cone(90.0 * DEGREE, 0.0)
                .map(Region::from)
                .unwrap(),
        );
        assert!(
            broadside[1].0 >= 2.4,
            "broadside, 300-1500 Hz: {}",
            broadside[1].0
        );
        assert!(
            broadside[2].0 >= 4.2,
            "broadside, 1500-4000 Hz: {}",
            broadside[2].0
        );
    }

    #[test]
    fn a_line_beam_is_the_same_at_any_scale() {
        let region = test_array().cone(0.0, 0.0).map(Region::from).unwrap();
        let taps_at = |scale: f32| {
            let layout = test_array().layout(scale).unwrap();
            let beams =
                SuperdirectiveBeams::new(&layout, &identity(layout.mics()), &[region], TESTED)
                    .unwrap();
            beams.bank.filters(0).to_vec()
        };
        let (ours, unit) = (taps_at(SCALE), taps_at(1.0));
        assert_eq!(ours.len(), unit.len());
        let largest = ours.iter().fold(0.0f32, |most, h| most.max(h.abs()));
        for (j, (a, b)) in ours.iter().zip(&unit).enumerate() {
            assert!((a - b).abs() <= 1e-4 * largest, "tap {j}: {a} against {b}");
        }
    }

    #[test]
    fn a_bad_configuration_or_location_is_refused() {
        let layout = test_array().layout(SCALE).unwrap();
        let calibration = identity(4);
        let region = test_array().cone(0.0, 0.0).map(Region::from).unwrap();
        assert_eq!(
            SuperdirectiveBeams::new(&layout, &calibration, &[], TESTED).unwrap_err(),
            SuperdirectiveError::NoRegions
        );
        for half_width in [7, 513] {
            let config = SuperdirectiveConfig {
                half_width,
                ..TESTED
            };
            assert_eq!(
                SuperdirectiveBeams::new(&layout, &calibration, &[region], config).unwrap_err(),
                SuperdirectiveError::HalfWidthOutOfRange { half_width }
            );
        }
        for floor in [0.0, 1.0001, f32::NAN] {
            let config = SuperdirectiveConfig {
                min_white_noise_gain: floor,
                ..TESTED
            };
            assert_eq!(
                SuperdirectiveBeams::new(&layout, &calibration, &[region], config).unwrap_err(),
                SuperdirectiveError::FloorOutOfRange,
                "floor {floor}"
            );
        }
        let off_axis = Region::from(Cone::new([0.0; 3], [0.0, 1.0, 0.0], 0.5, 0.0).unwrap());
        assert_eq!(
            SuperdirectiveBeams::new(&layout, &identity(3), &[region, off_axis], TESTED)
                .unwrap_err(),
            SuperdirectiveError::CalibrationMics {
                expected: 4,
                got: 3
            }
        );
        assert_eq!(
            SuperdirectiveBeams::new(&layout, &calibration, &[region, off_axis], TESTED)
                .unwrap_err(),
            SuperdirectiveError::Region {
                beam: 1,
                error: ArrivalError::NotOnePlace
            }
        );
    }

    /// The line of four's layout, and its regions at `degrees`.
    fn on_line(degrees: &[f32]) -> (Layout, Vec<Region>) {
        let regions = degrees
            .iter()
            .map(|d| {
                test_array()
                    .cone(d * DEGREE, 0.0)
                    .map(Region::from)
                    .unwrap()
            })
            .collect();
        (test_array().layout(SCALE).unwrap(), regions)
    }

    fn fresh(degrees: &[f32]) -> SuperdirectiveBeams {
        let (layout, regions) = on_line(degrees);
        SuperdirectiveBeams::new(&layout, &identity(4), &regions, TESTED).unwrap()
    }

    /// What `beams` writes for `mics`, as [`run_stage`] runs it: over
    /// `[from, to)` in spans of at most `step` frames, through pieces of at
    /// most `most` frames.
    fn run(
        beams: &mut SuperdirectiveBeams,
        mics: &[Vec<f32>],
        range: (u64, u64),
        step: u64,
        most: u64,
    ) -> (u64, Vec<Vec<f32>>) {
        let (outputs, lag) = (beams.beams(), beams.timing().lag);
        run_stage(
            outputs,
            lag,
            mics,
            range,
            (step, most),
            |source, span, sink| beams.process(source, span, sink),
        )
    }

    /// What `beams` writes for `mics`, a stream from frame 0, consumed as one
    /// span: `len - lag` frames per beam, from frame 0.
    fn outputs(mut beams: SuperdirectiveBeams, mics: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let len = mics[0].len() as u64;
        let (first, out) = run(&mut beams, mics, (0, len), len, u64::MAX);
        assert_eq!(first, 0);
        out
    }

    #[test]
    fn a_source_at_the_location_comes_out_as_the_centre_hears_it() {
        let len = 8192;
        for (name, layout, region) in cases() {
            let wave = arriving_wave(&arrivals(&layout, &region), (0.02, 0.4), len, 0.1, 431);
            let beams =
                SuperdirectiveBeams::new(&layout, &identity(layout.mics()), &[region], TESTED)
                    .unwrap();
            let lag = beams.timing().lag as usize;
            let out = outputs(beams, &wave.mics);
            let residual: Vec<f32> = out[0][lag..]
                .iter()
                .zip(&wave.centre[lag..len - lag])
                .map(|(y, s)| y - s)
                .collect();
            let below = 10.0 * (mean_square(&wave.centre) / mean_square(&residual)).log10();
            assert!(below >= 40.0, "{name}: {below:.1} dB");
        }
    }

    #[test]
    fn the_beam_along_the_axis_rejects_a_spherical_field() {
        // 200 independent sources on a spiral that covers the sphere evenly,
        // 300 to 1500 Hz at a nominal 16 kHz.
        let (layout, look) = on_line(&[0.0]);
        let (len, count) = (16384, 200);
        let golden = PI * (3.0 - 5f64.sqrt());
        let mut mics = vec![vec![0.0f32; len]; 4];
        for i in 0..count {
            let z = 1.0 - (2 * i + 1) as f64 / count as f64;
            let r = (1.0 - z * z).sqrt();
            let turn = golden * i as f64;
            let towards = [(r * turn.cos()) as f32, (r * turn.sin()) as f32, z as f32];
            let from = Region::from(Cone::new([0.0; 3], towards, 0.0, 0.0).unwrap());
            let wave = arriving_wave(
                &arrivals(&layout, &from),
                (300.0 / 16000.0, 1500.0 / 16000.0),
                len,
                1.0 / count as f64,
                1000 + i as u64,
            );
            for (sum, copy) in mics.iter_mut().zip(&wave.mics) {
                for (s, x) in sum.iter_mut().zip(copy) {
                    *s += x;
                }
            }
        }
        let beams = SuperdirectiveBeams::new(&layout, &identity(4), &look, TESTED).unwrap();
        let lag = beams.timing().lag as usize;
        let out = outputs(beams, &mics);
        let rejection = power_db(&mics[0][lag..len - lag]) - power_db(&out[0][lag..]);
        assert!(rejection >= 7.0, "{rejection:.2} dB");
    }

    #[test]
    fn independent_noise_comes_out_at_no_more_than_the_floor_allows() {
        let len = 16384;
        for (name, layout, region) in cases() {
            let mics: Vec<Vec<f32>> = (0..layout.mics())
                .map(|m| white(len, 0.1, 401 + m as u64))
                .collect();
            let one = mics.iter().map(|c| mean_square(c)).sum::<f64>() / mics.len() as f64;
            let beams =
                SuperdirectiveBeams::new(&layout, &identity(layout.mics()), &[region], TESTED)
                    .unwrap();
            let lag = beams.timing().lag as usize;
            let out = outputs(beams, &mics);
            let ratio = mean_square(&out[0][lag..]) / one;
            assert!(ratio <= 10.5, "{name}: {ratio:.2} times one microphone");
        }
    }

    #[test]
    fn any_cut_into_spans_and_pieces_gives_the_same_output() {
        let degrees = [0.0, 60.0, 90.0, 150.0];
        let (layout, _) = on_line(&degrees);
        let len = 3000;
        let source = test_array()
            .cone(50.0 * DEGREE, 0.0)
            .map(Region::from)
            .unwrap();
        let wave = arriving_wave(&arrivals(&layout, &source), (0.0, 0.5), 4096, 0.1, 441);
        let mics: Vec<Vec<f32>> = wave
            .mics
            .iter()
            .enumerate()
            .map(|(m, c)| {
                let noise = white(len, 0.01, 451 + m as u64);
                c[..len].iter().zip(&noise).map(|(x, n)| x + n).collect()
            })
            .collect();
        let whole = outputs(fresh(&degrees), &mics);
        for (step, most) in [
            (1, u64::MAX),
            (7, u64::MAX),
            (160, u64::MAX),
            (333, 5),
            (3000, 13),
        ] {
            let mut beams = fresh(&degrees);
            let (first, out) = run(&mut beams, &mics, (0, len as u64), step, most);
            assert_eq!(first, 0);
            for (b, (got, want)) in out.iter().zip(&whole).enumerate() {
                assert_eq!(
                    bits(got),
                    bits(want),
                    "spans of {step}, pieces of {most}, beam {b}"
                );
            }
        }
    }

    #[test]
    fn a_bad_block_is_refused_and_changes_nothing() {
        let degrees = [60.0, 120.0];
        let mics = two_blocks();
        let mut clean = fresh(&degrees);
        let mut refused = fresh(&degrees);
        let lag = clean.timing().lag;
        run(&mut clean, &mics, (0, 100), 100, u64::MAX);
        run(&mut refused, &mics, (0, 100), 100, u64::MAX);

        let mut nan = mics.clone();
        nan[2][150] = f32::NAN;
        let mut infinite = mics.clone();
        infinite[1][100] = f32::NEG_INFINITY;
        let short: Vec<Vec<f32>> = mics.iter().map(|c| c[..150].to_vec()).collect();
        let at = 100 - lag;
        // The microphones, the span, the count of outputs, the output's room
        // and the error.
        type Case<'a> = (
            &'a [Vec<f32>],
            (u64, u64),
            usize,
            usize,
            SuperdirectiveError,
        );
        let cases: Vec<Case> = vec![
            (
                &mics[..3],
                (100, 200),
                2,
                100,
                SuperdirectiveError::MicCount {
                    expected: 4,
                    got: 3,
                },
            ),
            (
                &mics[..],
                (100, 200),
                3,
                100,
                SuperdirectiveError::OutputCount {
                    expected: 2,
                    got: 3,
                },
            ),
            (
                &mics[..],
                (101, 200),
                2,
                100,
                SuperdirectiveError::Span(SpanError::NotContinuous {
                    expected: 100,
                    got: 101,
                }),
            ),
            (
                &short,
                (100, 200),
                2,
                100,
                SuperdirectiveError::Span(SpanError::NotHeld {
                    asked: Span::new(100, 200).unwrap(),
                    held: Span::new(0, 150).unwrap(),
                }),
            ),
            (
                &mics[..],
                (100, 200),
                2,
                99,
                SuperdirectiveError::Span(SpanError::NoRoom {
                    asked: Span::new(at, at + 100).unwrap(),
                    room: Span::new(at, at + 99).unwrap(),
                }),
            ),
            (&nan[..], (100, 200), 2, 100, SuperdirectiveError::NonFinite),
            (
                &infinite[..],
                (100, 200),
                2,
                100,
                SuperdirectiveError::NonFinite,
            ),
        ];
        for (inputs, (from, to), outputs, room, error) in cases {
            let views = views(inputs);
            let source = Planar::new(STREAM, 0, &views).unwrap();
            let mut out = vec![vec![7.0f32; room]; outputs];
            let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            let mut sink = PlanarMut::new(at, &mut slices).unwrap();
            assert_eq!(
                refused.process(&source, Span::new(from, to).unwrap(), &mut sink),
                Err(error)
            );
            assert!(
                out.iter().flatten().all(|&y| y == 7.0),
                "{error:?}: the output was touched"
            );
        }
        let (_, want) = run(&mut clean, &mics, (100, 200), 100, u64::MAX);
        let (first, got) = run(&mut refused, &mics, (100, 200), 100, u64::MAX);
        assert_eq!(first, at);
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(bits(g), bits(w));
        }
    }

    #[test]
    fn an_empty_span_writes_nothing_at_the_frame_written_next() {
        let mics = two_blocks();
        let views = views(&mics);
        let source = Planar::new(STREAM, 0, &views).unwrap();
        let mut out = vec![vec![7.0f32; 200]; 2];
        let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        let mut sink = PlanarMut::new(0, &mut slices).unwrap();
        let mut beams = fresh(&[60.0, 120.0]);
        let lag = beams.timing().lag;
        let empty = |at| Span::new(at, at).unwrap();
        assert_eq!(beams.process(&source, empty(5), &mut sink), Ok(empty(5)));
        assert_eq!(
            beams.process(&source, Span::new(0, 10).unwrap(), &mut sink),
            Ok(empty(0))
        );
        assert_eq!(beams.process(&source, empty(10), &mut sink), Ok(empty(0)));
        assert_eq!(
            beams.process(&source, Span::new(10, 200).unwrap(), &mut sink),
            Ok(Span::new(0, 200 - lag).unwrap())
        );
        assert_eq!(
            beams.process(&source, empty(200), &mut sink),
            Ok(empty(200 - lag))
        );
    }

    /// A white source at 50 degrees on the line over independent noise,
    /// 4096 frames.
    fn retained() -> Vec<Vec<f32>> {
        let (layout, at) = on_line(&[50.0]);
        let wave = arriving_wave(&arrivals(&layout, &at[0]), (0.0, 0.5), 4096, 0.1, 481);
        with_noise(&wave.mics, 0.01, 491)
    }

    #[test]
    fn a_beam_steered_later_over_a_past_span_is_the_beam_built_there() {
        let mics = retained();
        let at = test_array()
            .cone(120.0 * DEGREE, 0.0)
            .map(Region::from)
            .unwrap();
        let want = outputs(fresh(&[120.0]), &mics);
        let (s, e) = (2000, 2500);
        let mut new = fresh(&[30.0]);
        let mut used = new.clone();
        run(&mut used, &mics, (0, 1000), 333, u64::MAX);
        let mut tail = [0.0f32; 100];
        let mut slices = [&mut tail[..]];
        used.lost(&mut PlanarMut::new(900, &mut slices).unwrap())
            .unwrap();
        for (name, beams) in [("fresh", &mut new), ("used", &mut used)] {
            beams.set_region(0, &at).unwrap();
            let Timing { lag, context } = beams.timing();
            let (first, out) = run(beams, &mics, (s - context, e + lag), 64, 7);
            assert_eq!(first, s - context, "{name}");
            let from = (s - first) as usize;
            assert_eq!(
                bits(&out[0][from..from + (e - s) as usize]),
                bits(&want[0][s as usize..e as usize]),
                "{name}"
            );
        }
    }

    #[test]
    fn a_location_set_mid_stream_applies_to_every_frame_written_after() {
        let mics = retained();
        let old = outputs(fresh(&[30.0, 90.0]), &mics);
        let new = outputs(fresh(&[30.0, 150.0]), &mics);
        let mut beams = fresh(&[30.0, 90.0]);
        let lag = beams.timing().lag;
        let (_, first) = run(&mut beams, &mics, (0, 1500), 1500, u64::MAX);
        let after = test_array()
            .cone(150.0 * DEGREE, 0.0)
            .map(Region::from)
            .unwrap();
        beams.set_region(1, &after).unwrap();
        assert_eq!(beams.regions()[1], after);
        let (at, second) = run(&mut beams, &mics, (1500, 4096), 250, 11);
        let split = (1500 - lag) as usize;
        assert_eq!(at, 1500 - lag);
        assert_eq!(bits(&first[0]), bits(&old[0][..split]));
        assert_eq!(bits(&first[1]), bits(&old[1][..split]));
        assert_eq!(bits(&second[0]), bits(&old[0][split..]));
        assert_eq!(bits(&second[1]), bits(&new[1][split..]));
    }

    #[test]
    fn a_bad_location_is_refused_and_changes_nothing() {
        let mics = retained();
        let degrees = [30.0, 90.0];
        let want = outputs(fresh(&degrees), &mics);
        let mut beams = fresh(&degrees);
        let before = beams.regions().to_vec();
        let (layout, _) = on_line(&degrees);
        let elsewhere = test_array()
            .cone(150.0 * DEGREE, 0.0)
            .map(Region::from)
            .unwrap();
        assert_eq!(
            beams.set_region(2, &elsewhere),
            Err(SuperdirectiveError::BeamOutOfRange { beam: 2, beams: 2 })
        );
        let ray = Region::from(Cone::new([1.0, 1.0, 0.0], [1.0, 1.0, 0.0], 0.0, 0.0).unwrap());
        assert_eq!(
            beams.set_region(1, &ray),
            Err(SuperdirectiveError::Region {
                beam: 1,
                error: ArrivalError::NotOnePlace
            })
        );
        let at_mic = Region::from(Ball::new(layout.positions()[2], 0.0).unwrap());
        assert_eq!(
            beams.set_region(1, &at_mic),
            Err(SuperdirectiveError::Region {
                beam: 1,
                error: ArrivalError::PlaceAtMicrophone { mic: 2 }
            })
        );
        assert_eq!(beams.regions(), before.as_slice());
        let (_, got) = run(&mut beams, &mics, (0, 4096), 4096, u64::MAX);
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(bits(g), bits(w));
        }
    }

    #[test]
    fn lost_writes_the_waiting_frames_with_zeros_after_them() {
        let (line_layout, line_look) = on_line(&[45.0, 100.0]);
        let mut wide = Vec::new();
        for p in line_frames() {
            wide.push([p[0] - 60.0, p[1], p[2]]);
        }
        for p in line_frames() {
            wide.push([p[1], p[0] + 80.0, p[2]]);
        }
        let wide = in_frames(&wide);
        let place = Region::from(Ball::new(metres([30.0, 40.0, 5.0]), 0.0).unwrap());
        for (layout, looks) in [(line_layout, line_look), (wide, vec![place, place])] {
            let len = 1000;
            let mics: Vec<Vec<f32>> = (0..layout.mics())
                .map(|m| white(len, 0.1, 501 + m as u64))
                .collect();
            let mut beams =
                SuperdirectiveBeams::new(&layout, &identity(layout.mics()), &looks, TESTED)
                    .unwrap();
            let lag = beams.timing().lag;
            let padded: Vec<Vec<f32>> = mics
                .iter()
                .map(|c| c.iter().copied().chain(vec![0.0; lag as usize]).collect())
                .collect();
            let mut reference = beams.clone();
            let total = (len as u64) + lag;
            let (_, want) = run(&mut reference, &padded, (0, total), total, u64::MAX);
            let (_, first) = run(&mut beams, &mics, (0, len as u64), 97, u64::MAX);

            let mut tail = vec![vec![7.0f32; len]; 2];
            let mut slices: Vec<&mut [f32]> = tail.iter_mut().map(Vec::as_mut_slice).collect();
            let mut sink = Pieces::new(PlanarMut::new(0, &mut slices).unwrap(), 3);
            let waiting = Span::new(len as u64 - lag, len as u64).unwrap();
            assert_eq!(beams.lost(&mut sink), Ok(waiting));
            let end = Span::new(len as u64, len as u64).unwrap();
            assert_eq!(beams.lost(&mut sink), Ok(end), "twice");
            for b in 0..2 {
                let from = waiting.start() as usize;
                assert_eq!(bits(&first[b]), bits(&want[b][..from]));
                assert_eq!(bits(&tail[b][from..]), bits(&want[b][from..len]));
                assert!(tail[b][..from].iter().all(|&y| y == 7.0));
            }
            // The next span may start lower, and the history is cleared.
            let (at, again) = run(&mut beams, &mics, (0, len as u64), 333, u64::MAX);
            assert_eq!(at, 0);
            for b in 0..2 {
                assert_eq!(bits(&again[b]), bits(&first[b]));
            }
        }
    }

    #[test]
    fn lost_before_anything_is_consumed_writes_nothing() {
        let mut beams = fresh(&[60.0]);
        let mut out = [0.0f32; 0];
        let mut slices = [&mut out[..]];
        let mut sink = PlanarMut::new(0, &mut slices).unwrap();
        assert_eq!(beams.lost(&mut sink), Ok(Span::new(0, 0).unwrap()));
    }

    #[test]
    fn a_bad_output_for_lost_is_refused_and_changes_nothing() {
        let mics = two_blocks();
        let degrees = [60.0, 120.0];
        let mut beams = fresh(&degrees);
        let lag = beams.timing().lag;
        let at = 100 - lag;
        run(&mut beams, &mics, (0, 100), 100, u64::MAX);
        let mut out = vec![vec![7.0f32; lag as usize]; 3];
        {
            let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            assert_eq!(
                beams.lost(&mut PlanarMut::new(at, &mut slices).unwrap()),
                Err(SuperdirectiveError::OutputCount {
                    expected: 2,
                    got: 3
                })
            );
            let mut two: Vec<&mut [f32]> = slices.into_iter().take(2).collect();
            assert_eq!(
                beams.lost(&mut PlanarMut::new(at + 1, &mut two).unwrap()),
                Err(SuperdirectiveError::Span(SpanError::NoRoom {
                    asked: Span::new(at, 100).unwrap(),
                    room: Span::new(at + 1, 101).unwrap(),
                }))
            );
        }
        assert!(out.iter().flatten().all(|&y| y == 7.0));
        let (_, want) = run(&mut fresh(&degrees), &mics, (0, 200), 100, u64::MAX);
        let (first, got) = run(&mut beams, &mics, (100, 200), 100, u64::MAX);
        assert_eq!(first, at);
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(bits(g), bits(&w[at as usize..]));
        }
    }

    #[test]
    fn a_clone_continues_as_the_original() {
        let mics = retained();
        let mut beams = fresh(&[30.0, 90.0]);
        run(&mut beams, &mics, (0, 1500), 250, 7);
        beams
            .set_region(
                1,
                &test_array()
                    .cone(150.0 * DEGREE, 0.0)
                    .map(Region::from)
                    .unwrap(),
            )
            .unwrap();
        let mut copy = beams.clone();
        let (at, got) = run(&mut copy, &mics, (1500, 4096), 333, 11);
        let (want_at, want) = run(&mut beams, &mics, (1500, 4096), 4096, u64::MAX);
        assert_eq!(at, want_at);
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(bits(g), bits(w));
        }
        let tail = |b: &mut SuperdirectiveBeams| {
            let mut out = vec![vec![0.0f32; 4096]; 2];
            let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            let span = b
                .lost(&mut PlanarMut::new(0, &mut slices).unwrap())
                .unwrap();
            assert!(!span.is_empty());
            out
        };
        for (g, w) in tail(&mut copy).iter().zip(&tail(&mut beams)) {
            assert_eq!(bits(g), bits(w));
        }
    }

    /// `here` with each microphone's steering multiplied by its response as
    /// the beams read `calibration` at `v`, `c_m / ρ`: what the region gives
    /// microphones that differ as it states, against their root-mean-square
    /// gain.
    fn calibrated(mut here: At, calibration: &Calibration, v: f64) -> At {
        for (m, d) in here.d.iter_mut().enumerate() {
            *d = times(read_response(calibration, m, v), *d);
        }
        here
    }

    /// The level towards a region of `arrivals` at `v` under `calibration`,
    /// `L = Σ_m |r_m|^2 γ_m^2 / Σ_m γ_m^2`, `r_m = c_m / ρ`.
    fn level(calibration: &Calibration, arrivals: &[Arrival], v: f64) -> f64 {
        let (mut towards, mut geometric) = (0.0, 0.0);
        for (m, a) in arrivals.iter().enumerate() {
            let [re, im] = read_response(calibration, m, v);
            towards += (re * re + im * im) * a.gain * a.gain;
            geometric += a.gain * a.gain;
        }
        towards / geometric
    }

    /// The least and most of the gain from the region, in dB, and the least
    /// white noise gain over the level towards the region in dB, of beam 0
    /// of beams on `layout` designed under `calibration`, over the band from
    /// 0.006 to 0.44 cycles per frame, against the steering of microphones
    /// that differ as it states, over their root-mean-square gain.
    fn realised(layout: &Layout, region: &Region, calibration: &Calibration) -> (f64, f64, f64) {
        let beams = SuperdirectiveBeams::new(layout, calibration, &[*region], TESTED).unwrap();
        let h = taps(&beams, 0);
        let arrivals = arrivals(layout, region);
        let (mut low, mut high, mut white) = (f64::MAX, f64::MIN, f64::MAX);
        for v in band(0.006, 0.44, 0.001) {
            let here = calibrated(at(&beams, &h, &arrivals, v), calibration, v);
            let gain = db(here.passed());
            (low, high) = (low.min(gain), high.max(gain));
            white = white.min(db(
                here.white_noise_gain() / level(calibration, &arrivals, v)
            ));
        }
        (low, high, white)
    }

    /// Asserts that the realised filters of `calibration` on every
    /// four-microphone case pass the region within `bound` dB and hold the
    /// floor over the level, as
    /// [`the_filters_pass_the_location_and_hold_the_floor`] holds them under
    /// identity.
    fn passes_within(calibration: &Calibration, bound: f64) {
        for (name, layout, region) in cases().into_iter().filter(|(_, l, _)| l.mics() == 4) {
            let (low, high, white) = realised(&layout, &region, calibration);
            assert!(
                low > -bound && high < bound,
                "{name}: the region from {low} to {high} dB"
            );
            assert!(white >= -10.0 - 0.5, "{name}: white noise gain {white} dB");
        }
    }

    /// `signal`, periodic in its length (a power of two), with bin `k` of
    /// its transform multiplied by `ρ(k / len)`, `calibration`'s
    /// root-mean-square gain, phases and scale kept: the signal through the
    /// response the beams keep.
    fn through_rms(calibration: &Calibration, signal: &[f32]) -> Vec<f32> {
        let len = signal.len();
        let fft = Fft::new(len);
        let mut data: Vec<Complex> = signal.iter().map(|&x| Complex::new(x, 0.0)).collect();
        fft.forward(&mut data);
        for (k, x) in data.iter_mut().enumerate() {
            let v = k.min(len - k) as f64 / len as f64;
            *x = x.scale(rms_gain(calibration, v) as f32);
        }
        fft.inverse(&mut data);
        data.iter().map(|x| x.re).collect()
    }

    #[test]
    fn a_gain_common_to_every_microphone_or_gains_that_differ_keep_the_filters() {
        for calibration in [
            common_gain(4, 0.1),
            common_gain(4, 10.0),
            gain_and_delay(&[1.0, 0.5, 2.0, 0.7], &[0.0; 4]),
        ] {
            passes_within(&calibration, 0.02);
        }
        for calibration in [
            common_gain(4, 1e-6),
            gain_and_delay(&[1e-6, 1e6, 1.0, 1e3], &[0.0; 4]),
        ] {
            for (name, layout, region) in cases().into_iter().filter(|(_, l, _)| l.mics() == 4) {
                let beams =
                    SuperdirectiveBeams::new(&layout, &calibration, &[region], TESTED).unwrap();
                assert!(
                    beams.bank.filters(0).iter().all(|h| h.is_finite()),
                    "{name}: {:?}",
                    calibration.gains(0)
                );
            }
        }
        for (name, layout, region) in cases().into_iter().filter(|(_, l, _)| l.mics() == 4) {
            let plain = SuperdirectiveBeams::new(&layout, &identity(4), &[region], TESTED).unwrap();
            let half =
                SuperdirectiveBeams::new(&layout, &common_gain(4, 0.5), &[region], TESTED).unwrap();
            let (want, got) = (plain.bank.filters(0), half.bank.filters(0));
            let greatest = want.iter().fold(0.0f32, |a, h| a.max(h.abs()));
            for (j, (g, w)) in got.iter().zip(want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-6 * greatest,
                    "{name}, tap {j}: {g} against {w}"
                );
            }
        }
    }

    /// How far below `want`'s power the difference of `got` from it is, in
    /// dB.
    fn below(got: &[f32], want: &[f32]) -> f64 {
        let residual: Vec<f32> = got.iter().zip(want).map(|(y, s)| y - s).collect();
        10.0 * (mean_square(want) / mean_square(&residual)).log10()
    }

    #[test]
    fn a_stated_gain_and_delay_are_undone_and_unstated_they_are_not() {
        let len = 8192;
        for (name, layout, region) in cases().into_iter().filter(|(_, l, _)| l.mics() == 4) {
            let wave = arriving_wave(&arrivals(&layout, &region), (0.02, 0.4), len, 0.1, 431);
            let erred = late(&wave.mics, &MISMATCH_GAINS, &MISMATCH_DELAYS);
            let run = |calibration: &Calibration| {
                let beams =
                    SuperdirectiveBeams::new(&layout, calibration, &[region], TESTED).unwrap();
                let lag = beams.timing().lag as usize;
                let out = outputs(beams, &erred);
                // The first frames of the late microphones are zeros where
                // the wave, periodic in `len`, is not.
                below(&out[0][2 * lag..], &wave.centre[2 * lag..len - lag])
            };
            let (stated, unstated) = (run(&mismatch()), run(&identity(4)));
            assert!(stated >= 30.0, "{name}, stated: {stated:.1} dB");
            assert!(unstated <= 20.0, "{name}, not stated: {unstated:.1} dB");
        }
        passes_within(&mismatch(), 0.02);
    }

    #[test]
    fn a_stated_delay_of_a_fraction_of_a_frame_or_either_way_moves_the_window() {
        passes_within(&gain_and_delay(&[1.0; 4], &[0.0, -3.0, 1.5, 4.0]), 0.02);
        // Windows whose edges pass the taps' first and last frames.
        passes_within(&gain_and_delay(&[1.0; 4], &[0.0, 8.0, 0.0, -8.0]), 0.05);
    }

    #[test]
    fn a_calibration_of_low_frequency_corners_leaves_each_window_on_its_filter() {
        passes_within(&corners(257), 0.4);
    }

    #[test]
    fn a_stated_shaped_error_is_undone_and_unstated_it_is_not() {
        let len = 8192;
        let calibration = shaped(4, 129);
        for (name, layout, region) in cases().into_iter().filter(|(_, l, _)| l.mics() == 4) {
            let wave = arriving_wave(&arrivals(&layout, &region), (0.02, 0.4), len, 0.1, 433);
            let erred: Vec<Vec<f32>> = wave
                .mics
                .iter()
                .enumerate()
                .map(|(m, c)| through_shaped(m, c))
                .collect();
            let run = |calibration: &Calibration, mics: &[Vec<f32>]| {
                let beams =
                    SuperdirectiveBeams::new(&layout, calibration, &[region], TESTED).unwrap();
                outputs(beams, mics).swap_remove(0)
            };
            // The source as a microphone of the array's root-mean-square
            // response would record it: the identity run of the wave through
            // `ρ(v)`.
            let through: Vec<Vec<f32>> = wave
                .mics
                .iter()
                .map(|c| through_rms(&calibration, c))
                .collect();
            let baseline = run(&identity(4), &through);
            // The filter starts from rest where the wave, periodic in `len`,
            // does not: the first frames, beyond its tens of frames and the
            // beams' lag, are left out.
            let skip = 256;
            let measured = |out: Vec<f32>| below(&out[skip..], &baseline[skip..]);
            let stated = measured(run(&calibration, &erred));
            let unstated = measured(run(&identity(4), &erred));
            assert!(stated >= 30.0, "{name}, stated: {stated:.1} dB");
            assert!(unstated < 30.0, "{name}, not stated: {unstated:.1} dB");
        }
        // A delay that varies with frequency, about one centre per window.
        passes_within(&calibration, 0.4);
    }

    #[test]
    fn a_new_calibration_designs_every_beam_again_at_the_call() {
        let (layout, regions) = on_line(&[98.0, 30.0]);
        let calibration = mismatch();
        let built = SuperdirectiveBeams::new(&layout, &calibration, &regions, TESTED).unwrap();
        let mut told = fresh(&[98.0, 30.0]);
        let len = 4096;
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(len, 0.1, 611 + m as u64)).collect();
        let mut reference = built.clone();
        let (_, want) = run(&mut reference, &mics, (0, len as u64), 256, u64::MAX);
        let (_, before) = run(&mut told, &mics, (0, 2048), 256, u64::MAX);
        assert_ne!(bits(&before[0]), bits(&want[0][..before[0].len()]));
        told.set_calibration(&calibration).unwrap();
        assert_eq!(told.calibration(), &calibration);
        for beam in 0..2 {
            assert_eq!(
                told.bank.filters(beam),
                built.bank.filters(beam),
                "beam {beam}"
            );
        }
        let (at, after) = run(&mut told, &mics, (2048, len as u64), 256, u64::MAX);
        let lag = told.timing().lag;
        assert_eq!(at, 2048 - lag);
        for (got, want) in after.iter().zip(&want) {
            assert_eq!(bits(got), bits(&want[at as usize..]));
        }
    }

    #[test]
    fn a_calibration_of_another_shape_is_refused_changing_nothing() {
        let (layout, regions) = on_line(&[98.0]);
        assert_eq!(
            SuperdirectiveBeams::new(&layout, &identity(5), &regions, TESTED).unwrap_err(),
            SuperdirectiveError::CalibrationMics {
                expected: 4,
                got: 5
            }
        );
        let mut beams = SuperdirectiveBeams::new(&layout, &mismatch(), &regions, TESTED).unwrap();
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(2048, 0.1, 621 + m as u64)).collect();
        run(&mut beams, &mics, (0, 1024), 256, u64::MAX);
        let untouched = beams.clone();
        assert_eq!(
            beams.set_calibration(&identity(3)),
            Err(SuperdirectiveError::CalibrationMics {
                expected: 4,
                got: 3
            })
        );
        assert_eq!(
            beams.set_calibration(&Calibration::identity(4, 3).unwrap()),
            Err(SuperdirectiveError::CalibrationPoints {
                expected: 2,
                got: 3
            })
        );
        assert_eq!(beams.calibration(), &mismatch());
        let mut untouched = untouched;
        let (at, got) = run(&mut beams, &mics, (1024, 2048), 256, u64::MAX);
        let (want_at, want) = run(&mut untouched, &mics, (1024, 2048), 256, u64::MAX);
        assert_eq!(at, want_at);
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(bits(g), bits(w));
        }
    }
}
