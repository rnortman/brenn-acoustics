//! Beams towards regions that suppress the noise their caller has learned,
//! for any layout of microphones: [`MvdrBeams`]. It reads each region's
//! centre, and each known place's, through [`Layout::arrivals`] and never
//! its width, and [`MvdrBeams::regions`] hands each back as given, width
//! included.
//!
//! One stage on the stage protocol, the `brenn_stage` crate. Each beam passes
//! its [`Region`] at gain 1 and, among the beams that do, puts out the
//! least of a field: in each bin the statistics handed to it have learned,
//! the covariance of the microphones those statistics hold
//! ([`crate::noise::Learned`], from [`crate::noise::NoiseStatistics`] or
//! built from figures held elsewhere); in every other bin, the model field
//! [`crate::superdirective::SuperdirectiveBeams`] is designed against, with a
//! source at each place its caller knows to hold noise. With nothing learned
//! and no known place it is the superdirective beam. It learns nothing
//! itself, and is as good as the statistics it is handed. Channels are the
//! layout's microphones, microphone `m` being channel `m`.
//!
//! # The weights
//!
//! Bin `k` of blocks of `B` frames is `v_k = k / 2B` cycles per frame. For a
//! region the layout gives each microphone an advance `a_m` in frames and a
//! gain `g_m` ([`Layout::arrivals`]), the [`Calibration`] gives it a response
//! `c_m(v)`, a gain and a phase ([`Calibration::at`]), read over the
//! microphones' root-mean-square gain `ρ(v) = sqrt((1 / M) Σ_m |c_m(v)|^2)` as
//! `r_m(v) = c_m(v) / ρ(v)`, and the steering vector is
//! `d_m = r_m(v) g_m exp(+2 pi i v a_m)`. Per bin, with `Phi[k]`
//! the statistics' covariance and `n[k]` its count of updates:
//!
//! ```text
//! t = (1/M) sum_m Re Phi[k]_mm                     the learned sound's mean power
//! learned(k) = n[k] >= settled  and  t > 0
//!
//! F = Phi[k] / t,           least loading = loading      where learned(k)
//! F = G(v) + a sum_r d(g_r) d(g_r)^H,  least loading = 1e-4   otherwise
//! ```
//!
//! `G_mn(v) = r_m(v) conj(r_n(v)) sinc(2 v t_mn)`, `t_mn` the frames of
//! travel between microphones `m` and `n`, is sound arriving equally from
//! every direction, heard by the microphones as the calibration states them;
//! `g_1 … g_R` are the known places, steered as the region is, and `a` is
//! `known_power`, each known
//! source's power at the layout's centre against `G`'s mean diagonal of 1,
//! against which the least loading `1e-4` is too. A
//! learned field has a mean diagonal of 1, and `loading` is against that;
//! the model field is not rescaled, so a known place asks for less of the
//! sound from that place and does not loosen or tighten the design against
//! `G`. Only the upper triangle of a covariance is read, the lower taken as
//! its conjugate and the diagonal as real.
//!
//! **The calibration.** Everything is said of the raw channels. The
//! statistics are of the raw channels, in which the microphones' differences
//! already are, and are read against the calibrated `d`; the model field is
//! the raw channels' too. With no loading the weights are those of
//! microphones that match, divided by each microphone's `conj(r_m)`, and a
//! beam's output is the source as a microphone of the array's
//! root-mean-square response would record it; a gain common to every
//! microphone changes nothing. The loading and the white noise gain count
//! noise independent between the raw channels and equal in each, and the
//! floor is relative to the level towards the region, `L`, as
//! [`crate::superdirective`] states it. The calibration is in the weights before they are
//! realised, so the filters carry it and nothing is applied per frame; at
//! `v = 0` and `v = 1/2` the filters realise the real part of the calibrated
//! weights. Microphone `m`'s filter is windowed about `lag + a_m - τ_m`,
//! `τ_m` the delay the calibration states for it, in frames of the
//! microphones' clock: the slope of the least-squares line through its
//! stated phases over the whole grid, as [`crate::superdirective`] gives it,
//! zero where it states no phase. A stated delay is undone whole. A response
//! whose delay varies with frequency keeps a cost in the pass band, tenths of
//! a dB where the delay varies by a few frames at a `half_width` of 64, which
//! a longer `half_width` lowers. `lag`, the taps and the timing do not change
//! with the calibration, and a microphone late by the order of `half_width`
//! is a matter for the caller's alignment. Its frequencies are cycles per frame of the microphones' clock at its
//! nominal rate. [`MvdrBeams::set_calibration`] designs nothing: the stage
//! keeps no statistics, so the calibration is what each beam's next
//! [`MvdrBeams::set_beam`] reads.
//!
//! With `F_e = F + e I`, `z = F_e^-1 d` and `w = z / (d^H z)`, so that
//! `w^H d = 1`; the white noise gain `1 / (w^H w)` rises with `e`. The
//! loading, with the floor `min_white_noise_gain * L`: the least loading where
//! that meets the floor; the matched weights `d / (d^H d)` where `e = 100`
//! does not; else the loading that meets it, by 40 halvings of `ln e`
//! between the two, taking the end that meets it. `F_e` is factored by a
//! complex Cholesky in `f64`.
//!
//! **What the floor is for.** With the statistics exact and the talker where
//! the beam is told, the weights pass the talker whatever the statistics
//! hold. What goes wrong in a room is the part of the talker that does not
//! arrive as `d` says: where the statistics hold the talker, the weights that
//! put out the least of them cancel that part, and can do so only by
//! growing. The floor bounds how far they grow, and so what statistics that
//! learned the talker can do to the talker; it is also the superdirective
//! beam's bound on amplified self-noise.
//!
//! **Known places.** A known place is a null in every bin the statistics
//! have not learned, from the first block and for good in the bins they
//! never learn; in a learned bin it is not read, since what was heard
//! outranks what was said. It is believed as given: one wrong by a few
//! degrees loses part of the null and one wrong by more loses it. A known
//! place the layout hears as it hears the beam's region changes no weight,
//! and one close to it asks for a null beside the talker, which the floor
//! bounds. `M` microphones null at most `M - 1` places at a frequency; with
//! more, the design puts out the least of their sum.
//!
//! # The filters
//!
//! The superdirective beam's realisation at a transform of `2B` points, so
//! that the design frequencies are the statistics' bins. With
//! `lag = ceil(reach) + half_width`, which needs `4 lag <= 2B`, microphone
//! `m`'s spectrum is `conj(w_m) exp(-2 pi i v lag)`, real at `v = 1/2`; its
//! inverse transform, windowed by `0.5 + 0.5 cos(pi t / half_width)` for
//! `|t| < half_width` about `lag + a_m - τ_m`, `τ_m` the delay the
//! calibration states for the microphone as **The calibration** defines it
//! and zero with a calibration that states no phase, is its filter of
//! `2 lag + 1` taps. Output frame `n` is `sum_m sum_k h_m[k] x_m[n + lag - k]`.
//! The window keeps the gain towards the region at 1, since it smooths
//! `w^H d = 1` across frequency, where the calibration states for each
//! microphone a gain and a delay; a calibration whose delay varies with
//! frequency keeps the cost in the pass band that **The calibration** states.
//! What it costs a learned beam is the
//! sharpness of its nulls across frequency. Where `2B` is the smallest power
//! of two at or above `4 lag`, a beam with nothing learned and no known
//! place has [`crate::superdirective::SuperdirectiveBeams`]' filters to the
//! bit.
//!
//! **Indices.** Output frame `n` of a beam is what the layout's centre would
//! hear of a source at its region at frame `n`, at the level of the
//! microphone nearest it. Frame `n` is written once microphone frame
//! `n + lag` has been consumed. The first span consumed after construction or
//! [`MvdrBeams::lost`] anchors the stage, and the first frame written is the
//! anchor's own, the frames before the anchor taken as zero. **Timing**:
//! `lag` both ways.
//!
//! # Refreshing
//!
//! The statistics move with every block; the filters move when
//! [`MvdrBeams::set_beam`] is called, and the caller chooses how often. A
//! call changes the filters at one frame, with no fade: the talker's part of
//! the output is continuous across it, since both filters pass the region
//! at gain 1, and what remains of the noise steps. A caller wanting a clean
//! boundary calls [`MvdrBeams::lost`] first. Nothing checks that the
//! statistics held out the beam's region: statistics that held out another
//! place hold this place's talker, and the beam is then bounded by the floor
//! and no more.
//!
//! **A beam over a past span** `[s, e)` of microphones glue has retained: a
//! fresh state, or any state after [`MvdrBeams::lost`];
//! [`MvdrBeams::set_beam`] with the statistics of the caller's choice, those
//! of now or of a [`crate::noise::NoiseStatistics`] it cloned at the time;
//! [`MvdrBeams::process`] over `[s - lag, e + lag)`; the frames `[s, e)` of
//! what is written.
//!
//! # The tested setting
//!
//! `block` 256, `half_width` 64, `min_white_noise_gain` 0.1, `loading` 0.01,
//! `settled` 32, `known_places` 4, `known_power` 1, refreshed every 32 blocks
//! (half a second at a nominal 16 kHz), on statistics learned at
//! [`crate::noise`]'s tested setting. On four microphones 1.54 frames apart,
//! `lag` 67 and 135 taps.
//!
//! # On generated signals
//!
//! The tested setting on that line, the beam at 98° from its axis, and
//! sources generated flat over 312.5 to 4000 Hz, 4 s at a nominal 16 kHz,
//! each a plane wave from its angle. Levels are of the whole output against
//! the superdirective beam's at the same angle.
//!
//! - **A known noise place, nothing learned.** A source at 30°, the place
//!   given at 30°: it comes out 13.6 dB under what the superdirective beam
//!   leaves of it. The place given 5° wrong, at 35°: 10.2 dB. Given 15°
//!   wrong, at 45°: 2.8 dB, the null lost. A source at the beam's region
//!   comes out within 0.1 dB of its level at the layout's centre in each.
//! - **What learned statistics remove.** Statistics learned through the
//!   block transform, [`crate::vad::Vad`] and
//!   [`crate::noise::NoiseStatistics`] at their tested settings, from an
//!   interferer at 30°, a talker at 98° sounding every other second and noise
//!   independent in each microphone about 30 dB under them, with the
//!   detector's decision as `speech`; one design from the statistics at the
//!   end. A steady interferer comes out 11.1 dB under what the superdirective
//!   beam leaves of it. Statistics learned from one sounding in bursts of
//!   0.3 s take that source, measured sounding throughout, 6.6 dB under. The
//!   talker comes out within 0.1 dB of its level at the layout's centre in
//!   both.
//!
//! # On recorded rooms
//!
//! The tested setting, read on recordings of that line in two furnished
//! rooms, the sources loudspeakers in the room: a synthesised voice reading
//! short commands, alone or with an interferer from another place. Two plays
//! of about 70 s of each recording, every stage started afresh at each play:
//! statistics at [`crate::noise`]'s tested setting with one target at the
//! voice's angle, and a beam there designed again from them every 32 blocks,
//! beside a [`crate::superdirective::SuperdirectiveBeams`] at the same angle
//! (`half_width` 64, least white noise gain 0.1). Each beam's power over
//! 312.5 to 4000 Hz, over the blocks in which neither source, the voice
//! alone, the interferer alone or both sounded, after the first 5 s of a
//! play; the learned beam's against the superdirective beam's in dB, the
//! mean of the two plays:
//!
//! | recording | neither | voice alone | interferer alone | both |
//! |---|---|---|---|---|
//! | voice alone at 98°, room A | −1.3 | −0.8 | | |
//! | voice alone at 139°, room B | −0.7 | +0.4 | | |
//! | voice at 98° and pink noise at its level from 32°, room A | −0.7 | | −0.2 | −0.6 |
//! | voice at 98° and a second voice about 4 dB under it from 32°, room A | −0.9 | −0.6 | −0.1 | −0.5 |
//! | voice at 139° and a second voice about 5 dB under it from 66°, room B | −0.6 | +0.3 | +0.1 | +0.4 |
//! | voice at 98° and recorded music from 32°, room A | −0.6 | | −0.5 | −0.7 |
//!
//! **On every room recording read, the learned beam came out within 1.3 dB
//! of the superdirective beam, and within 0.6 dB on the interferer; its gain
//! over the superdirective beam is shown on generated signals only.** The
//! likely reason, not measured: an interferer across a furnished room
//! reaches a line 100 mm long mostly as
//! the room's reverberation, which is close to the field the superdirective
//! beam is designed against.
//!
//! **Beside [`crate::sidelobe::SidelobeBeams`].** That stage at one tap is an
//! MVDR beam on windows of two blocks under a taper; this one is an MVDR beam
//! on single blocks realised as a short filter per microphone. On the twelve
//! plays of this section, each on its own statistics stage at its tested
//! setting, this
//! beam took the interferer alone between 0.6 dB under and 0.3 dB over the
//! superdirective beam's, where the canceller at one tap, its weights set at
//! each command, took it 1.1 to 2.6 dB under; 195 word errors of 1536
//! against the canceller's 131. On statistics taken in one batch from the
//! blocks of a play's first half in which the interferer sounded alone, and
//! read over its second half, the interferer alone came out 0.2, 0.0 and
//! 0.4 dB under the superdirective beam's here (a second voice in room A and
//! in room B, recorded music in room A), and 1.3, 1.8 and 2.2 dB under it
//! through the canceller at one tap. The canceller took the interferer
//! further down on every recording. Per second for one beam at a nominal
//! 16 kHz, this beam's filters cost 8.6 million multiply-adds; the canceller
//! at one tap, 64 thousand complex multiply-adds and 62.5 blocks each of
//! four transforms and one inverse transform of 512 points. Choose the
//! canceller to take an interferer down. Choose this beam for what only it
//! does: a lag of 67 frames against the canceller's 511 at its tested
//! setting, and statistics ([`crate::noise::NoiseStatistics`]) that learn a
//! place bin by bin while the talker speaks, from the detector's marks and a
//! list of watched places, in 16 complex values a bin and target on four
//! microphones.
//!
//! **Heard through a transcriber.** Each command, cut from one raw
//! microphone and from each beam with 32 ms either side, went to Whisper's
//! small model at temperature 0, and the words were compared with English
//! normalisation. Word errors of 256 words per recording:
//!
//! | recording | raw microphone | superdirective | learned |
//! |---|---|---|---|
//! | voice alone, room A | 5 | 2 | 0 |
//! | voice alone, room B | 10 | 9 | 4 |
//! | voice and pink noise | 232 | 54 | 58 |
//! | voice and a second voice, room A | 403 | 77 | 73 |
//! | voice and a second voice, room B | 275 | 62 | 33 |
//! | voice and recorded music | 59 | 25 | 27 |
//! | all six | 984 | 229 | 195 |
//!
//! With the voice alone, 0.8 % against the superdirective beam's 2.1 %. With
//! two voices a few decibels apart the transcriber's errors move by tens
//! between renders whose levels differ by a tenth of a decibel, so those rows
//! do not rank the beams.
//!
//! **Two talkers and a louder voice.** A recording of the line in room A with
//! commands from two places by turns, 98° and 139°, and a second voice from
//! 32° throughout, about 4.5 dB louder than them; four plays of about two
//! minutes, a target and a beam at each talker's place. Beside the tested
//! setting: statistics handed `speech` `true` for both targets; statistics
//! handed `false`, which learn everything; and a beam with nothing learned
//! given the second voice's place as a known noise place. Levels as above,
//! the mean of the four plays, over the blocks of the second voice alone and
//! the blocks holding a command; word errors of the commands at each place,
//! cut from the beam at that place:
//!
//! | beam | level, second voice alone, 98° / 139° | level, with a command, 98° / 139° | word errors of 258 at 98° | of 254 at 139° |
//! |---|---|---|---|---|
//! | raw microphone | | | 230 | 286 |
//! | superdirective | 0 / 0 | 0 / 0 | 46 | 231 |
//! | learned, tested setting | −0.2 / −0.5 | −0.4 / +0.4 | 50 | 222 |
//! | learned, `speech` `true` | −0.2 / −0.5 | −0.4 / +0.5 | 50 | 232 |
//! | learns everything | −0.2 / −0.5 | −0.6 / +0.2 | 58 | 131 |
//! | nothing learned, the second voice's place known | +0.2 / −0.3 | +0.2 / −0.1 | 48 | 342 |
//!
//! At 139° the commands are quieter than the second voice and the
//! transcriber writes down the louder voice, past 100 % word errors: that
//! column is not a measure. A known place does no harm here and its null is
//! not seen: a loudspeaker across a furnished room is not at one place to
//! these microphones.
//!
//! # Limits
//!
//! - It passes its region at gain 1 and cancels what the statistics hold,
//!   the talker's reflections among it where the statistics hold them.
//! - The superdirective beam's limits on microphones that differ apply to
//!   it: microphones that differ in gain, phase or position are not
//!   modelled.
//! - Its nulls are as sharp across frequency as `half_width` lets them be.
//!
//! # Cost and memory
//!
//! Per frame, `beams * M * (2 * lag + 1)` multiply-adds for `M`
//! microphones, the superdirective beam's: 540 for one beam on four
//! microphones at the tested setting, 8.6 million a second at a nominal
//! 16 kHz.
// TODO(superdirective-from-block-spectra): apply the filters a block at a
// time from the canceller's block spectra, for a caller that runs several
// beams continuously.
//!
//! [`MvdrBeams::set_beam`] solves `B + 1` bins of one complex factoring of
//! order `M` where the least loading meets the floor and at most 42 where it
//! does not, `M^2` multiply-adds per known place in each bin not learned, and
//! one `2B`-point transform per microphone: on four microphones at the tested
//! setting a few hundred thousand floating-point operations, and of the order
//! of three million at worst. It grows as `M^3`; it is not per-frame work.
//! Memory, allocated at construction and never per call: the superdirective
//! beam's, `beams * M * (2 * lag + 1)` filter values and `M * (2 * lag + 256)`
//! frames of history, and the design's working space, `M * 2B` complex values,
//! `known_places * M` arrivals and a few `M * M`. It emits no message.
//!
//! # Clocks
//!
//! One input stream, so one clock: every microphone channel is a channel of
//! it. The layout's frames per metre is frames of that clock at its nominal
//! rate, per metre, taken as stated; it is copied at construction, so another
//! scale is another state. The output is on that clock and epoch, frame `n`
//! the layout centre's frame `n`. `lag`, `half_width` and `block` are frames
//! of that clock, and "cycles per frame" is of that clock; the stage reads no
//! rate. The statistics handed to [`MvdrBeams::set_beam`] are on no clock:
//! they are taken as learned from blocks of `block` frames of the
//! microphones' stream, and nothing can check that they were.
//! [`MvdrBeams::set_beam`] takes effect by the order of calls, at no stated
//! index. Its [`MvdrBeams::lost`] is for any frames it will not be given, a
//! loss of known length or a break alike, and takes no index.

use crate::array::{ArrivalError, Layout};
use crate::beam_design::{self, Design, Given, Refusal};
use crate::calibration::{Calibration, Mismatch};
use crate::filter_bank::{Bank, BankError};
use crate::noise::Learned;
use crate::region::Region;
use brenn_stage::{FrameSink, FrameSource, Span, SpanError, Timing};
use std::fmt;

/// The range of [`MvdrConfig::block`].
const BLOCK_MIN: usize = 16;
const BLOCK_MAX: usize = 32768;
/// The range of [`MvdrConfig::half_width`].
const HALF_WIDTH_MIN: usize = 8;
const HALF_WIDTH_MAX: usize = 512;
/// The range of [`MvdrConfig::loading`].
const LOADING_MIN: f32 = 1e-4;
const LOADING_MAX: f32 = 100.0;
/// The most [`MvdrConfig::known_places`].
const KNOWN_PLACES_MAX: usize = 16;
/// The greatest [`MvdrConfig::known_power`].
const KNOWN_POWER_MAX: f32 = 100.0;

/// How [`MvdrBeams`] designs its filters. There is no default; the tested
/// setting is in the [module documentation](self).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MvdrConfig {
    /// Frames per block of the statistics the beams are handed: a power of
    /// two, 16 to 32768.
    pub block: usize,
    /// Half the length of each microphone's filter about its delay, in frames
    /// of the microphones' clock: 8 to 512.
    pub half_width: usize,
    /// The least white noise gain, a power ratio within (0, 1], relative to
    /// the level towards the region as [`crate::superdirective`] states it.
    pub min_white_noise_gain: f32,
    /// The least loading of a learned bin, against a mean diagonal of 1:
    /// within [1e-4, 100].
    pub loading: f32,
    /// The least count of updates at which a bin's statistics are used: at
    /// least 1.
    pub settled: u32,
    /// The most known noise places one [`MvdrBeams::set_beam`] may name: 0 to
    /// 16.
    pub known_places: usize,
    /// The power of each known noise place in the model field, against the
    /// diffuse field's 1: within [0, 100].
    pub known_power: f32,
}

/// Why [`MvdrBeams`] refused its configuration, an operation or its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MvdrError {
    /// No region was given.
    NoRegions,
    /// `block` is not a power of two within 16 to 32768.
    BlockOutOfRange { block: usize },
    /// `half_width` is not within 8 to 512.
    HalfWidthOutOfRange { half_width: usize },
    /// `min_white_noise_gain` is not within (0, 1].
    FloorOutOfRange,
    /// `loading` is not within [1e-4, 100].
    LoadingOutOfRange,
    /// `settled` is 0.
    SettledOutOfRange,
    /// `known_places` is more than 16.
    KnownPlacesOutOfRange { known_places: usize },
    /// `known_power` is not within [0, 100].
    KnownPowerOutOfRange,
    /// The filter is longer than half a block: `4 * lag > 2 * block`.
    FilterTooLong { lag: usize, block: usize },
    /// A calibration of `got` microphones on a layout of `expected`.
    CalibrationMics { expected: usize, got: usize },
    /// A calibration at `got` grid points where the stage's is at
    /// `expected`.
    CalibrationPoints { expected: usize, got: usize },
    /// The layout refused the region of beam `beam`.
    Region { beam: usize, error: ArrivalError },
    /// Beam `beam` was named where there are `beams`.
    BeamOutOfRange { beam: usize, beams: usize },
    /// `given` known places where at most `most` may be named.
    TooManyKnown { given: usize, most: usize },
    /// The layout refused known place `index`.
    Known { index: usize, error: ArrivalError },
    /// Statistics of blocks of `got` frames where the beams' are `expected`.
    StatisticsBlock { expected: usize, got: usize },
    /// Statistics of `got` microphones where the layout has `expected`.
    StatisticsMics { expected: usize, got: usize },
    /// Bin `bin` of the statistics, which is used, holds a value that is not
    /// finite or a power (an entry of the diagonal) below zero, or is not
    /// positive semidefinite to the factoring.
    Statistics { bin: usize },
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

impl fmt::Display for MvdrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use MvdrError as E;
        match self {
            E::NoRegions => write!(f, "no region was given"),
            E::BlockOutOfRange { block } => write!(
                f,
                "block {block} is not a power of two of {BLOCK_MIN} to {BLOCK_MAX} frames"
            ),
            E::HalfWidthOutOfRange { half_width } => write!(
                f,
                "half width {half_width} is not within {HALF_WIDTH_MIN} to {HALF_WIDTH_MAX} frames"
            ),
            E::FloorOutOfRange => write!(f, "the least white noise gain is not within (0, 1]"),
            E::LoadingOutOfRange => write!(
                f,
                "the least loading is not within [{LOADING_MIN}, {LOADING_MAX}]"
            ),
            E::SettledOutOfRange => write!(f, "a bin settled at no updates"),
            E::KnownPlacesOutOfRange { known_places } => write!(
                f,
                "{known_places} known places, more than {KNOWN_PLACES_MAX}"
            ),
            E::KnownPowerOutOfRange => write!(
                f,
                "the known places' power is not within [0, {KNOWN_POWER_MAX}]"
            ),
            E::FilterTooLong { lag, block } => write!(
                f,
                "a filter of lag {lag} is longer than half a block of {block} frames"
            ),
            E::CalibrationMics { expected, got } => write!(
                f,
                "a calibration of {got} microphones where there are {expected}"
            ),
            E::CalibrationPoints { expected, got } => write!(
                f,
                "a calibration at {got} grid points where the stage's is at {expected}"
            ),
            E::Region { beam, error } => write!(f, "beam {beam}'s region: {error}"),
            E::BeamOutOfRange { beam, beams } => write!(f, "beam {beam} where there are {beams}"),
            E::TooManyKnown { given, most } => {
                write!(f, "{given} known places where at most {most} may be named")
            }
            E::Known { index, error } => write!(f, "known place {index}: {error}"),
            E::StatisticsBlock { expected, got } => write!(
                f,
                "statistics of blocks of {got} frames where the beams' are {expected}"
            ),
            E::StatisticsMics { expected, got } => write!(
                f,
                "statistics of {got} microphones where the layout has {expected}"
            ),
            E::Statistics { bin } => write!(
                f,
                "bin {bin} of the statistics is not finite or not positive semidefinite"
            ),
            E::MicCount { expected, got } => write!(
                f,
                "{got} microphone channels where the layout has {expected}"
            ),
            E::OutputCount { expected, got } => {
                write!(f, "{got} output channels where there are {expected}")
            }
            E::Span(error) => error.fmt(f),
            E::NonFinite => write!(f, "a sample is not finite"),
        }
    }
}

impl std::error::Error for MvdrError {}

impl From<Mismatch> for MvdrError {
    fn from(m: Mismatch) -> Self {
        match m {
            Mismatch::Mics { expected, got } => Self::CalibrationMics { expected, got },
            Mismatch::Points { expected, got } => Self::CalibrationPoints { expected, got },
        }
    }
}

impl From<BankError> for MvdrError {
    fn from(error: BankError) -> MvdrError {
        match error {
            BankError::MicCount { expected, got } => MvdrError::MicCount { expected, got },
            BankError::OutputCount { expected, got } => MvdrError::OutputCount { expected, got },
            BankError::Span(error) => MvdrError::Span(error),
            BankError::NonFinite => MvdrError::NonFinite,
        }
    }
}

/// Beams towards regions that suppress learned noise, consumed in spans of
/// the microphones' frames. The algorithm, the tested setting, the limits,
/// the cost and the clocks are in the [module documentation](self).
///
/// **State.** Each beam is a fixed filter over the microphones' frames until
/// [`MvdrBeams::set_beam`] designs it again; the stage keeps no statistics
/// and no known places. A clone continues as the original would. Nothing is
/// allocated after [`MvdrBeams::new`]. It has no saved form.
#[derive(Clone, Debug)]
pub struct MvdrBeams {
    bank: Bank,
    design: Design,
    config: MvdrConfig,
    regions: Vec<Region>,
}

impl MvdrBeams {
    /// One beam per region of `regions`, in that order, over `layout`'s
    /// microphones as `calibration` states them, each designed with nothing
    /// learned and no known place: the superdirective beam at that region.
    /// Nothing consumed. `layout` and `calibration` are copied. A caller
    /// with no calibration to state hands
    /// [`Calibration::identity`]`(layout.mics(), 2)`; one that will hand
    /// [`MvdrBeams::set_calibration`] a calibration at `P` points builds the
    /// stage with one at `P`. Refuses, in this order: an empty `regions`; a
    /// `block`, `half_width`, `min_white_noise_gain`, `loading`, `settled`,
    /// `known_places` or `known_power` out of its range, in that order; a
    /// filter longer than half a block, `4 * lag > 2 * block`; a calibration
    /// of other microphones than the layout's; and a region
    /// [`Layout::arrivals`] refuses, reported with the beam's index.
    pub fn new(
        layout: &Layout,
        calibration: &Calibration,
        regions: &[Region],
        config: MvdrConfig,
    ) -> Result<MvdrBeams, MvdrError> {
        if regions.is_empty() {
            return Err(MvdrError::NoRegions);
        }
        let block = config.block;
        if !(block.is_power_of_two() && (BLOCK_MIN..=BLOCK_MAX).contains(&block)) {
            return Err(MvdrError::BlockOutOfRange { block });
        }
        if !(HALF_WIDTH_MIN..=HALF_WIDTH_MAX).contains(&config.half_width) {
            return Err(MvdrError::HalfWidthOutOfRange {
                half_width: config.half_width,
            });
        }
        let floor = config.min_white_noise_gain;
        if !(floor > 0.0 && floor <= 1.0) {
            return Err(MvdrError::FloorOutOfRange);
        }
        if !(LOADING_MIN..=LOADING_MAX).contains(&config.loading) {
            return Err(MvdrError::LoadingOutOfRange);
        }
        if config.settled == 0 {
            return Err(MvdrError::SettledOutOfRange);
        }
        if config.known_places > KNOWN_PLACES_MAX {
            return Err(MvdrError::KnownPlacesOutOfRange {
                known_places: config.known_places,
            });
        }
        if !(0.0..=KNOWN_POWER_MAX).contains(&config.known_power) {
            return Err(MvdrError::KnownPowerOutOfRange);
        }
        let lag = beam_design::lag(layout, config.half_width);
        if lag.saturating_mul(4) > 2 * block {
            return Err(MvdrError::FilterTooLong { lag, block });
        }
        calibration.of_mics(layout.mics())?;
        let mut design = Design::new(
            layout,
            calibration,
            config.half_width,
            floor,
            2 * block,
            config.known_places,
        );
        let mut bank = Bank::new(layout.mics(), regions.len(), design.lag);
        for (beam, region) in regions.iter().enumerate() {
            design
                .steer(&mut bank, beam, region)
                .map_err(|error| MvdrError::Region { beam, error })?;
        }
        Ok(MvdrBeams {
            bank,
            design,
            config,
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
    /// [module documentation](self) states them.
    pub fn timing(&self) -> Timing {
        self.bank.timing()
    }

    /// Designs beam `beam`'s filters for `region`, in the layout's frame,
    /// from the statistics `noise` and the places `known` holds noise
    /// sources at, and applies them from the next frame written on, the
    /// frames waiting included. `None` is nothing learned; `None` and an
    /// empty `known` is the superdirective beam. Each call is a whole design
    /// from what it is handed: a caller that moves a beam and has no
    /// statistics for the new place hands `None`. A caller that sets a beam
    /// at a talker does not name that talker's place in `known`.
    ///
    /// Refuses, in this order and changing nothing: a `beam` not below
    /// [`MvdrBeams::beams`]; a region [`Layout::arrivals`] refuses; more
    /// known places than [`MvdrConfig::known_places`]; a known place the
    /// layout refuses, with its index; statistics of another block or
    /// another count of microphones; and statistics a bin of which, among
    /// those it uses, holds a value that is not finite or a power (an entry
    /// of the diagonal) below zero, or is not positive semidefinite to the
    /// factoring. Allocates nothing. It takes effect by
    /// the order of calls, at no stated index.
    pub fn set_beam(
        &mut self,
        beam: usize,
        region: &Region,
        noise: Option<Learned<'_>>,
        known: &[Region],
    ) -> Result<(), MvdrError> {
        let beams = self.bank.beams;
        if beam >= beams {
            return Err(MvdrError::BeamOutOfRange { beam, beams });
        }
        let given = Given {
            known,
            known_power: f64::from(self.config.known_power),
            noise,
            settled: self.config.settled,
            loading: f64::from(self.config.loading),
        };
        self.design
            .design(&mut self.bank, beam, region, &given)
            .map_err(|refusal| match refusal {
                Refusal::Region(error) => MvdrError::Region { beam, error },
                Refusal::TooManyKnown { given, most } => MvdrError::TooManyKnown { given, most },
                Refusal::Known { index, error } => MvdrError::Known { index, error },
                Refusal::Block { expected, got } => MvdrError::StatisticsBlock { expected, got },
                Refusal::Mics { expected, got } => MvdrError::StatisticsMics { expected, got },
                Refusal::Statistics { bin } => MvdrError::Statistics { bin },
            })?;
        self.regions[beam] = *region;
        Ok(())
    }

    /// The calibration the next [`MvdrBeams::set_beam`] designs with. A beam
    /// not designed since the last [`MvdrBeams::set_calibration`] runs as
    /// designed under the calibration before it.
    pub fn calibration(&self) -> &Calibration {
        self.design.calibration()
    }

    /// Replaces the calibration each beam's next [`MvdrBeams::set_beam`]
    /// designs with, and changes no filter: the stage keeps no statistics
    /// and no known places, so it cannot design a beam again by itself, and
    /// each beam runs as designed under the calibration before it until its
    /// own next [`MvdrBeams::set_beam`]. Allocates nothing. Refuses,
    /// changing nothing, a calibration of other microphones than the
    /// layout's and one at other grid points than the stage's. It takes
    /// effect by the order of calls, at no stated index.
    pub fn set_calibration(&mut self, calibration: &Calibration) -> Result<(), MvdrError> {
        self.design.set_calibration(calibration)?;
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
    /// [`MvdrBeams::beams`] channels, a span that does not start where the
    /// last one ended (unless it is the first since construction or
    /// [`MvdrBeams::lost`]), a source that does not hold the span, an output
    /// without room for the frames to be written, and a sample in the span
    /// that is not finite.
    pub fn process(
        &mut self,
        mics: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        out: &mut (impl FrameSink<f32> + ?Sized),
    ) -> Result<Span, MvdrError> {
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
    /// Refuses an output of other than [`MvdrBeams::beams`] channels, and an
    /// output without room for the waiting frames, before anything changes.
    pub fn lost(&mut self, out: &mut (impl FrameSink<f32> + ?Sized)) -> Result<Span, MvdrError> {
        Ok(self.bank.lost_beams(out)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::noise::{Learning, NoiseConfig, NoiseStatistics};
    use crate::region::Cone;
    use crate::spectrum::{BlockTransform, BlockTransformConfig, Complex};
    use crate::superdirective::{SuperdirectiveBeams, SuperdirectiveConfig};
    use crate::test_signals::{
        MISMATCH_DELAYS, MISMATCH_GAINS, SCALE, STREAM, arrivals, arriving_wave, at, bits,
        gain_and_delay, identity, in_plane, late, mean_square, mismatch, mismatch_delays, power_db,
        run_stage, sum, test_array, tested_vad_config, two_blocks, views, white, with_noise,
    };
    use crate::vad::{Reading, Vad};
    use brenn_stage::{Message, Planar, PlanarMut};
    use std::f64::consts::PI;

    const BLOCK: usize = 256;
    const TESTED: MvdrConfig = MvdrConfig {
        block: BLOCK,
        half_width: 64,
        min_white_noise_gain: 0.1,
        loading: 0.01,
        settled: 32,
        known_places: 4,
        known_power: 1.0,
    };
    /// 312.5 to 4000 Hz at a nominal 16 kHz, in cycles per frame: bins 10 to
    /// 128 of blocks of 256.
    const BAND: (f64, f64) = (10.0 / 512.0, 128.0 / 512.0);

    fn line() -> Layout {
        test_array().layout(SCALE).unwrap()
    }

    /// Four microphones at the corners of a square 50 mm on a side, and
    /// twelve places 30 degrees apart in its plane.
    fn square() -> (Layout, Vec<Region>) {
        let d = 0.025;
        let layout = Layout::new(
            &[[-d, -d, 0.0], [d, -d, 0.0], [d, d, 0.0], [-d, d, 0.0]],
            SCALE,
        )
        .unwrap();
        let circle = (0..12).map(|i| in_plane(i as f32 * 30.0)).collect();
        (layout, circle)
    }

    /// What a stage of `outputs` channels and lag `lag` writes for `mics`,
    /// consumed as one span from frame 0.
    fn render<E: fmt::Debug>(
        outputs: usize,
        lag: u64,
        mics: &[Vec<f32>],
        process: impl FnMut(
            &crate::test_signals::StageSource<'_>,
            Span,
            &mut crate::test_signals::StageSink<'_, '_>,
        ) -> Result<Span, E>,
    ) -> Vec<Vec<f32>> {
        let len = mics[0].len() as u64;
        let (first, out) = run_stage(outputs, lag, mics, (0, len), (len, u64::MAX), process);
        assert_eq!(first, 0);
        out
    }

    fn mvdr(beams: &mut MvdrBeams, mics: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (outputs, lag) = (beams.beams(), beams.timing().lag);
        render(outputs, lag, mics, |s, span, o| beams.process(s, span, o))
    }

    fn superdirective(
        layout: &Layout,
        regions: &[Region],
        half_width: usize,
        mics: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        calibrated_superdirective(layout, &identity(layout.mics()), regions, half_width, mics)
    }

    /// [`superdirective`] with the microphones as `calibration` states them.
    fn calibrated_superdirective(
        layout: &Layout,
        calibration: &Calibration,
        regions: &[Region],
        half_width: usize,
        mics: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        let config = SuperdirectiveConfig {
            half_width,
            min_white_noise_gain: 0.1,
        };
        let mut beams = SuperdirectiveBeams::new(layout, calibration, regions, config).unwrap();
        let lag = beams.timing().lag;
        render(regions.len(), lag, mics, |s, span, o| {
            beams.process(s, span, o)
        })
    }

    /// The power of `out` in dB, the first `lag` frames left out.
    fn level(out: &[f32], lag: usize) -> f64 {
        power_db(&out[lag..])
    }

    /// The power of `out` against the centre's over the same frames, in dB.
    fn gain(out: &[f32], centre: &[f32], lag: usize) -> f64 {
        level(out, lag) - power_db(&centre[lag..out.len()])
    }

    /// A flat source in [`BAND`] at `region`, 2^16 frames: what the
    /// layout's centre hears and each microphone's copy.
    fn wave(layout: &Layout, region: &Region, seed: u64) -> (Vec<f32>, Vec<Vec<f32>>) {
        let wave = arriving_wave(&arrivals(layout, region), BAND, 1 << 16, 1.0, seed);
        (wave.centre, wave.mics)
    }

    /// Statistics for one target, learned from `mics` through a block
    /// transform, a detector at its tested setting and noise statistics at
    /// their tested setting watching `watched` with the microphones as
    /// `calibration` states them, the detector's decision as `speech`.
    fn learn(
        layout: &Layout,
        calibration: &Calibration,
        watched: &[Region],
        target: &Region,
        mics: &[Vec<f32>],
    ) -> NoiseStatistics {
        let config = NoiseConfig {
            block: BLOCK,
            first_bin: 10,
            last_bin: 128,
            targets: 1,
            apart: 0.5,
            min_response: 0.6,
            min_votes: 3,
            hold: 16,
            memory: 125,
        };
        let mut stage = NoiseStatistics::new(layout, calibration, watched, config).unwrap();
        stage.set_target(0, Some(target)).unwrap();
        let mut transform = BlockTransform::new(BlockTransformConfig {
            channels: layout.mics(),
            block: BLOCK,
        })
        .unwrap();
        let mut vad = Vad::new(tested_vad_config()).unwrap();
        let views = views(mics);
        let source = Planar::new(STREAM, 0, &views).unwrap();
        let end = (mics[0].len() / BLOCK * BLOCK) as u64;
        transform
            .process(&source, Span::new(0, end).unwrap(), &mut |spectra| {
                let mut speech = true;
                vad.process(spectra, None, &mut |m: Message<Reading>| {
                    speech = m.body.speech
                })
                .unwrap();
                stage
                    .process(
                        spectra,
                        vad.marks(),
                        &[speech],
                        &mut |_: Message<Learning>| {},
                    )
                    .unwrap();
            })
            .unwrap();
        stage
    }

    fn on_line() -> Vec<Region> {
        (0..13).map(|i| at(i as f32 * 15.0)).collect()
    }

    /// Statistics on `mics` microphones in which every bin's count is
    /// `count`: a fixed Hermitian positive definite matrix per bin.
    fn by_hand(mics: usize, count: u32) -> (Vec<Complex>, Vec<u32>) {
        let mut covariances = Vec::new();
        for k in 0..=BLOCK {
            for m in 0..mics {
                for n in 0..mics {
                    let t = (k + m + 2 * n) as f32;
                    covariances.push(match m.cmp(&n) {
                        std::cmp::Ordering::Equal => Complex::new(2.0, 0.0),
                        std::cmp::Ordering::Less => Complex::new(0.3 * t.cos(), 0.2 * t.sin()),
                        std::cmp::Ordering::Greater => {
                            let t = (k + n + 2 * m) as f32;
                            Complex::new(0.3 * t.cos(), -0.2 * t.sin())
                        }
                    });
                }
            }
        }
        (covariances, vec![count; BLOCK + 1])
    }

    /// Beam `beam`'s filter per microphone, `h_m[k]`, in `f64`.
    fn taps(beams: &MvdrBeams, beam: usize) -> Vec<Vec<f64>> {
        let taps = beams.bank.taps();
        beams
            .bank
            .filters(beam)
            .chunks_exact(taps)
            .map(|reversed| reversed.iter().rev().map(|&h| f64::from(h)).collect())
            .collect()
    }

    /// The least and most of beam 0's gain from `region`, and its least
    /// white noise gain, in dB, over bins 10 to 128, of its realised filters
    /// against the steering of microphones that differ as the beams'
    /// calibration states.
    fn realised(beams: &MvdrBeams, layout: &Layout, region: &Region) -> (f64, f64, f64) {
        let h = taps(beams, 0);
        let lag = beams.timing().lag as f64;
        let look = arrivals(layout, region);
        let (mut low, mut high, mut least) = (f64::MAX, f64::MIN, f64::MAX);
        for k in 10..=128 {
            let v = k as f64 / (2 * BLOCK) as f64;
            let (mut re, mut im, mut energy) = (0.0, 0.0, 0.0);
            for (m, (filter, a)) in h.iter().zip(&look).enumerate() {
                let (mut r, mut i) = (0.0, 0.0);
                for (j, &x) in filter.iter().enumerate() {
                    let p = -2.0 * PI * v * (j as f64 - lag);
                    r += x * p.cos();
                    i += x * p.sin();
                }
                let response = beams.calibration().at(m, v).unwrap();
                let p = 2.0 * PI * v * a.advance + response.phase;
                let g = a.gain * response.gain;
                let (dr, di) = (g * p.cos(), g * p.sin());
                re += dr * r - di * i;
                im += dr * i + di * r;
                energy += r * r + i * i;
            }
            let gain = 10.0 * (re * re + im * im).log10();
            (low, high) = (low.min(gain), high.max(gain));
            least = least.min(10.0 * ((re * re + im * im) / energy).log10());
        }
        (low, high, least)
    }

    #[test]
    fn with_nothing_learned_it_is_the_superdirective_beam() {
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(4000, 0.1, 61 + m)).collect();
        let (square, circle) = square();
        let cases = [
            (line(), vec![at(0.0), at(48.0), at(90.0), at(98.0)]),
            (square, vec![circle[0], circle[4]]),
        ];
        for ((layout, regions), calibration) in cases
            .into_iter()
            .flat_map(|case| [(case.clone(), identity(4)), (case, mismatch())])
        {
            let want = calibrated_superdirective(&layout, &calibration, &regions, 64, &mics);
            let mut beams = MvdrBeams::new(&layout, &calibration, &regions, TESTED).unwrap();
            let check = |beams: &mut MvdrBeams, what: &str| {
                let got = mvdr(&mut beams.clone(), &mics);
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(bits(g), bits(w), "{what}, {calibration:?}");
                }
            };
            check(&mut beams, "after new");
            for (b, region) in regions.iter().enumerate() {
                beams.set_beam(b, region, None, &[]).unwrap();
            }
            check(&mut beams, "after set_beam with nothing");
            let (covariances, updates) = by_hand(4, TESTED.settled - 1);
            let unsettled = Learned::new(BLOCK, 4, &covariances, &updates).unwrap();
            for (b, region) in regions.iter().enumerate() {
                beams.set_beam(b, region, Some(unsettled), &[]).unwrap();
            }
            check(&mut beams, "after set_beam with nothing settled");
        }
    }

    #[test]
    fn a_known_place_takes_a_source_there_further_down() {
        let layout = line();
        let (_, interferer) = wave(&layout, &at(30.0), 11);
        let (centre, talker) = wave(&layout, &at(98.0), 12);
        let left = level(
            &superdirective(&layout, &[at(98.0)], 64, &interferer)[0],
            67,
        );
        // The place, and the least and most the source there comes out under
        // the superdirective beam's level of it, in dB: a place 15 degrees
        // wrong loses the null.
        for (place, least, most) in [
            (30.0, 10.0, f64::INFINITY),
            (35.0, 7.0, f64::INFINITY),
            (45.0, f64::NEG_INFINITY, 5.0),
        ] {
            let mut beams = MvdrBeams::new(&layout, &identity(4), &[at(98.0)], TESTED).unwrap();
            beams.set_beam(0, &at(98.0), None, &[at(place)]).unwrap();
            let lag = beams.timing().lag as usize;
            let under = left - level(&mvdr(&mut beams.clone(), &interferer)[0], lag);
            assert!(
                (least..=most).contains(&under),
                "known at {place}: {under:.1} dB under"
            );
            let passed = gain(&mvdr(&mut beams, &talker)[0], &centre, lag);
            assert!(
                passed.abs() <= 0.1,
                "known at {place}: the talker at {passed:.2} dB"
            );
        }
    }

    #[test]
    fn a_known_place_is_not_read_in_a_learned_bin_nor_at_the_location() {
        let layout = line();
        let (covariances, updates) = by_hand(4, TESTED.settled);
        let learned = Learned::new(BLOCK, 4, &covariances, &updates).unwrap();
        let build = |config: MvdrConfig, noise: Option<Learned>, known: &[Region]| {
            let mut beams = MvdrBeams::new(&layout, &identity(4), &[at(98.0)], config).unwrap();
            beams.set_beam(0, &at(98.0), noise, known).unwrap();
            beams.bank.filters(0).to_vec()
        };
        let one = [at(30.0)];
        assert_eq!(
            bits(&build(TESTED, Some(learned), &one)),
            bits(&build(TESTED, Some(learned), &[])),
            "every bin learned"
        );
        let none = MvdrConfig {
            known_power: 0.0,
            ..TESTED
        };
        assert_eq!(
            bits(&build(none, None, &one)),
            bits(&build(none, None, &[])),
            "known_power 0"
        );
        for power in [1.0, 100.0] {
            let config = MvdrConfig {
                known_power: power,
                ..TESTED
            };
            let with = build(config, None, &[at(98.0)]);
            let without = build(config, None, &[]);
            for (j, (a, b)) in with.iter().zip(&without).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-6,
                    "power {power}, tap {j}: {a} against {b}"
                );
            }
        }
    }

    /// The interferer from 30 degrees the beam at 98 degrees leaves, in dB
    /// under the superdirective beam's, and the talker's gain, for statistics
    /// learned from the interferer gated by `interferer_on`, the talker
    /// sounding every other second, and noise 30 dB under them.
    fn removed(interferer_on: impl Fn(usize) -> bool) -> (f64, f64) {
        let layout = line();
        let (_, interferer) = wave(&layout, &at(30.0), 21);
        let (centre, talker) = wave(&layout, &at(98.0), 22);
        let len = centre.len();
        let gated = |mics: &[Vec<f32>], on: &dyn Fn(usize) -> bool| -> Vec<Vec<f32>> {
            mics.iter()
                .map(|c| (0..len).map(|t| if on(t) { c[t] } else { 0.0 }).collect())
                .collect()
        };
        let heard: Vec<Vec<f32>> = gated(&interferer, &interferer_on)
            .iter()
            .zip(&gated(&talker, &|t| (t / 16000) % 2 == 1))
            .map(|(a, b)| sum(a, b))
            .collect();
        let heard = with_noise(&heard, 1e-3, 31);
        let statistics = learn(&layout, &identity(4), &on_line(), &at(98.0), &heard);
        let mut beams = MvdrBeams::new(&layout, &identity(4), &[at(98.0)], TESTED).unwrap();
        beams
            .set_beam(0, &at(98.0), statistics.learned(0), &[])
            .unwrap();
        let lag = beams.timing().lag as usize;
        let left = level(
            &superdirective(&layout, &[at(98.0)], 64, &interferer)[0],
            lag,
        );
        let under = left - level(&mvdr(&mut beams.clone(), &interferer)[0], lag);
        (under, gain(&mvdr(&mut beams, &talker)[0], &centre, lag))
    }

    #[test]
    fn learned_statistics_take_a_steady_interferer_down_and_pass_the_talker() {
        let (under, passed) = removed(|_| true);
        assert!(under >= 10.0, "{under:.1} dB under the superdirective beam");
        assert!(passed.abs() <= 0.1, "the talker at {passed:.2} dB");
    }

    #[test]
    fn learned_statistics_take_an_interferer_in_bursts_down_and_pass_the_talker() {
        let (under, passed) = removed(|t| (t / 4800) % 2 == 0);
        assert!(under >= 5.0, "{under:.1} dB under the superdirective beam");
        assert!(passed.abs() <= 0.1, "the talker at {passed:.2} dB");
    }

    #[test]
    fn on_a_square_the_learned_beam_passes_its_location() {
        let (layout, circle) = square();
        let (_, interferer) = wave(&layout, &circle[6], 41);
        let (centre, talker) = wave(&layout, &circle[0], 42);
        let heard = with_noise(&interferer, 1e-3, 43);
        let statistics = learn(&layout, &identity(4), &circle, &circle[0], &heard);
        let mut beams = MvdrBeams::new(&layout, &identity(4), &[circle[0]], TESTED).unwrap();
        beams
            .set_beam(0, &circle[0], statistics.learned(0), &[])
            .unwrap();
        let lag = beams.timing().lag as usize;
        let passed = gain(&mvdr(&mut beams, &talker)[0], &centre, lag);
        assert!(passed.abs() <= 0.1, "the talker at {passed:.2} dB");
    }

    #[test]
    fn the_realised_filters_hold_the_floor_against_a_strong_source_beside_the_location() {
        let layout = line();
        let near = arrivals(&layout, &at(93.0));
        let mut covariances = Vec::new();
        for k in 0..=BLOCK {
            let v = k as f64 / (2 * BLOCK) as f64;
            let d: Vec<(f64, f64)> = near
                .iter()
                .map(|a| {
                    let p = 2.0 * PI * v * a.advance;
                    (a.gain * p.cos(), a.gain * p.sin())
                })
                .collect();
            for m in 0..4 {
                for n in 0..4 {
                    let (re, im) = (
                        d[m].0 * d[n].0 + d[m].1 * d[n].1,
                        d[m].1 * d[n].0 - d[m].0 * d[n].1,
                    );
                    let noise = if m == n { 1e-3 } else { 0.0 };
                    covariances.push(Complex::new(
                        (100.0 * re + noise) as f32,
                        (100.0 * im) as f32,
                    ));
                }
            }
        }
        let updates = vec![TESTED.settled; BLOCK + 1];
        let learned = Learned::new(BLOCK, 4, &covariances, &updates).unwrap();
        let mut beams = MvdrBeams::new(&layout, &identity(4), &[at(98.0)], TESTED).unwrap();
        beams.set_beam(0, &at(98.0), Some(learned), &[]).unwrap();
        let (_, _, least) = realised(&beams, &layout, &at(98.0));
        assert!(
            least >= -10.1,
            "the least white noise gain is {least:.2} dB"
        );
    }

    #[test]
    fn a_refused_set_beam_changes_nothing() {
        let layout = line();
        let mics = with_noise(&wave(&layout, &at(50.0), 51).1, 0.01, 52);
        let mics: Vec<Vec<f32>> = mics.iter().map(|c| c[..4096].to_vec()).collect();
        let fresh = MvdrBeams::new(&layout, &identity(4), &[at(60.0), at(120.0)], TESTED).unwrap();
        let want = mvdr(&mut fresh.clone(), &mics);
        let mut beams = fresh;
        let ray = Region::from(Cone::new([1.0, 1.0, 0.0], [1.0, 1.0, 0.0], 0.0, 0.0).unwrap());
        let (covariances, updates) = by_hand(4, TESTED.settled);
        let good = Learned::new(BLOCK, 4, &covariances, &updates).unwrap();
        let half = Learned::new(
            BLOCK / 2,
            4,
            &covariances[..(BLOCK / 2 + 1) * 16],
            &updates[..BLOCK / 2 + 1],
        )
        .unwrap();
        let (three_c, three_u) = by_hand(3, TESTED.settled);
        let three = Learned::new(BLOCK, 3, &three_c, &three_u).unwrap();
        let mut nan = covariances.clone();
        nan[(40 * 4 + 1) * 4 + 2] = Complex::new(f32::NAN, 0.0);
        let nan = Learned::new(BLOCK, 4, &nan, &updates).unwrap();
        let mut indefinite = covariances.clone();
        for x in &mut indefinite[50 * 16..51 * 16] {
            *x = Complex::new(5.0, 0.0);
        }
        for m in 0..4 {
            indefinite[50 * 16 + m * 5] = Complex::new(1.0, 0.0);
        }
        let indefinite = Learned::new(BLOCK, 4, &indefinite, &updates).unwrap();
        let five = [at(10.0); 5];
        let two = [at(10.0), ray];
        // The beam, its region, the statistics, the known places and the
        // error.
        type Case<'a> = (usize, Region, Option<Learned<'a>>, &'a [Region], MvdrError);
        let cases: Vec<Case> = vec![
            (
                2,
                at(30.0),
                None,
                &[],
                MvdrError::BeamOutOfRange { beam: 2, beams: 2 },
            ),
            (
                1,
                ray,
                None,
                &[],
                MvdrError::Region {
                    beam: 1,
                    error: ArrivalError::NotOnePlace,
                },
            ),
            (
                1,
                at(30.0),
                None,
                &five,
                MvdrError::TooManyKnown { given: 5, most: 4 },
            ),
            (
                1,
                at(30.0),
                None,
                &two,
                MvdrError::Known {
                    index: 1,
                    error: ArrivalError::NotOnePlace,
                },
            ),
            (
                1,
                at(30.0),
                Some(half),
                &[],
                MvdrError::StatisticsBlock {
                    expected: BLOCK,
                    got: BLOCK / 2,
                },
            ),
            (
                1,
                at(30.0),
                Some(three),
                &[],
                MvdrError::StatisticsMics {
                    expected: 4,
                    got: 3,
                },
            ),
            (
                1,
                at(30.0),
                Some(nan),
                &[],
                MvdrError::Statistics { bin: 40 },
            ),
            (
                1,
                at(30.0),
                Some(indefinite),
                &[],
                MvdrError::Statistics { bin: 50 },
            ),
        ];
        for (beam, region, noise, known, error) in cases {
            assert_eq!(beams.set_beam(beam, &region, noise, known), Err(error));
        }
        assert_eq!(beams.regions(), &[at(60.0), at(120.0)]);
        for (g, w) in mvdr(&mut beams.clone(), &mics).iter().zip(&want) {
            assert_eq!(bits(g), bits(w));
        }
        beams
            .set_beam(1, &at(30.0), Some(good), &[at(10.0)])
            .unwrap();
        assert_eq!(beams.regions()[1], at(30.0));
    }

    #[test]
    fn a_bad_configuration_or_location_is_refused() {
        let layout = line();
        let here = [at(0.0)];
        let calibration = identity(4);
        let refused =
            |config: MvdrConfig| MvdrBeams::new(&layout, &calibration, &here, config).unwrap_err();
        assert_eq!(
            MvdrBeams::new(&layout, &calibration, &[], TESTED).unwrap_err(),
            MvdrError::NoRegions
        );
        for block in [8, 48, 65536] {
            let config = MvdrConfig { block, ..TESTED };
            assert_eq!(refused(config), MvdrError::BlockOutOfRange { block });
        }
        for half_width in [7, 513] {
            let config = MvdrConfig {
                half_width,
                ..TESTED
            };
            assert_eq!(
                refused(config),
                MvdrError::HalfWidthOutOfRange { half_width }
            );
        }
        for floor in [0.0, 1.0001, f32::NAN] {
            let config = MvdrConfig {
                min_white_noise_gain: floor,
                ..TESTED
            };
            assert_eq!(refused(config), MvdrError::FloorOutOfRange);
        }
        for loading in [0.9e-4, 100.1, f32::NAN] {
            let config = MvdrConfig { loading, ..TESTED };
            assert_eq!(refused(config), MvdrError::LoadingOutOfRange);
        }
        let config = MvdrConfig {
            settled: 0,
            ..TESTED
        };
        assert_eq!(refused(config), MvdrError::SettledOutOfRange);
        let config = MvdrConfig {
            known_places: 17,
            ..TESTED
        };
        assert_eq!(
            refused(config),
            MvdrError::KnownPlacesOutOfRange { known_places: 17 }
        );
        for known_power in [-0.1, 100.1, f32::NAN] {
            let config = MvdrConfig {
                known_power,
                ..TESTED
            };
            assert_eq!(refused(config), MvdrError::KnownPowerOutOfRange);
        }
        let config = MvdrConfig {
            block: 128,
            ..TESTED
        };
        assert_eq!(
            refused(config),
            MvdrError::FilterTooLong {
                lag: 67,
                block: 128
            }
        );
        let off_axis = Region::from(Cone::new([0.0; 3], [0.0, 1.0, 0.0], 0.5, 0.0).unwrap());
        assert_eq!(
            MvdrBeams::new(&layout, &identity(3), &[here[0], off_axis], TESTED).unwrap_err(),
            MvdrError::CalibrationMics {
                expected: 4,
                got: 3
            }
        );
        assert_eq!(
            MvdrBeams::new(&layout, &calibration, &[here[0], off_axis], TESTED).unwrap_err(),
            MvdrError::Region {
                beam: 1,
                error: ArrivalError::NotOnePlace
            }
        );
    }

    #[test]
    fn at_another_transform_length_it_is_close_to_the_superdirective_beam() {
        // At a half width of 32 the superdirective beam's transform is 256
        // points and this beam's 512. Each microphone's impulse response is
        // its filter.
        let layout = line();
        let config = MvdrConfig {
            half_width: 32,
            ..TESTED
        };
        let beams = MvdrBeams::new(&layout, &identity(4), &[at(98.0)], config).unwrap();
        let lag = beams.timing().lag as usize;
        assert_eq!(lag, 35);
        for m in 0..4 {
            let mut mics = vec![vec![0.0f32; 4 * lag]; 4];
            mics[m][2 * lag] = 1.0;
            let got = mvdr(&mut beams.clone(), &mics);
            let want = superdirective(&layout, &[at(98.0)], 32, &mics);
            for (j, (a, b)) in got[0].iter().zip(&want[0]).enumerate() {
                assert!(
                    (a - b).abs() <= 0.002,
                    "microphone {m}, frame {j}: {a} against {b}"
                );
            }
        }
    }

    /// Statistics for a target at 98 degrees learned from an interferer at
    /// 30 degrees, the beam at 98 degrees designed from them, what the
    /// centre hears of a talker at 98 degrees, and the microphones of the
    /// talker over the interferer.
    fn learned_beam() -> (NoiseStatistics, MvdrBeams, Vec<f32>, Vec<Vec<f32>>) {
        let layout = line();
        let (_, interferer) = wave(&layout, &at(30.0), 71);
        let (centre, talker) = wave(&layout, &at(98.0), 72);
        let statistics = learn(
            &layout,
            &identity(4),
            &on_line(),
            &at(98.0),
            &with_noise(&interferer, 1e-3, 73),
        );
        let mut beams = MvdrBeams::new(&layout, &identity(4), &[at(98.0)], TESTED).unwrap();
        beams
            .set_beam(0, &at(98.0), statistics.learned(0), &[])
            .unwrap();
        let mics = talker
            .iter()
            .zip(&interferer)
            .map(|(a, b)| sum(a, b))
            .collect();
        (statistics, beams, centre, mics)
    }

    #[test]
    fn any_cut_into_spans_and_pieces_and_a_clone_give_the_same_output() {
        let (_, beams, _, mics) = learned_beam();
        let mics: Vec<Vec<f32>> = mics.iter().map(|c| c[..3000].to_vec()).collect();
        let whole = mvdr(&mut beams.clone(), &mics);
        for (step, most) in [(1, u64::MAX), (160, u64::MAX), (333, 5)] {
            let mut cut = beams.clone();
            let lag = cut.timing().lag;
            let (first, out) = run_stage(1, lag, &mics, (0, 3000), (step, most), |s, span, o| {
                cut.process(s, span, o)
            });
            assert_eq!(first, 0);
            assert_eq!(
                bits(&out[0]),
                bits(&whole[0]),
                "spans of {step}, pieces of {most}"
            );
        }
        let mut original = beams.clone();
        let lag = original.timing().lag;
        run_stage(1, lag, &mics, (0, 1000), (250, 7), |s, span, o| {
            original.process(s, span, o)
        });
        let mut copy = original.clone();
        let (_, a) = run_stage(1, lag, &mics, (1000, 3000), (333, 11), |s, span, o| {
            copy.process(s, span, o)
        });
        let (_, b) = run_stage(1, lag, &mics, (1000, 3000), (2000, 99), |s, span, o| {
            original.process(s, span, o)
        });
        assert_eq!(bits(&a[0]), bits(&b[0]));
    }

    #[test]
    fn a_beam_set_mid_stream_applies_from_the_next_frame_and_the_talker_is_continuous() {
        let (statistics, learned, centre, mics) = learned_beam();
        let layout = line();
        let len = mics[0].len() as u64;
        let fresh = MvdrBeams::new(&layout, &identity(4), &[at(98.0)], TESTED).unwrap();
        let old = mvdr(&mut fresh.clone(), &mics);
        let new = mvdr(&mut learned.clone(), &mics);
        let mut beams = fresh;
        let lag = beams.timing().lag;
        let split = 30000u64;
        let (_, first) = run_stage(
            1,
            lag,
            &mics,
            (0, split),
            (split, u64::MAX),
            |s, span, o| beams.process(s, span, o),
        );
        beams
            .set_beam(0, &at(98.0), statistics.learned(0), &[])
            .unwrap();
        let (at_split, second) =
            run_stage(1, lag, &mics, (split, len), (4000, 13), |s, span, o| {
                beams.process(s, span, o)
            });
        let cut = (split - lag) as usize;
        assert_eq!(at_split, split - lag);
        assert_eq!(bits(&first[0]), bits(&old[0][..cut]));
        assert_eq!(bits(&second[0]), bits(&new[0][cut..]));
        // The talker alone through the beam, either side of the change.
        let talker: Vec<Vec<f32>> =
            arriving_wave(&arrivals(&layout, &at(98.0)), BAND, 1 << 16, 1.0, 72).mics;
        let mut beams = MvdrBeams::new(&layout, &identity(4), &[at(98.0)], TESTED).unwrap();
        let (_, before) = run_stage(
            1,
            lag,
            &talker,
            (0, split),
            (split, u64::MAX),
            |s, span, o| beams.process(s, span, o),
        );
        beams
            .set_beam(0, &at(98.0), statistics.learned(0), &[])
            .unwrap();
        let (_, after) = run_stage(
            1,
            lag,
            &talker,
            (split, len),
            (len, u64::MAX),
            |s, span, o| beams.process(s, span, o),
        );
        let span = 4000;
        let either = [
            (&before[0][cut - span..cut], &centre[cut - span..cut]),
            (&after[0][..span], &centre[cut..cut + span]),
        ];
        for (side, (out, centre)) in either.iter().enumerate() {
            let passed = power_db(out) - power_db(centre);
            assert!(
                passed.abs() <= 0.1,
                "side {side}: the talker at {passed:.2} dB"
            );
        }
    }

    #[test]
    fn a_bad_block_is_refused_and_lost_flushes() {
        let mics = two_blocks();
        let layout = line();
        let mut beams =
            MvdrBeams::new(&layout, &identity(4), &[at(60.0), at(120.0)], TESTED).unwrap();
        let lag = beams.timing().lag;
        let mut clean = beams.clone();
        run_stage(2, lag, &mics, (0, 100), (100, u64::MAX), |s, span, o| {
            beams.process(s, span, o)
        });
        run_stage(2, lag, &mics, (0, 100), (100, u64::MAX), |s, span, o| {
            clean.process(s, span, o)
        });
        let at_ = 100 - lag;
        let mut nan = mics.clone();
        nan[2][150] = f32::NAN;
        let cases: Vec<(&[Vec<f32>], u64, usize, MvdrError)> = vec![
            (
                &mics[..3],
                100,
                2,
                MvdrError::MicCount {
                    expected: 4,
                    got: 3,
                },
            ),
            (
                &mics[..],
                100,
                3,
                MvdrError::OutputCount {
                    expected: 2,
                    got: 3,
                },
            ),
            (
                &mics[..],
                101,
                2,
                MvdrError::Span(SpanError::NotContinuous {
                    expected: 100,
                    got: 101,
                }),
            ),
            (&nan[..], 100, 2, MvdrError::NonFinite),
        ];
        for (inputs, from, outputs, error) in cases {
            let views = views(inputs);
            let source = Planar::new(STREAM, 0, &views).unwrap();
            let mut out = vec![vec![7.0f32; 100]; outputs];
            let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            let mut sink = PlanarMut::new(at_, &mut slices).unwrap();
            assert_eq!(
                beams.process(&source, Span::new(from, 200).unwrap(), &mut sink),
                Err(error)
            );
            assert!(out.iter().flatten().all(|&y| y == 7.0), "{error:?}");
        }
        let mut tail = vec![vec![7.0f32; 200]; 2];
        let mut slices: Vec<&mut [f32]> = tail.iter_mut().map(Vec::as_mut_slice).collect();
        let waiting = Span::new(at_, 100).unwrap();
        assert_eq!(
            beams.lost(&mut PlanarMut::new(0, &mut slices).unwrap()),
            Ok(waiting)
        );
        let padded: Vec<Vec<f32>> = mics
            .iter()
            .map(|c| {
                c[..100]
                    .iter()
                    .copied()
                    .chain(vec![0.0; lag as usize])
                    .collect()
            })
            .collect();
        let (_, want) = run_stage(
            2,
            lag,
            &padded,
            (100, 100 + lag),
            (lag, u64::MAX),
            |s, span, o| clean.process(s, span, o),
        );
        for b in 0..2 {
            assert_eq!(bits(&tail[b][at_ as usize..100]), bits(&want[b]));
        }
    }

    /// What beam 0 at 98 degrees on the line puts out for a talker there
    /// over an interferer at 30 degrees, its statistics learned from the
    /// interferer, with each microphone's frames `gains[m]` times and
    /// `delays[m]` frames late and the stages told `calibration`.
    fn through_error(gains: &[f32], delays: &[usize], calibration: &Calibration) -> Vec<f32> {
        let layout = line();
        let (_, interferer) = wave(&layout, &at(30.0), 81);
        let (_, talker) = wave(&layout, &at(98.0), 82);
        let heard = late(&with_noise(&interferer, 1e-3, 83), gains, delays);
        let mixed: Vec<Vec<f32>> = talker
            .iter()
            .zip(&interferer)
            .map(|(a, b)| sum(a, b))
            .collect();
        let statistics = learn(&layout, calibration, &on_line(), &at(98.0), &heard);
        let mut beams = MvdrBeams::new(&layout, calibration, &[at(98.0)], TESTED).unwrap();
        beams
            .set_beam(0, &at(98.0), statistics.learned(0), &[])
            .unwrap();
        mvdr(&mut beams, &late(&mixed, gains, delays)).swap_remove(0)
    }

    #[test]
    fn a_stated_delay_is_undone_in_the_learned_beam_and_one_not_stated_is_not() {
        let (gains, delays) = ([1.0; 4], MISMATCH_DELAYS);
        let baseline = through_error(&gains, &[0; 4], &identity(4));
        let stated = through_error(&gains, &delays, &gain_and_delay(&gains, &mismatch_delays()));
        let unstated = through_error(&gains, &delays, &identity(4));
        // The first frames of the late microphones are zeros where the
        // others' are not.
        let skip = 1024;
        let below = |got: &[f32]| {
            let residual: Vec<f32> = got[skip..]
                .iter()
                .zip(&baseline[skip..])
                .map(|(y, s)| y - s)
                .collect();
            10.0 * (mean_square(&baseline[skip..]) / mean_square(&residual)).log10()
        };
        let (stated, unstated) = (below(&stated), below(&unstated));
        assert!(stated >= 30.0, "stated: {stated:.1} dB");
        assert!(unstated < 30.0, "not stated: {unstated:.1} dB");
    }

    #[test]
    fn under_a_stated_gain_the_learned_filters_pass_the_region_and_hold_the_floor() {
        let layout = line();
        let gains = MISMATCH_GAINS;
        let calibration = gain_and_delay(&gains, &[0.0; 4]);
        let (_, interferer) = wave(&layout, &at(30.0), 91);
        let heard = late(&with_noise(&interferer, 1e-3, 92), &gains, &[0; 4]);
        let statistics = learn(&layout, &calibration, &on_line(), &at(98.0), &heard);
        let mut beams = MvdrBeams::new(&layout, &calibration, &[at(98.0)], TESTED).unwrap();
        beams
            .set_beam(0, &at(98.0), statistics.learned(0), &[])
            .unwrap();
        let (low, high, least) = realised(&beams, &layout, &at(98.0));
        assert!(
            low > -0.1 && high < 0.1,
            "the region from {low:.3} to {high:.3} dB"
        );
        assert!(
            least >= -10.1,
            "the least white noise gain is {least:.2} dB"
        );
    }

    #[test]
    fn a_new_calibration_is_read_at_each_beams_next_design() {
        let layout = line();
        let regions = [at(60.0), at(120.0)];
        let calibration = mismatch();
        let mut told = MvdrBeams::new(&layout, &identity(4), &regions, TESTED).unwrap();
        let mut built = MvdrBeams::new(&layout, &calibration, &regions, TESTED).unwrap();
        let before = [taps(&told, 0), taps(&told, 1)];
        told.set_calibration(&calibration).unwrap();
        assert_eq!(told.calibration(), &calibration);
        assert_eq!([taps(&told, 0), taps(&told, 1)], before);
        let (covariances, updates) = by_hand(4, TESTED.settled);
        let noise = Learned::new(BLOCK, 4, &covariances, &updates).unwrap();
        told.set_beam(0, &regions[0], Some(noise), &[at(10.0)])
            .unwrap();
        built
            .set_beam(0, &regions[0], Some(noise), &[at(10.0)])
            .unwrap();
        assert_eq!(told.bank.filters(0), built.bank.filters(0));
        assert_eq!(taps(&told, 1), before[1], "beam 1 waits for its own design");
        assert_ne!(taps(&told, 0), before[0]);
    }

    #[test]
    fn a_calibration_of_another_shape_is_refused_changing_nothing() {
        let layout = line();
        let mut beams = MvdrBeams::new(&layout, &mismatch(), &[at(98.0)], TESTED).unwrap();
        let untouched = beams.clone();
        assert_eq!(
            beams.set_calibration(&identity(5)),
            Err(MvdrError::CalibrationMics {
                expected: 4,
                got: 5
            })
        );
        assert_eq!(
            beams.set_calibration(&Calibration::identity(4, 129).unwrap()),
            Err(MvdrError::CalibrationPoints {
                expected: 2,
                got: 129
            })
        );
        assert_eq!(beams.calibration(), &mismatch());
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(2000, 0.1, 631 + m)).collect();
        let got = mvdr(&mut beams, &mics);
        let want = mvdr(&mut untouched.clone(), &mics);
        assert_eq!(bits(&got[0]), bits(&want[0]));
    }
}
