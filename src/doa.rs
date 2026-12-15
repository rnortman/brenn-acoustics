//! The direction of arrival of the dominant source on a line of microphones.
//!
//! [`Direction`] estimates it at a fixed interval from the microphones'
//! frames. It is a stage on the stage protocol, the `brenn_stage` crate: it
//! reads the microphones through a [`FrameSource`] and reports each reading
//! as a [`Message`]. Angles and channels are those of
//! [`crate::array::LineArray`].
//!
//! "Frame" is the crate's unit of time, one sample instant, here as in
//! [`crate::filter`] and [`crate::echo`]. The analysis length is a
//! [`DirectionConfig::window`] of frames, and a reading's place in the stream
//! is the span of its message: the frames it describes.
//!
//! **Clocks.** One input stream, so one clock: every microphone channel is a
//! channel of it, and the array's spacing is in frames of that clock at its
//! nominal rate. Readings are stamped with the microphones' stream and the
//! window's span, indices of that clock in one epoch, naming no epoch.
//! `window` and `hop` are frames of that clock; the stage reads no rate, and
//! the seconds and hertz in this documentation are at a nominal 16 kHz. A
//! reading is a function of its window's frames alone, so it does not depend
//! on the epoch.

use crate::array::LineArray;
use crate::delay::{spectrum_into, unit_phasor};
use crate::fft::Fft;
use crate::spectrum::Complex;
use crate::stage_io::{all_finite, copy_from};
use brenn_stage::{Cursor, FrameSource, Message, MessageSink, Span, SpanError, Timing, check_held};
use std::f64::consts::PI;
use std::fmt;

/// The shortest and longest analysis windows accepted, in frames. The cap
/// bounds the history a [`Direction`] keeps: 65 536 frames is 4 s at a
/// nominal 16 kHz.
const MIN_WINDOW: usize = 8;
const MAX_WINDOW: usize = 1 << 16;

/// How [`Direction`] reads its microphones. There is no default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionConfig {
    /// The analysis length in frames of the microphones' clock: a power of
    /// two from 8 to 65 536. The tested value is 1024.
    pub window: usize,
    /// The interval between readings in frames of the microphones' clock,
    /// from 1 to `window`. The tested value is 256.
    pub hop: usize,
    /// The least peak that counts as an estimate, within `(0, 1)`. The
    /// tested value is 0.2.
    pub min_peak: f32,
}

/// One estimate of the direction of the dominant source, the body of a
/// [`Message`] stamped with the microphones' stream and the `window` frames
/// it describes, in one epoch of their clock. A function of those frames
/// alone, so it does not depend on the epoch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    /// The angle from the array's axis in radians, within `[0, pi]`, or
    /// `None` for no estimate.
    pub angle: Option<f32>,
    /// The steered response at its largest: 1 for one plane wave alone,
    /// about 0 for sound independent from microphone to microphone, 0 when
    /// no bin was used. Reported with or without an angle.
    pub peak: f32,
}

/// Why [`Direction`] refused its configuration or its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectionError {
    /// The window, in frames, is not a power of two from 8 to 65 536.
    WindowOutOfRange { window: usize },
    /// The hop, in frames, is not within `1..=window`.
    HopOutOfRange { hop: usize },
    /// The least peak is not within `(0, 1)`.
    MinPeakOutOfRange,
    /// The microphones have `got` channels where the array has `expected`.
    MicCount { expected: usize, got: usize },
    /// A span does not continue, or the microphones do not hold it: indices
    /// of the microphones' clock.
    Span(SpanError),
    /// A sample is NaN or infinite.
    NonFinite,
}

impl fmt::Display for DirectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DirectionError::WindowOutOfRange { window } => write!(
                f,
                "window {window} is not a power of two from {MIN_WINDOW} to {MAX_WINDOW}"
            ),
            DirectionError::HopOutOfRange { hop } => {
                write!(f, "hop {hop} is not within 1..=window")
            }
            DirectionError::MinPeakOutOfRange => {
                write!(f, "the least peak is not within (0, 1)")
            }
            DirectionError::MicCount { expected, got } => write!(
                f,
                "{got} microphone channels where the array has {expected}"
            ),
            DirectionError::Span(error) => error.fmt(f),
            DirectionError::NonFinite => write!(f, "a sample is not finite"),
        }
    }
}

impl std::error::Error for DirectionError {}

impl From<SpanError> for DirectionError {
    fn from(error: SpanError) -> DirectionError {
        DirectionError::Span(error)
    }
}

/// The direction of the dominant source, read every `hop` frames from the
/// last `window`.
///
/// **The method** is the steered response power with the phase transform.
/// Each microphone's `window` frames are tapered by the raised cosine
/// `0.5 - 0.5 cos(2 pi (i + 0.5) / window)` and transformed. Of the bins
/// strictly between zero and half the rate, a bin is used when every
/// microphone's bin has a non-zero magnitude; for each used bin and each
/// pair of microphones the cross-spectrum is divided by its magnitude. For
/// each of `G = 2 * ceil(4 (M - 1) * spacing) + 1` candidate directions,
/// evenly spaced in `cos(angle)` from -1 to 1 and so a quarter frame or less
/// apart in delay across the whole array, the pairs' terms are turned back
/// by the delay that direction implies and summed. The sum is divided by the
/// pairs times the bins used, so one plane wave alone gives 1 and sound
/// independent from microphone to microphone about 0. The estimate is the
/// candidate with the largest sum, moved between candidates by a parabola
/// through its two neighbours when it has two and both lie below it,
/// clamped to `[-1, 1]`; the angle is its arccosine. This search is
/// [`crate::pair_response::LineScan`]'s, which a caller with spectra of its
/// own, pairs to choose or a calibration uses in its place.
///
/// **No estimate** when fewer than half the bins are used, which covers
/// silence, or when the peak is below `min_peak`, which covers sound that is
/// not coherent across the microphones.
///
/// **What it is not.** It has no notion of speech: it reports the dominant
/// coherent source, whatever that is. Sound that is the same on every
/// microphone, such as hum or a common electrical tone, is a coherent source
/// at broadside and is reported as one; [`crate::filter::HighPass`] on every
/// channel removes rumble and leaves the delays between channels as they
/// were. Every bin weighs alike, so a source that fills little of the band
/// has a low peak. Near the axis `cos(angle)` barely changes with the angle,
/// so there the angle is coarse and can snap to the axis itself. Two sources
/// of nearly equal strength can take the estimate in turn from reading to
/// reading.
///
/// **Readings and their spans.** The first span consumed after construction
/// or [`Direction::lost`] anchors a grid at its start `a`. Reading `k` is
/// emitted when frame `a + k * hop + window - 1` is consumed, stamped with
/// the microphones' stream and the span `[a + k * hop, a + k * hop +
/// window)`, the frames it describes. A reading is a function of those
/// frames alone, so any state run over a span of `window` frames gives the
/// one reading for that span, to the bit, whatever it consumed before the
/// anchor: this is how a caller asks for the direction of a span it chooses.
/// A span shorter than `window` gives no reading.
///
/// **Timing.** `lag` is `window - 1`, straight after an anchor; once a
/// reading has been made the next follows within `hop` frames. `context` is
/// 0: a reading's content does not depend on where the stage started, but
/// its position does, as readings sit on the grid of the anchor.
///
/// **Cost, per reading**: `M` transforms of `window` points and
/// `(M - 1) * G * window / 2` complex multiply-adds for the search, each
/// candidate's phasor advanced from bin to bin. For four microphones 1.54
/// frames apart at a window of 1024 that is four transforms and about 60 000
/// multiply-adds.
///
/// **Memory**, allocated at construction and never per call: `M * window`
/// samples of window, `M * window` complex values of spectra, the
/// transform's `window / 2` twiddles, `(M - 1) * window / 2` cross terms,
/// `(M - 1) * G` phasors and `G` sums. A call emits at most
/// `len / hop + 1` messages for a span of `len` frames, each a `Copy` body.
// TODO(line-stages-read-no-calibration): the candidates' phasors are of the line's spacing alone and read no `Calibration`; take each microphone's stated phase out of the pairs' terms.
#[derive(Clone, Debug)]
pub struct Direction {
    mics: usize,
    config: DirectionConfig,
    /// The candidates' cosines, from -1 to 1.
    candidates: Vec<f64>,
    /// For microphones `d` apart and candidate `g`, at `(d - 1) * G + g`, the
    /// phasor that turns a bin's term back by that candidate's delay from
    /// one bin to the next: `e^(-2 pi i d spacing cos / window)`.
    steps: Vec<(f64, f64)>,
    /// The transform of `window` points.
    fft: Fft,
    /// Per microphone, at `m * window`, the window being filled: its first
    /// `filled` frames, from frame `start` of the stream.
    lines: Vec<f32>,
    /// The stream index of the first frame of the window being filled.
    start: u64,
    /// Frames of the window being filled that have been consumed.
    filled: usize,
    cursor: Cursor,
    /// Per microphone, at `m * window`, the spectrum of its window.
    spectra: Vec<Complex>,
    /// For microphones `d` apart, at `(d - 1) * bins + k`: the sum over
    /// every such pair of bin `k`'s cross-spectrum divided by its
    /// magnitude, zero for a bin not used.
    cross: Vec<Complex>,
    /// Per microphone, the unit phasor of the bin in hand.
    phasors: Vec<Complex>,
    /// Per candidate, its steered response.
    sums: Vec<f64>,
}

impl Direction {
    /// A direction estimate for `array`, nothing consumed. Refuses a
    /// `window`, `hop` or `min_peak` out of range.
    pub fn new(array: LineArray, config: DirectionConfig) -> Result<Direction, DirectionError> {
        let window = config.window;
        if !(window.is_power_of_two() && (MIN_WINDOW..=MAX_WINDOW).contains(&window)) {
            return Err(DirectionError::WindowOutOfRange { window });
        }
        if !(1..=window).contains(&config.hop) {
            return Err(DirectionError::HopOutOfRange { hop: config.hop });
        }
        if !(config.min_peak > 0.0 && config.min_peak < 1.0) {
            return Err(DirectionError::MinPeakOutOfRange);
        }
        let mics = array.mics();
        let spacing = f64::from(array.spacing());
        let half = (4.0 * (mics - 1) as f64 * spacing).ceil() as usize;
        let count = 2 * half + 1;
        let candidates: Vec<f64> = (0..count)
            .map(|g| (g as f64 - half as f64) / half as f64)
            .collect();
        let steps = (1..mics)
            .flat_map(|d| {
                candidates.iter().map(move |cos| {
                    let turn = -2.0 * PI * d as f64 * spacing * cos / window as f64;
                    (turn.cos(), turn.sin())
                })
            })
            .collect();
        Ok(Direction {
            mics,
            config,
            candidates,
            steps,
            fft: Fft::new(window),
            lines: vec![0.0; mics * window],
            start: 0,
            filled: 0,
            cursor: Cursor::new(),
            spectra: vec![Complex::ZERO; mics * window],
            cross: vec![Complex::ZERO; (mics - 1) * (window / 2)],
            phasors: vec![Complex::ZERO; mics],
            sums: vec![0.0; count],
        })
    }

    /// The stage's lag, `window - 1`, and its context, 0, as the
    /// [type's documentation](Direction) states them.
    pub fn timing(&self) -> Timing {
        Timing {
            lag: self.config.window as u64 - 1,
            context: 0,
        }
    }

    /// Consumes `span` of `mics`, one channel per microphone, continuing from
    /// the last span consumed, and emits to `messages`, in order, every
    /// reading whose window the span completes. A span of no frames returns
    /// at once, having checked and changed nothing.
    ///
    /// Refuses, in this order and before anything changes (the estimate and
    /// `messages` are untouched): microphones of other than the array's
    /// count of channels, a span that does not start where the last one
    /// ended (unless it is the first since construction or
    /// [`Direction::lost`]), a source that does not hold the span, and a
    /// sample in the span that is not finite.
    pub fn process(
        &mut self,
        mics: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        messages: &mut impl MessageSink<Message<Reading>>,
    ) -> Result<(), DirectionError> {
        if span.is_empty() {
            return Ok(());
        }
        if mics.channels() != self.mics {
            return Err(DirectionError::MicCount {
                expected: self.mics,
                got: mics.channels(),
            });
        }
        self.cursor.check(span)?;
        check_held(mics, span)?;
        if !all_finite(mics, self.mics, span) {
            return Err(DirectionError::NonFinite);
        }

        if !self.cursor.anchored() {
            self.start = span.start();
            self.filled = 0;
        }
        let stream = mics.stream();
        let window = self.config.window;
        let hop = self.config.hop;
        let mut at = span.start();
        while at < span.end() {
            let take = ((window - self.filled) as u64).min(span.end() - at);
            let piece = Span::from_len(at, take).expect("a piece within the span");
            for m in 0..self.mics {
                let line = &mut self.lines[m * window..(m + 1) * window];
                copy_from(mics, m, piece, &mut line[self.filled..]);
            }
            self.filled += take as usize;
            at += take;
            if self.filled == window {
                let (angle, peak) = self.estimate();
                messages.emit(Message {
                    stream,
                    span: Span::new(self.start, at).expect("a window ends where it completes"),
                    body: Reading { angle, peak },
                });
                for m in 0..self.mics {
                    self.lines[m * window..(m + 1) * window].copy_within(hop.., 0);
                }
                self.filled = window - hop;
                self.start += hop as u64;
            }
        }
        self.cursor.advance(span);
        Ok(())
    }

    /// States a discontinuity: frames after the last frame consumed that the
    /// stage will not be given, a loss of known length or a break alike. It
    /// takes no index. The partial window is dropped and the next span
    /// consumed anchors a new grid at whatever index it starts. Writes and
    /// emits nothing, since a reading needs a whole window.
    pub fn lost(&mut self) {
        self.filled = 0;
        self.cursor.lost();
    }

    /// The angle, or `None`, and the peak for the full window in `lines`.
    fn estimate(&mut self) -> (Option<f32>, f32) {
        let window = self.config.window;
        let bins = window / 2;
        let mics = self.mics;
        for m in 0..mics {
            let range = m * window..(m + 1) * window;
            spectrum_into(
                &self.lines[range.clone()],
                true,
                &self.fft,
                &mut self.spectra[range],
            );
        }
        self.cross.fill(Complex::ZERO);
        let mut used = 0usize;
        for k in 1..bins {
            let spectra = &self.spectra;
            let whole = self.phasors.iter_mut().enumerate().all(|(m, slot)| {
                unit_phasor(spectra[m * window + k])
                    .map(|u| *slot = u)
                    .is_some()
            });
            if !whole {
                continue;
            }
            used += 1;
            for d in 1..mics {
                let term = &mut self.cross[(d - 1) * bins + k];
                for i in 0..mics - d {
                    *term = term.add(self.phasors[i].conj().mul(self.phasors[i + d]));
                }
            }
        }
        if used == 0 {
            return (None, 0.0);
        }
        let pairs = mics * (mics - 1) / 2;
        let scale = 1.0 / (pairs * used) as f64;
        let count = self.candidates.len();
        for g in 0..count {
            let mut total = 0.0;
            for d in 1..mics {
                let step = self.steps[(d - 1) * count + g];
                let mut turn = step;
                for term in &self.cross[(d - 1) * bins + 1..d * bins] {
                    total += f64::from(term.re) * turn.0 - f64::from(term.im) * turn.1;
                    turn = (
                        turn.0 * step.0 - turn.1 * step.1,
                        turn.0 * step.1 + turn.1 * step.0,
                    );
                }
            }
            self.sums[g] = total * scale;
        }
        let sums = &self.sums;
        let best = (1..count).fold(0, |best, g| if sums[g] > sums[best] { g } else { best });
        let peak = sums[best] as f32;
        if 2 * used < bins - 1 || peak < self.config.min_peak {
            return (None, peak);
        }
        let mut cos = self.candidates[best];
        if best > 0 && best + 1 < count {
            let (below, here, above) = (sums[best - 1], sums[best], sums[best + 1]);
            if below < here && above < here {
                let offset = 0.5 * (below - above) / (below - 2.0 * here + above);
                cos += offset * (self.candidates[1] - self.candidates[0]);
            }
        }
        (Some(cos.clamp(-1.0, 1.0).acos() as f32), peak)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::{
        DEGREE, low_passed, plane_wave, sum, test_array, tilted_plane_wave, white, with_noise,
    };
    use brenn_stage::{Pieces, Planar, StreamKey};

    const CONFIG: DirectionConfig = DirectionConfig {
        window: 1024,
        hop: 256,
        min_peak: 0.2,
    };

    const STREAM: StreamKey = StreamKey(3);

    type Found = Vec<Message<Reading>>;

    /// What `direction` emits for `mics`, a stream whose first frame is
    /// `first`, consumed over `[from, to)` in spans of at most `step` frames,
    /// read through pieces of at most `most` frames.
    fn run(
        direction: &mut Direction,
        mics: &[Vec<f32>],
        first: u64,
        (from, to): (u64, u64),
        step: u64,
        most: u64,
    ) -> Found {
        let views: Vec<&[f32]> = mics.iter().map(Vec::as_slice).collect();
        let source = Pieces::new(Planar::new(STREAM, first, &views).unwrap(), most);
        let mut found = Vec::new();
        let mut at = from;
        while at < to {
            let end = (at + step).min(to);
            direction
                .process(&source, Span::new(at, end).unwrap(), &mut |m| found.push(m))
                .unwrap();
            at = end;
        }
        found
    }

    /// Every reading of `mics`, a stream from frame 0, consumed as one span
    /// by a fresh estimate.
    fn readings(mics: &[Vec<f32>]) -> Found {
        let len = mics[0].len() as u64;
        let mut direction = Direction::new(test_array(), CONFIG).unwrap();
        run(&mut direction, mics, 0, (0, len), len, u64::MAX)
    }

    /// A message to the bit: its stream, its span, its angle and its peak.
    fn key(m: &Message<Reading>) -> (StreamKey, Span, Option<u32>, u32) {
        (
            m.stream,
            m.span,
            m.body.angle.map(f32::to_bits),
            m.body.peak.to_bits(),
        )
    }

    fn keys(found: &[Message<Reading>]) -> Vec<(StreamKey, Span, Option<u32>, u32)> {
        found.iter().map(key).collect()
    }

    /// The largest error of `readings` from `angle`, in degrees. Panics on a
    /// reading without an angle.
    fn worst_error(readings: &[Message<Reading>], angle: f32) -> f32 {
        readings
            .iter()
            .map(|r| {
                let got = r.body.angle.unwrap_or_else(|| panic!("no angle in {r:?}"));
                (got - angle).abs() / DEGREE
            })
            .fold(0.0, f32::max)
    }

    #[test]
    fn the_candidates_are_a_quarter_frame_apart_or_less() {
        let direction = Direction::new(test_array(), CONFIG).unwrap();
        assert_eq!(direction.candidates.len(), 39);
        assert_eq!(direction.candidates[0], -1.0);
        assert_eq!(direction.candidates[19], 0.0);
        assert_eq!(direction.candidates[38], 1.0);
        assert_eq!(direction.steps.len(), 3 * 39);
    }

    #[test]
    fn the_timing_is_a_window_less_one_and_no_context() {
        let direction = Direction::new(test_array(), CONFIG).unwrap();
        assert_eq!(
            direction.timing(),
            Timing {
                lag: 1023,
                context: 0
            }
        );
    }

    #[test]
    fn one_plane_wave_alone_peaks_near_one() {
        for angle in [30.0, 90.0, 150.0] {
            let wave = plane_wave(&test_array(), angle * DEGREE, (0.0, 0.5), 4096, 0.1, 501);
            for reading in readings(&wave.mics) {
                assert!(reading.body.peak >= 0.95, "source at {angle}: {reading:?}");
                assert!(
                    reading.body.peak <= 1.0 + 1e-5,
                    "source at {angle}: {reading:?}"
                );
            }
        }
    }

    #[test]
    fn a_white_source_over_noise_is_found_within_three_degrees_off_the_axis() {
        for step in 2..=10 {
            let angle = 15.0 * step as f32 * DEGREE;
            let wave = plane_wave(&test_array(), angle, (0.0, 0.5), 8192, 0.1, 511 + step);
            let found = readings(&with_noise(&wave.mics, 0.01, 521 + 10 * step));
            assert_eq!(found.len(), 29);
            let error = worst_error(&found, angle);
            assert!(error <= 3.0, "source at {}: {error:.2} degrees", 15 * step);
        }
    }

    #[test]
    fn a_white_source_over_noise_near_the_axis_is_found_within_twenty_degrees() {
        for degrees in [0.0, 15.0, 165.0, 180.0] {
            let angle = degrees * DEGREE;
            let wave = plane_wave(&test_array(), angle, (0.0, 0.5), 8192, 0.1, 531);
            let found = readings(&with_noise(&wave.mics, 0.01, 541));
            let error = worst_error(&found, angle);
            assert!(error <= 20.0, "source at {degrees}: {error:.2} degrees");
        }
    }

    #[test]
    fn a_speech_like_source_over_noise_is_found_within_eight_degrees() {
        for step in 2..=10 {
            let angle = 15.0 * step as f32 * DEGREE;
            let wave = tilted_plane_wave(&test_array(), angle, 8192, 0.1, 551 + step);
            let found = readings(&with_noise(&wave.mics, 0.01, 561 + 10 * step));
            let error = worst_error(&found, angle);
            assert!(error <= 8.0, "source at {}: {error:.2} degrees", 15 * step);
        }
    }

    #[test]
    fn silence_gives_no_estimate_and_no_peak() {
        let found = readings(&vec![vec![0.0; 4096]; 4]);
        assert_eq!(found.len(), 13);
        for reading in found {
            assert_eq!(reading.body.angle, None);
            assert_eq!(reading.body.peak, 0.0);
        }
    }

    #[test]
    fn independent_noise_gives_no_estimate() {
        let len = 16384;
        let whites: Vec<Vec<f32>> = (0..4).map(|m| white(len, 0.1, 571 + m)).collect();
        let lows: Vec<Vec<f32>> = (0..4).map(|m| low_passed(len, 0.1, 581 + m)).collect();
        for (name, mics) in [("white", whites), ("low-passed", lows)] {
            for reading in readings(&mics) {
                assert_eq!(reading.body.angle, None, "{name}: {reading:?}");
                assert!(reading.body.peak < 0.2, "{name}: {reading:?}");
            }
        }
    }

    #[test]
    fn a_weaker_second_source_does_not_move_the_estimate() {
        for (strong, weak) in [(60.0, 120.0), (90.0, 30.0), (135.0, 45.0)] {
            let len = 8192;
            let a = plane_wave(&test_array(), strong * DEGREE, (0.0, 0.5), len, 0.1, 591);
            let b = plane_wave(&test_array(), weak * DEGREE, (0.0, 0.5), len, 0.025, 601);
            let both: Vec<Vec<f32>> = a.mics.iter().zip(&b.mics).map(|(x, y)| sum(x, y)).collect();
            let found = readings(&with_noise(&both, 0.01, 611));
            let error = worst_error(&found, strong * DEGREE);
            assert!(error <= 5.0, "{strong} over {weak}: {error:.2} degrees");
        }
    }

    #[test]
    fn readings_fall_due_after_a_window_and_every_hop_after() {
        let len = 3000;
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(len, 0.1, 621 + m)).collect();
        for (window, hop) in [(1024, 256), (8, 1), (64, 64), (256, 100)] {
            let config = DirectionConfig {
                window,
                hop,
                min_peak: 0.2,
            };
            let mut direction = Direction::new(test_array(), config).unwrap();
            let found = run(&mut direction, &mics, 0, (0, len as u64), 333, u64::MAX);
            let ends: Vec<u64> = found.iter().map(|r| r.span.end()).collect();
            let want: Vec<u64> = (window..=len).step_by(hop).map(|f| f as u64).collect();
            assert_eq!(ends, want, "window {window}, hop {hop}");
            assert!(
                found
                    .iter()
                    .all(|r| r.span.len() == window as u64 && r.stream == STREAM),
                "window {window}, hop {hop}"
            );
        }
    }

    #[test]
    fn readings_sit_on_the_grid_of_the_anchor() {
        let len = 3000;
        let first = 5000;
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(len, 0.1, 691 + m)).collect();
        let anchor = first + 37;
        let mut direction = Direction::new(test_array(), CONFIG).unwrap();
        let found = run(
            &mut direction,
            &mics,
            first,
            (anchor, first + len as u64),
            211,
            13,
        );
        let starts: Vec<u64> = found.iter().map(|r| r.span.start()).collect();
        let want: Vec<u64> = (0..)
            .map(|k| anchor + k * 256)
            .take_while(|s| s + 1024 <= first + len as u64)
            .collect();
        assert_eq!(starts, want);
    }

    #[test]
    fn a_reading_describes_the_last_window_fed() {
        let len = 4096;
        let wave = plane_wave(&test_array(), 70.0 * DEGREE, (0.0, 0.5), len, 0.1, 631);
        let mics = with_noise(&wave.mics, 0.01, 641);
        let whole = readings(&mics);
        assert!(!whole.is_empty());
        // A used state: it has consumed a stretch and made readings of its own.
        let mut used = Direction::new(test_array(), CONFIG).unwrap();
        run(&mut used, &mics, 0, (0, 2900), 2900, u64::MAX);
        for reading in &whole {
            let span = (reading.span.start(), reading.span.end());
            let mut fresh = Direction::new(test_array(), CONFIG).unwrap();
            let alone = run(&mut fresh, &mics, 0, span, 1024, 7);
            assert_eq!(keys(&alone), keys(&[*reading]));
            used.lost();
            let again = run(&mut used, &mics, 0, span, 100, 7);
            assert_eq!(keys(&again), keys(&[*reading]));
        }
    }

    #[test]
    fn any_cut_into_spans_and_pieces_gives_the_same_readings() {
        let len = 4096;
        let wave = plane_wave(&test_array(), 50.0 * DEGREE, (0.0, 0.5), len, 0.1, 651);
        let mics = with_noise(&wave.mics, 0.01, 661);
        let whole = readings(&mics);
        for (step, most) in [(1, u64::MAX), (7, u64::MAX), (160, u64::MAX), (333, 5)] {
            let mut direction = Direction::new(test_array(), CONFIG).unwrap();
            let found = run(&mut direction, &mics, 0, (0, len as u64), step, most);
            assert_eq!(
                keys(&found),
                keys(&whole),
                "spans of {step}, pieces of {most}"
            );
        }
    }

    #[test]
    fn lost_drops_the_partial_window_and_reanchors() {
        let len = 4096;
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(len, 0.1, 701 + m)).collect();
        let mut direction = Direction::new(test_array(), CONFIG).unwrap();
        direction.lost();
        assert!(run(&mut direction, &mics, 0, (0, 700), 700, u64::MAX).is_empty());
        direction.lost();
        direction.lost();
        // Anchored again lower than where it was, the grid starts there.
        let found = run(&mut direction, &mics, 0, (300, 2000), 2000, u64::MAX);
        let mut fresh = Direction::new(test_array(), CONFIG).unwrap();
        let want = run(&mut fresh, &mics, 0, (300, 2000), 2000, u64::MAX);
        assert_eq!(found[0].span, Span::new(300, 1324).unwrap());
        assert_eq!(keys(&found), keys(&want));
    }

    #[test]
    fn an_empty_span_returns_at_once() {
        let mics = vec![vec![0.5f32; 10]; 4];
        let views: Vec<&[f32]> = mics.iter().map(Vec::as_slice).collect();
        let source = Planar::new(STREAM, 0, &views).unwrap();
        let mut direction = Direction::new(test_array(), CONFIG).unwrap();
        let mut none = |_: Message<Reading>| panic!("a reading of no frames");
        let far = Span::new(99, 99).unwrap();
        assert_eq!(direction.process(&source, far, &mut none), Ok(()));
        assert!(!direction.cursor.anchored());
        let span = Span::new(0, 10).unwrap();
        assert_eq!(direction.process(&source, span, &mut none), Ok(()));
        assert_eq!(direction.process(&source, far, &mut none), Ok(()));
        assert_eq!(direction.cursor.end(), 10);
    }

    #[test]
    fn a_bad_configuration_is_refused() {
        let with = |window, hop, min_peak| {
            Direction::new(
                test_array(),
                DirectionConfig {
                    window,
                    hop,
                    min_peak,
                },
            )
            .err()
        };
        for window in [
            0,
            1,
            4,
            6,
            1000,
            1025,
            2 * MAX_WINDOW,
            1 << (usize::BITS - 1),
        ] {
            assert_eq!(
                with(window, 1, 0.2),
                Some(DirectionError::WindowOutOfRange { window }),
                "window {window}"
            );
        }
        for hop in [0, 1025] {
            assert_eq!(
                with(1024, hop, 0.2),
                Some(DirectionError::HopOutOfRange { hop }),
                "hop {hop}"
            );
        }
        for min_peak in [0.0, -0.1, 1.0, 1.5, f32::NAN, f32::INFINITY] {
            assert_eq!(
                with(1024, 256, min_peak),
                Some(DirectionError::MinPeakOutOfRange),
                "min_peak {min_peak}"
            );
        }
        assert_eq!(with(8, 8, 1e-6), None);
        assert_eq!(with(1024, 1024, 0.999), None);
    }

    /// The case of microphone channels of different lengths is not here: a
    /// source has one length for all its channels, and `Planar::new` refuses
    /// slices of different lengths.
    #[test]
    fn a_bad_block_is_refused_and_changes_nothing() {
        let first: Vec<Vec<f32>> = (0..4).map(|m| white(1000, 0.1, 671 + m)).collect();
        let second: Vec<Vec<f32>> = (0..4).map(|m| white(1000, 0.1, 681 + m)).collect();
        let mut clean = Direction::new(test_array(), CONFIG).unwrap();
        let mut refused = Direction::new(test_array(), CONFIG).unwrap();
        run(&mut clean, &first, 0, (0, 1000), 1000, u64::MAX);
        run(&mut refused, &first, 0, (0, 1000), 1000, u64::MAX);

        let good: Vec<&[f32]> = second.iter().map(Vec::as_slice).collect();
        let mut nan = second[2].clone();
        nan[500] = f32::NAN;
        let mut infinite = second[1].clone();
        infinite[0] = f32::INFINITY;
        let next = Span::new(1000, 2000).unwrap();
        let cases: Vec<(Vec<&[f32]>, u64, Span, DirectionError)> = vec![
            (
                good[..3].to_vec(),
                1000,
                next,
                DirectionError::MicCount {
                    expected: 4,
                    got: 3,
                },
            ),
            (
                vec![good[0], good[1], good[2], good[3], good[0]],
                1000,
                next,
                DirectionError::MicCount {
                    expected: 4,
                    got: 5,
                },
            ),
            (
                good.clone(),
                1001,
                Span::new(1001, 2001).unwrap(),
                DirectionError::Span(SpanError::NotContinuous {
                    expected: 1000,
                    got: 1001,
                }),
            ),
            (
                good.clone(),
                1001,
                next,
                DirectionError::Span(SpanError::NotHeld {
                    asked: next,
                    held: Span::new(1001, 2001).unwrap(),
                }),
            ),
            (
                vec![good[0], good[1], &nan, good[3]],
                1000,
                next,
                DirectionError::NonFinite,
            ),
            (
                vec![good[0], &infinite, good[2], good[3]],
                1000,
                next,
                DirectionError::NonFinite,
            ),
        ];
        for (inputs, first, span, error) in cases {
            let source = Planar::new(STREAM, first, &inputs).unwrap();
            let mut touched = false;
            assert_eq!(
                refused.process(&source, span, &mut |_| touched = true),
                Err(error)
            );
            assert!(!touched, "{error:?}: a reading was emitted");
        }
        let want = run(&mut clean, &second, 1000, (1000, 2000), 1000, u64::MAX);
        let got = run(&mut refused, &second, 1000, (1000, 2000), 1000, u64::MAX);
        assert!(!want.is_empty());
        assert_eq!(keys(&got), keys(&want));
    }

    #[test]
    fn a_span_error_reads_as_the_span_error() {
        let error = SpanError::NotContinuous {
            expected: 4,
            got: 9,
        };
        assert_eq!(DirectionError::from(error).to_string(), error.to_string());
    }
}
