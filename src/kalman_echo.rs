//! An echo canceller for several microphones against one reference: the
//! frequency-domain adaptive Kalman filter on a partitioned-block
//! (multidelay) filter.
//!
//! [`KalmanCanceller`] is a stage on the stage protocol, [`brenn_stage`]. It
//! reads the loudspeaker's reference, one channel, and the microphones, one
//! channel each, from two [`FrameSource`]s, and writes each microphone with
//! its estimate of the reference's echo taken out to a [`FrameSink`]. One
//! gain, computed from microphone 0, drives every microphone's filter. The
//! canceller is the stage's state: the caller creates it with
//! [`KalmanCanceller::new`], owns it and passes it to every call, and a
//! clone is a snapshot that continues exactly as the original would.
//!
//! # Clocks
//!
//! The reference and the microphones are on one clock, in one epoch:
//! [`KalmanCanceller::process`] reads reference frame `n` against microphone
//! frame `n`. Only the microphones' stream key is read; the reference's is
//! neither read nor compared, and the canceller does not check that the two
//! share a clock: that is its caller's to hold. A reference on another clock
//! is brought onto the microphones' clock by a stage that crosses clocks,
//! which writes it as a new stream there, and not by an argument of the
//! canceller. The reference is any one-channel stream on that clock.
//!
//! The output is on the microphones' clock and epoch, at their indices, and
//! every message is stamped with the microphones' stream. The canceller reads
//! no rate: [`BLOCK`], `partitions * BLOCK` and the lag are frames, and "tens
//! of seconds" and the tested setting below are at a nominal 16 kHz. A filter
//! read in one epoch is a valid prior in another: it is a function of the
//! room and of the two streams being on one clock, not of an index.
//!
//! # The recurrences
//!
//! The filter works on blocks of [`BLOCK`] frames with transforms of
//! `M = 2 BLOCK` points, keeping bins `0..=BLOCK`. For block `k`, counted
//! from 0, with `r` its reference frames, `x_c` microphone `c`'s, and `P`
//! the partitions:
//!
//! ```text
//! held   = sum r^2 < BLOCK * 1e-10
//! R(k)   = FFT [previous block's r ; r]                  zeros before the first
//! Y_c    = sum_{p < P} W_{c,p} R(k - p)
//! e_c    = x_c - last BLOCK frames of IFFT Y_c           the output
//! E_c    = FFT [0 ; e_c]
//! Psi    = |E_0|^2  where |E_0|^2 > Psi,  else  0.9 Psi + 0.1 |E_0|^2
//! D      = 1/2 sum_q Q_q |R(k - q)|^2 + Psi + 1e-12
//! unless held:
//!   W_{c,p} += (Q_p / D) conj(R(k - p)) E_c              every p, every c
//!   partition k mod P of each W_c: IFFT, frames BLOCK.. set to zero, FFT
//!   Q_p     = max(0, 1 - 1/2 (Q_p / D) |R(k - p)|^2) Q_p
//!   Q_p     = A^2 Q_p + (1 - A^2) |W_{0,p}|^2
//! ```
//!
//! per bin, with `W` starting at zero, `Q` at `1e-2` and `Psi` at zero. `Q`,
//! `Psi` and `D` are single and microphone 0's; each microphone has its own
//! `W`. `A` is the configuration's `drift`. The gain uses `Q` as it stood
//! before the block; the drift of `Q` uses microphone 0's `W` after the
//! block's update and constraint. Only one partition is constrained per
//! block, in rotation: the others carry a small part beyond `BLOCK` taps
//! until their turn.
//!
//! **The block and the lag.** [`KalmanCanceller::process`] consumes spans in
//! order and accepts any cut of the input: the output depends on the
//! sequence of frames consumed and on where in it [`KalmanCanceller::lost`]
//! and [`KalmanCanceller::set_filter`] were called, and on nothing else, and
//! a span of no frames does nothing. Output frame `n` is microphone frame `n`
//! with the echo estimate taken out. Blocks sit on a grid that starts at the
//! first span consumed after construction or after `lost`. A block's output
//! is written when its last frame is consumed, so the output lags the input
//! by up to `BLOCK - 1` frames, and a caller that consumes exact blocks gets
//! each one back in the same call. Frames of a block still filling are not
//! written until it completes or `lost` is called; a block that never
//! completes is never written.
//!
//! **Timing.** [`KalmanCanceller::timing`] states a lag of `BLOCK - 1` and a
//! context of `partitions * BLOCK`: the reference history the echo estimate
//! reads. Echo of reference played within it before a start, or before a
//! `lost`, is not cancelled. The figure is for a canceller that already holds
//! a filter: the filter it has learned is state, so its output never becomes
//! independent of where it started, and the time a filter of zeros takes to
//! converge is not context.
//!
//! **The hold.** A block whose own reference frames have a mean square under
//! `1e-10` adapts nothing: `W` and `Q` stay as they were. It still enters
//! the reference history, moves the constraint's rotation and updates
//! `Psi`. A reference of zeros leaves `W` at zero and the output the
//! microphone exactly.
//!
//! **Near end and microphone 0.** The gain falls when microphone 0's error
//! rises, so a near-end talker slows adaptation without a separate detector.
//! Because the gain is microphone 0's, noise or a near end on microphone 0
//! slows every microphone, and sound only another microphone hears does not
//! slow it.
//!
//! Microphone 0 has to hear the echo about as loudly as the other
//! microphones. Only microphone 0's error enters `Psi`, so another
//! microphone's step is not bounded by its own error. Where microphone 0 is
//! much quieter than another microphone, that microphone's filter overshoots
//! and its output is louder than its input for a while before it converges.
//! A microphone 0 of zeros while the reference plays makes every other
//! output grow by many orders of magnitude within a few blocks and drives `Q`
//! to zero. The canceller does not recover from that by itself, even after
//! microphone 0 carries the echo again: [`KalmanCanceller::set_filter`] with
//! a variance, called once microphone 0 carries the echo, restarts it, and
//! called while microphone 0 is still silent it does not. On a block that is
//! not held, an `output_power` far above `mic_power` is the sign. Which
//! channel is microphone 0 is the caller's choice.
//!
//! **Tracking.** At the tested setting a path replaced outright takes tens
//! of seconds to be followed again. A caller that knows the path moved sets
//! the filter it reads back with a larger variance.
//!
//! **Observations.** For each block it completes, `process` emits one
//! [`Message`] of an [`Observation`] per microphone, in microphone order,
//! each stamped with the microphones' stream and the block's span: whether
//! the block was held, and the microphone's mean square as consumed and as
//! written. The bodies are plain `Copy` data, and a call over `n` frames
//! emits at most `mics * (n / BLOCK + 1)` messages.
//! `10 log10(mic_power / output_power)` is the block's cancellation depth.
//! `held` says the block's own reference was under the hold; it does not say
//! the block had no echo: for `P` blocks after playback stops the echo of
//! what was played is still in the microphones, is cancelled from the
//! history, and the depth of those blocks is real.
//!
//! **Lost samples.** [`KalmanCanceller::lost`] states a discontinuity: frames
//! the canceller will not be given after the last frame consumed, a loss of
//! any length, known or not (a break), of either input, since one span serves
//! both, or the start of a new epoch. Frames
//! waiting in a partial block are cancelled at once with the weights as they
//! stand, the rest of the block's reference taken as zero, with no
//! adaptation and no observation, and written at their own indices. The
//! reference history is cleared, the weights, `Q` and `Psi` are kept, and the
//! next span consumed anchors a new block grid at whatever index it starts,
//! earlier ones included. The echo of what was played before and during the
//! loss is not cancelled after it, for as long as the path.
//!
//! **A filter as a prior.** [`KalmanCanceller::set_filter`] starts the
//! canceller from a filter given as `partitions * BLOCK` taps per
//! microphone, the path's impulse response, with a `variance`: the variance
//! of each bin's weight error, `1e-2` being what a filter of zeros gets. A
//! small variance trusts the filter, and a right filter cancels from the
//! first blocks; a wrong one set with a small variance stays wrong for a
//! long time. A variance of `1e-2` re-adapts from it as from zero.
//! [`KalmanCanceller::read_filter`] reads a microphone's filter in the same
//! form: the constrained part of the weights, so that setting what was read
//! is a start from the same filter, not a bit-identical resume.
//!
//! **Saved state.** [`KalmanCanceller::save`] writes the canceller to bytes
//! and [`KalmanCanceller::restore`] reads them into a canceller built from
//! the same configuration: `W`, `Q`, `Psi`, the reference history, the
//! rotation and the block being filled, so that the restored canceller
//! writes and says what the saved one would have, to the bit. That is the
//! bit-identical resume a filter read and set is not. A filter set from what
//! was read keeps only the constrained part of `W` and none of `Q`, `Psi` or
//! the history. About 95 KiB at four microphones and eight partitions,
//! almost all of it `W`. The saved cursor is of the microphones' clock in
//! the epoch they were counting in; whoever restores hands both inputs on
//! from there.
//!
//! **Delay.** The filter covers echoes delayed 0 to `partitions * BLOCK`
//! frames behind the reference. An echo that lags further is brought in by
//! delaying the reference by what [`crate::delay::reference_delay`]
//! measures; an echo that leads its reference by delaying the microphones.
//!
//! **Composition.** One [`crate::filter::HighPass`] per channel ahead of the
//! canceller; the reference delayed only when the echo lags by more than the
//! filter covers. The output keeps the microphones' frame indices, so it
//! lies over its microphone as written.
//!
//! **Scale.** The canceller is meant for samples of full scale about 1. A
//! sample near `f32::MAX`, or taps or a variance of that order, can overflow
//! inside it, and the output is then not finite.
//!
//! **Memory.** With `C` microphones and `P` partitions, in bytes: weights
//! `8 * 257 * C * P`, reference spectra `8 * 257 * P`, `Q` and the gain
//! `4 * 257 * P` each, the sample lines `1024 * (C + 2)`, and about 10 kB
//! besides. Everything is allocated at construction: no call allocates.
//!
//! # References
//!
//! - G. Enzner and P. Vary, "Frequency-domain adaptive Kalman filter for
//!   acoustic echo control in hands-free telephones", Signal Processing 86
//!   (2006).
//! - F. Kuech, E. Mabande and G. Enzner, "State-space architecture of the
//!   partitioned-block-based acoustic echo controller", ICASSP 2014.
//! - J.-S. Soo and K. K. Pang, "Multidelay block frequency domain adaptive
//!   filter", IEEE Trans. ASSP 38 (1990).

use crate::fft::{Complex, Fft};
use crate::stage_io::{all_finite, copy_from};
use brenn_stage::saved::{F32s, Put, Refused, Take};
use brenn_stage::{
    Cursor, FrameSink, FrameSource, Message, MessageSink, Span, SpanError, Timing, check_held,
    check_room, write,
};
use std::fmt;

/// [`KalmanCanceller`]'s mark in saved bytes.
const MARK: u32 = u32::from_le_bytes(*b"kal1");

/// The block the filter works on, in frames of the clock the reference and
/// the microphones share.
pub const BLOCK: usize = 256;

/// The transform's length.
const M: usize = 2 * BLOCK;
/// The bins kept of a transform of real samples.
const BINS: usize = BLOCK + 1;
/// The smoothing of the error's power, `Psi`, while it falls.
const BETA: f32 = 0.9;
/// `Q` at construction: the variance of a filter of zeros.
const Q0: f32 = 1e-2;
/// Added to `D`, keeping it above zero.
const DELTA: f32 = 1e-12;
/// A block whose reference's mean square is under this adapts nothing.
const HOLD: f32 = 1e-10;
/// The most microphones, and the most partitions.
const MAX_MICS: usize = 64;
const MAX_PARTITIONS: usize = 64;

/// How a [`KalmanCanceller`] is built. There is no default; the setting the
/// crate's tests hold it at, for a nominal 16 kHz and samples of full scale
/// 1, is `partitions` 16 and `drift` 0.99999.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KalmanConfig {
    /// Microphones cancelled against the one reference, 1..=64.
    pub mics: usize,
    /// Partitions of BLOCK taps each, 1..=64: the filter covers path delays
    /// of 0 to partitions * BLOCK frames of the shared clock.
    pub partitions: usize,
    /// A, the per-block factor of the path's random walk, within (0, 1): per
    /// block of [`BLOCK`] frames.
    pub drift: f32,
}

/// Why a [`KalmanCanceller`] refused its configuration or a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KalmanError {
    /// `mics` is not within `1..=64`.
    MicsOutOfRange { mics: usize },
    /// `partitions` is not within `1..=64`.
    PartitionsOutOfRange { partitions: usize },
    /// `drift` is not finite or not within `(0, 1)`.
    DriftOutOfRange,
    /// The microphones' channels, or the count of filters (one per
    /// microphone), are not `mics`.
    MicCount { expected: usize, got: usize },
    /// The output's channels are not `mics`.
    OutputCount { expected: usize, got: usize },
    /// The reference has other than one channel.
    ReferenceChannels { got: usize },
    /// A span does not continue, a source does not hold it, or the output has
    /// no room for the frames to be written: indices of the shared clock.
    Span(SpanError),
    /// A sample or a tap is NaN or infinite.
    NonFinite,
    /// A microphone index is not below `mics`.
    MicOutOfRange { mic: usize, mics: usize },
    /// A filter's length is not `partitions * BLOCK`, a count of taps of one
    /// frame each.
    FilterLength { expected: usize, got: usize },
    /// A variance is not above zero, finite and normal.
    VarianceOutOfRange,
}

impl fmt::Display for KalmanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KalmanError::MicsOutOfRange { mics } => {
                write!(f, "{mics} microphones is not within 1 to {MAX_MICS}")
            }
            KalmanError::PartitionsOutOfRange { partitions } => write!(
                f,
                "{partitions} partitions is not within 1 to {MAX_PARTITIONS}"
            ),
            KalmanError::DriftOutOfRange => {
                write!(f, "the drift is not finite and strictly between 0 and 1")
            }
            KalmanError::MicCount { expected, got } => {
                write!(f, "{got} channels given where there are {expected}")
            }
            KalmanError::OutputCount { expected, got } => {
                write!(f, "{got} outputs given where there are {expected}")
            }
            KalmanError::ReferenceChannels { got } => {
                write!(f, "a reference of {got} channels where there is one")
            }
            KalmanError::Span(error) => error.fmt(f),
            KalmanError::NonFinite => write!(f, "a sample or a tap is not finite"),
            KalmanError::MicOutOfRange { mic, mics } => {
                write!(f, "microphone {mic} is not below {mics}")
            }
            KalmanError::FilterLength { expected, got } => {
                write!(f, "a filter of {got} taps where there are {expected}")
            }
            KalmanError::VarianceOutOfRange => {
                write!(f, "the variance is not above zero, finite and normal")
            }
        }
    }
}

impl std::error::Error for KalmanError {}

impl From<SpanError> for KalmanError {
    fn from(error: SpanError) -> KalmanError {
        KalmanError::Span(error)
    }
}

/// What one block did on one microphone, the body of a [`Message`] stamped
/// with the microphones' stream and the block's span: frames of the
/// microphones' clock in one epoch, naming no epoch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observation {
    /// The microphone, below `mics`.
    pub mic: usize,
    /// The block's reference was under the hold threshold: nothing adapted.
    pub held: bool,
    /// The mean square of the microphone's block as consumed.
    pub mic_power: f32,
    /// The mean square of the microphone's block as written.
    pub output_power: f32,
}

/// A streaming echo canceller for several microphones against one
/// reference. The [module documentation](self) gives the recurrences and
/// the behaviour, and its **Clocks** section what it assumes of the clock
/// the reference and the microphones share.
#[derive(Clone, Debug)]
pub struct KalmanCanceller {
    config: KalmanConfig,
    /// `A^2` and `1 - A^2`, rounded from `f64`.
    drift_squared: f32,
    drift_complement: f32,
    fft: Fft,
    /// The transform's working space, `M` values.
    scratch: Vec<Complex>,
    /// The block being filled: the reference's frames.
    reference_line: Vec<f32>,
    /// The previous block's reference frames.
    previous_reference: Vec<f32>,
    /// Per microphone, `BLOCK` slots: slots below `fill` hold the frames
    /// consumed into the current block.
    mic_lines: Vec<f32>,
    /// Frames in the current block.
    fill: usize,
    /// Where the last span consumed ended, and whether one has been since
    /// construction or the last `lost`: if not, the next span anchors the
    /// block grid.
    cursor: Cursor,
    /// Blocks completed, held ones included: the constraint's rotation.
    block: u64,
    /// The last `P` reference spectra, a ring of `BINS` each.
    spectra: Vec<Complex>,
    /// The ring slot of the newest spectrum, `R(k)`.
    newest: usize,
    /// `W`, microphone by microphone, partition by partition, `BINS` each.
    weights: Vec<Complex>,
    /// `Q`, partition by partition, `BINS` each.
    variance: Vec<f32>,
    /// `Psi`.
    error_power: Vec<f32>,
    /// `D`.
    denominator: Vec<f32>,
    /// `Q_p / D`, partition by partition, `BINS` each: the block's gain.
    gain: Vec<f32>,
    /// The current microphone's `E`.
    error: Vec<Complex>,
    mic_power: Vec<f32>,
    output_power: Vec<f32>,
}

impl KalmanCanceller {
    /// A canceller with every weight zero and `Q` at `1e-2`. Refuses `mics`
    /// or `partitions` outside `1..=64` and a `drift` that is not finite or
    /// not within `(0, 1)`.
    pub fn new(config: KalmanConfig) -> Result<KalmanCanceller, KalmanError> {
        if !(1..=MAX_MICS).contains(&config.mics) {
            return Err(KalmanError::MicsOutOfRange { mics: config.mics });
        }
        if !(1..=MAX_PARTITIONS).contains(&config.partitions) {
            return Err(KalmanError::PartitionsOutOfRange {
                partitions: config.partitions,
            });
        }
        if !(config.drift > 0.0 && config.drift < 1.0) {
            return Err(KalmanError::DriftOutOfRange);
        }
        let drift = f64::from(config.drift);
        let (mics, partitions) = (config.mics, config.partitions);
        Ok(KalmanCanceller {
            config,
            drift_squared: (drift * drift) as f32,
            drift_complement: (1.0 - drift * drift) as f32,
            fft: Fft::new(M),
            scratch: vec![Complex::ZERO; M],
            reference_line: vec![0.0; BLOCK],
            previous_reference: vec![0.0; BLOCK],
            mic_lines: vec![0.0; mics * BLOCK],
            fill: 0,
            cursor: Cursor::new(),
            block: 0,
            spectra: vec![Complex::ZERO; partitions * BINS],
            newest: 0,
            weights: vec![Complex::ZERO; mics * partitions * BINS],
            variance: vec![Q0; partitions * BINS],
            error_power: vec![0.0; BINS],
            denominator: vec![0.0; BINS],
            gain: vec![0.0; partitions * BINS],
            error: vec![Complex::ZERO; BINS],
            mic_power: vec![0.0; mics],
            output_power: vec![0.0; mics],
        })
    }

    /// The stage's lag, `BLOCK - 1`, and its context, `partitions * BLOCK`,
    /// as the [module documentation](self) states them: frames of the
    /// microphones' clock.
    pub fn timing(&self) -> Timing {
        Timing {
            lag: BLOCK as u64 - 1,
            context: (self.config.partitions * BLOCK) as u64,
        }
    }

    /// Consumes `span` of `reference`, one channel, and of `mics`, one
    /// channel per microphone, continuing from the last span consumed, and
    /// writes to `out`, one channel per microphone, every block the call
    /// completes, at the microphones' own frame indices. For each block
    /// completed it emits one message per microphone, in microphone order,
    /// stamped with `mics.stream()` and the block's span; a call over `n`
    /// frames emits at most `mics * (n / BLOCK + 1)`.
    ///
    /// `reference` and `mics` are on one clock, in one epoch: reference frame
    /// `n` is read against microphone frame `n`. `reference.stream()` is not
    /// read, and nothing checks that the two share a clock. The output is on
    /// the microphones' clock and epoch. `span` holds no break and no lost
    /// frame of either input; frames missing from either are stated with
    /// [`KalmanCanceller::lost`].
    ///
    /// Returns the span written: from the start of the first block the call
    /// completes to the end of the last, empty when none completes. A span of
    /// no frames returns at once, having checked and changed nothing.
    ///
    /// Refuses, in this order and before anything changes (the canceller,
    /// `out` and `messages` are untouched): microphones of other than `mics`
    /// channels, an output of other than `mics` channels, a reference of
    /// other than one channel, a span that does not start where the last one
    /// ended (unless it is the first since construction or `lost`), a source
    /// that does not hold the span, an output without room for the frames
    /// to be written, and a sample in the span that is not finite.
    pub fn process(
        &mut self,
        reference: &(impl FrameSource<f32> + ?Sized),
        mics: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        out: &mut (impl FrameSink<f32> + ?Sized),
        messages: &mut impl MessageSink<Message<Observation>>,
    ) -> Result<Span, KalmanError> {
        if span.is_empty() {
            return Ok(span);
        }
        let count = self.config.mics;
        if mics.channels() != count {
            return Err(KalmanError::MicCount {
                expected: count,
                got: mics.channels(),
            });
        }
        if out.channels() != count {
            return Err(KalmanError::OutputCount {
                expected: count,
                got: out.channels(),
            });
        }
        if reference.channels() != 1 {
            return Err(KalmanError::ReferenceChannels {
                got: reference.channels(),
            });
        }
        self.cursor.check(span)?;
        check_held(reference, span)?;
        check_held(mics, span)?;
        // Unanchored, `fill` is zero and the grid starts at the span.
        let block_start = span.start() - self.fill as u64;
        let completed = (self.fill as u64 + span.len()) / BLOCK as u64;
        let written = Span::from_len(block_start, completed * BLOCK as u64)
            .expect("the blocks completed end within the span");
        check_room(out, written)?;
        if !all_finite(reference, 1, span) || !all_finite(mics, count, span) {
            return Err(KalmanError::NonFinite);
        }

        let stream = mics.stream();
        let mut at = span.start();
        while at < span.end() {
            let fill = self.fill;
            let take = ((BLOCK - fill) as u64).min(span.end() - at);
            let piece = Span::from_len(at, take).expect("a piece within the span");
            let range = fill..fill + take as usize;
            copy_from(reference, 0, piece, &mut self.reference_line[range.clone()]);
            for c in 0..count {
                let line = &mut self.mic_lines[c * BLOCK..(c + 1) * BLOCK];
                copy_from(mics, c, piece, &mut line[range.clone()]);
            }
            self.fill += take as usize;
            at += take;
            if self.fill == BLOCK {
                self.fill = 0;
                let held = self.complete_block();
                let block =
                    Span::new(at - BLOCK as u64, at).expect("a block ends where it completes");
                for c in 0..count {
                    write(
                        out,
                        c,
                        block.start(),
                        &self.mic_lines[c * BLOCK..(c + 1) * BLOCK],
                    );
                    messages.emit(Message {
                        stream,
                        span: block,
                        body: Observation {
                            mic: c,
                            held,
                            mic_power: self.mic_power[c],
                            output_power: self.output_power[c],
                        },
                    });
                }
            }
        }
        self.cursor.advance(span);
        Ok(written)
    }

    /// States a discontinuity: frames after the last frame consumed that the
    /// canceller will not be given, a loss of known length or a break alike,
    /// of either input, since one span serves both; so there is one
    /// operation. It takes no index. Frames waiting in a partial block are
    /// cancelled at once with the weights as they stand and written to `out`
    /// at their own indices: they belong to the side before the
    /// discontinuity. The returned span is theirs, empty when none waited.
    /// The reference history is cleared, because the frames between are
    /// missing; the weights, `Q` and `Psi` are kept, since an offset between
    /// the reference and the echo is as before on their shared clock; the
    /// next span consumed anchors a new block grid at whatever index it
    /// starts. Emits no message. Called twice, or before anything is
    /// consumed, it writes nothing and changes nothing further.
    ///
    /// Refuses an output of other than `mics` channels, and an output
    /// without room for the waiting frames, before anything changes.
    pub fn lost(&mut self, out: &mut (impl FrameSink<f32> + ?Sized)) -> Result<Span, KalmanError> {
        let count = self.config.mics;
        if out.channels() != count {
            return Err(KalmanError::OutputCount {
                expected: count,
                got: out.channels(),
            });
        }
        let fill = self.fill;
        let end = self.cursor.end();
        let written = Span::new(end - fill as u64, end).expect("the waiting frames end the input");
        check_room(out, written)?;
        if fill > 0 {
            self.reference_line[fill..].fill(0.0);
            self.push_reference_spectrum();
            for c in 0..count {
                self.estimate(c);
                let line = &mut self.mic_lines[c * BLOCK..c * BLOCK + fill];
                for (x, y) in line.iter_mut().zip(&self.scratch[BLOCK..]) {
                    *x -= y.re;
                }
                write(out, c, written.start(), line);
            }
        }
        self.fill = 0;
        self.cursor.lost();
        self.reference_line.fill(0.0);
        self.previous_reference.fill(0.0);
        self.spectra.fill(Complex::ZERO);
        Ok(written)
    }

    /// Writes microphone `mic`'s filter to `taps`, `partitions * BLOCK` of
    /// them, tap `t` standing for a delay of `t` frames of the clock the
    /// reference and the microphones share: per partition, the
    /// first `BLOCK` frames of the inverse transform of its weights. Refuses
    /// a `mic` not below `mics` and `taps` of another length. Changes nothing
    /// a later block reads.
    pub fn read_filter(&mut self, mic: usize, taps: &mut [f32]) -> Result<(), KalmanError> {
        let (mics, partitions) = (self.config.mics, self.config.partitions);
        if mic >= mics {
            return Err(KalmanError::MicOutOfRange { mic, mics });
        }
        let expected = partitions * BLOCK;
        if taps.len() != expected {
            return Err(KalmanError::FilterLength {
                expected,
                got: taps.len(),
            });
        }
        for (p, chunk) in taps.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
            let at = (mic * partitions + p) * BINS;
            hermitian(&mut self.scratch, &self.weights[at..at + BINS]);
            self.fft.inverse(&mut self.scratch);
            for (tap, value) in chunk.iter_mut().zip(&self.scratch) {
                *tap = value.re;
            }
        }
        Ok(())
    }

    /// Sets every microphone's filter from `taps`, one slice of
    /// `partitions * BLOCK` taps per microphone, and every bin of `Q` to
    /// `variance`. The reference history, `Psi`, the rotation and the block
    /// grid are kept; the filter takes effect from the next block that
    /// completes. Refuses a count of slices that is not `mics`, a slice of
    /// another length, a tap that is not finite and a `variance` that is
    /// not above zero, finite and normal, before anything changes.
    ///
    /// Tap `t` is a delay of `t` frames of the shared clock. A filter read in
    /// one epoch is a valid prior in another: it depends on the room and on
    /// the two streams being on one clock, not on an index.
    pub fn set_filter(&mut self, taps: &[&[f32]], variance: f32) -> Result<(), KalmanError> {
        let (mics, partitions) = (self.config.mics, self.config.partitions);
        if taps.len() != mics {
            return Err(KalmanError::MicCount {
                expected: mics,
                got: taps.len(),
            });
        }
        let expected = partitions * BLOCK;
        if let Some(wrong) = taps.iter().find(|t| t.len() != expected) {
            return Err(KalmanError::FilterLength {
                expected,
                got: wrong.len(),
            });
        }
        if !taps.iter().all(|t| t.iter().all(|x| x.is_finite())) {
            return Err(KalmanError::NonFinite);
        }
        if !(variance > 0.0 && variance.is_normal()) {
            return Err(KalmanError::VarianceOutOfRange);
        }
        for (c, filter) in taps.iter().enumerate() {
            for (p, chunk) in filter.as_chunks::<BLOCK>().0.iter().enumerate() {
                for (value, tap) in self.scratch.iter_mut().zip(chunk) {
                    *value = Complex::new(*tap, 0.0);
                }
                self.scratch[BLOCK..].fill(Complex::ZERO);
                self.fft.forward(&mut self.scratch);
                let at = (c * partitions + p) * BINS;
                self.weights[at..at + BINS].copy_from_slice(&self.scratch[..BINS]);
            }
        }
        self.variance.fill(variance);
        Ok(())
    }

    /// Saves the canceller, as `brenn_stage::saved` states: the counts of
    /// microphones and partitions it was built with, the frames of the block
    /// being filled (the reference's and each microphone's, below the fill),
    /// the previous block's reference, the cursor, the rotation, the
    /// reference spectra and the newest's slot, `W`, `Q` and `Psi`. The
    /// configuration's drift and the scratch the block step recomputes are
    /// not saved. Allocates nothing where `put`'s vector has room.
    ///
    /// The cursor's end is an index of the microphones' clock in the epoch
    /// they were counting in; the bytes name no stream and no epoch.
    pub fn save(&self, put: &mut Put<'_>) {
        let (mics, partitions, fill) = (self.config.mics, self.config.partitions, self.fill);
        put.mark(MARK);
        put.usize(mics);
        put.usize(partitions);
        put.usize(fill);
        self.cursor.save(put);
        put.u64(self.block);
        put.usize(self.newest);
        put.f32s(&self.reference_line[..fill]);
        for c in 0..mics {
            put.f32s(&self.mic_lines[c * BLOCK..c * BLOCK + fill]);
        }
        put.f32s(&self.previous_reference);
        put_complex(put, &self.spectra);
        put_complex(put, &self.weights);
        put.f32s(&self.variance);
        put.f32s(&self.error_power);
    }

    /// Restores a canceller [`KalmanCanceller::save`] saved into this one,
    /// built from the same configuration, which then continues exactly as
    /// the saved one would: the same frames written and the same
    /// observations, to the bit. This is the bit-identical resume that
    /// [`KalmanCanceller::read_filter`] and [`KalmanCanceller::set_filter`]
    /// are not. Refuses, changing nothing: another mark, bytes that end
    /// early, another count of microphones or partitions, a fill of a whole
    /// block or more, and a newest slot not below the partitions. Allocates
    /// nothing.
    ///
    /// The reference and the microphones handed next continue the saved
    /// streams on their shared clock in the saved epoch, from where the
    /// saved canceller stood, or [`KalmanCanceller::lost`] is called first.
    pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused> {
        let (mics, partitions) = (self.config.mics, self.config.partitions);
        let mut ahead = take.clone();
        ahead.mark(MARK)?;
        if ahead.usize("count of microphones")? != mics {
            return Err(Refused::Value {
                what: "count of microphones",
            });
        }
        if ahead.usize("count of partitions")? != partitions {
            return Err(Refused::Value {
                what: "count of partitions",
            });
        }
        let fill = ahead.usize("fill")?;
        if fill >= BLOCK {
            return Err(Refused::Value { what: "fill" });
        }
        let mut cursor = Cursor::new();
        cursor.restore(&mut ahead)?;
        let block = ahead.u64()?;
        let newest = ahead.usize("newest spectrum")?;
        if newest >= partitions {
            return Err(Refused::Value {
                what: "newest spectrum",
            });
        }
        let reference_line = ahead.f32s(fill)?;
        let mic_lines = ahead.f32s(mics * fill)?;
        let previous_reference = ahead.f32s(BLOCK)?;
        let spectra = ahead.f32s(2 * self.spectra.len())?;
        let weights = ahead.f32s(2 * self.weights.len())?;
        let variance = ahead.f32s(self.variance.len())?;
        let error_power = ahead.f32s(BINS)?;
        *take = ahead;

        self.fill = fill;
        self.cursor = cursor;
        self.block = block;
        self.newest = newest;
        reference_line.copy_to(&mut self.reference_line[..fill]);
        for (c, value) in mic_lines.iter().enumerate() {
            self.mic_lines[(c / fill) * BLOCK + c % fill] = value;
        }
        previous_reference.copy_to(&mut self.previous_reference);
        copy_complex(&spectra, &mut self.spectra);
        copy_complex(&weights, &mut self.weights);
        variance.copy_to(&mut self.variance);
        error_power.copy_to(&mut self.error_power);
        Ok(())
    }

    /// The block step, on full lines: leaves each microphone's output in its
    /// line and returns whether the block was held.
    fn complete_block(&mut self) -> bool {
        let (mics, partitions) = (self.config.mics, self.config.partitions);
        let energy: f32 = self.reference_line.iter().map(|r| r * r).sum();
        let held = energy < BLOCK as f32 * HOLD;
        self.push_reference_spectrum();
        let rotation = (self.block % partitions as u64) as usize;
        for c in 0..mics {
            self.estimate(c);
            let line = &mut self.mic_lines[c * BLOCK..(c + 1) * BLOCK];
            let (mut mic_sum, mut out_sum) = (0.0f64, 0.0f64);
            for (x, y) in line.iter_mut().zip(&self.scratch[BLOCK..]) {
                let e = *x - y.re;
                mic_sum += f64::from(*x).powi(2);
                out_sum += f64::from(e).powi(2);
                *x = e;
            }
            self.mic_power[c] = (mic_sum / BLOCK as f64) as f32;
            self.output_power[c] = (out_sum / BLOCK as f64) as f32;
            if c == 0 || !held {
                self.error_spectrum(c);
            }
            if c == 0 {
                self.update_error_power();
                if !held {
                    self.update_gain();
                }
            }
            if !held {
                self.update_weights(c);
                self.constrain(c, rotation);
            }
        }
        if !held {
            self.update_variance();
        }
        self.block += 1;
        held
    }

    /// The ring slot of `R(k - p)`.
    fn slot(&self, p: usize) -> usize {
        let partitions = self.config.partitions;
        (self.newest + partitions - p) % partitions
    }

    /// Transforms `[previous block ; reference line]` into the ring as the
    /// newest spectrum, over the oldest, and makes the line the previous
    /// block.
    fn push_reference_spectrum(&mut self) {
        let (previous, current) = self.scratch.split_at_mut(BLOCK);
        for (value, r) in previous.iter_mut().zip(&self.previous_reference) {
            *value = Complex::new(*r, 0.0);
        }
        for (value, r) in current.iter_mut().zip(&self.reference_line) {
            *value = Complex::new(*r, 0.0);
        }
        self.fft.forward(&mut self.scratch);
        self.newest = (self.newest + 1) % self.config.partitions;
        let at = self.newest * BINS;
        self.spectra[at..at + BINS].copy_from_slice(&self.scratch[..BINS]);
        self.previous_reference
            .copy_from_slice(&self.reference_line);
    }

    /// Leaves microphone `c`'s echo estimate for the newest block in
    /// `scratch[BLOCK..]`, as the real parts.
    fn estimate(&mut self, c: usize) {
        let partitions = self.config.partitions;
        self.scratch[..BINS].fill(Complex::ZERO);
        for p in 0..partitions {
            let at = (c * partitions + p) * BINS;
            let weights = &self.weights[at..at + BINS];
            let from = self.slot(p) * BINS;
            let spectrum = &self.spectra[from..from + BINS];
            for ((sum, w), r) in self.scratch.iter_mut().zip(weights).zip(spectrum) {
                *sum = sum.add(w.mul(*r));
            }
        }
        mirror(&mut self.scratch);
        self.fft.inverse(&mut self.scratch);
    }

    /// `E_c`: the transform of `[0 ; e_c]`, from microphone `c`'s line.
    fn error_spectrum(&mut self, c: usize) {
        let line = &self.mic_lines[c * BLOCK..(c + 1) * BLOCK];
        self.scratch[..BLOCK].fill(Complex::ZERO);
        for (value, e) in self.scratch[BLOCK..].iter_mut().zip(line) {
            *value = Complex::new(*e, 0.0);
        }
        self.fft.forward(&mut self.scratch);
        self.error.copy_from_slice(&self.scratch[..BINS]);
    }

    /// `Psi` from microphone 0's `E`, then `D`.
    // TODO(correctness-silent-mic0-diverges-other-mics): only microphone 0's
    // error enters `Psi`, so nothing bounds another microphone's step when
    // microphone 0 is quieter than it.
    fn update_error_power(&mut self) {
        for (psi, e) in self.error_power.iter_mut().zip(&self.error) {
            let power = e.norm_sqr();
            *psi = if power > *psi {
                power
            } else {
                BETA * *psi + (1.0 - BETA) * power
            };
        }
        self.denominator.fill(0.0);
        for q in 0..self.config.partitions {
            let from = self.slot(q) * BINS;
            let spectrum = &self.spectra[from..from + BINS];
            let variance = &self.variance[q * BINS..(q + 1) * BINS];
            for ((d, v), r) in self.denominator.iter_mut().zip(variance).zip(spectrum) {
                *d += v * r.norm_sqr();
            }
        }
        for (d, psi) in self.denominator.iter_mut().zip(&self.error_power) {
            *d = 0.5 * *d + psi + DELTA;
        }
    }

    /// The gain `Q_p / D` for every partition, from `Q` as it stands before
    /// the block's update.
    fn update_gain(&mut self) {
        let gains = self.gain.as_chunks_mut::<BINS>().0;
        for (gain, variance) in gains.iter_mut().zip(self.variance.as_chunks::<BINS>().0) {
            for ((k, q), d) in gain.iter_mut().zip(variance).zip(&self.denominator) {
                *k = q / d;
            }
        }
    }

    /// `W_{c,p} += (Q_p / D) conj(R(k - p)) E_c` for every partition.
    fn update_weights(&mut self, c: usize) {
        let partitions = self.config.partitions;
        for p in 0..partitions {
            let from = self.slot(p) * BINS;
            let at = (c * partitions + p) * BINS;
            let spectrum = &self.spectra[from..from + BINS];
            let gain = &self.gain[p * BINS..(p + 1) * BINS];
            let weights = &mut self.weights[at..at + BINS];
            for b in 0..BINS {
                let step = spectrum[b].conj().mul(self.error[b]).scale(gain[b]);
                weights[b] = weights[b].add(step);
            }
        }
    }

    /// Constrains partition `p` of microphone `c` to `BLOCK` taps.
    fn constrain(&mut self, c: usize, p: usize) {
        let at = (c * self.config.partitions + p) * BINS;
        hermitian(&mut self.scratch, &self.weights[at..at + BINS]);
        self.fft.inverse(&mut self.scratch);
        for value in &mut self.scratch[..BLOCK] {
            *value = Complex::new(value.re, 0.0);
        }
        self.scratch[BLOCK..].fill(Complex::ZERO);
        self.fft.forward(&mut self.scratch);
        self.weights[at..at + BINS].copy_from_slice(&self.scratch[..BINS]);
    }

    /// `Q`'s update from the block, then its drift towards microphone 0's
    /// weights.
    fn update_variance(&mut self) {
        let (a2, complement) = (self.drift_squared, self.drift_complement);
        for p in 0..self.config.partitions {
            let from = self.slot(p) * BINS;
            let spectrum = &self.spectra[from..from + BINS];
            let weights = &self.weights[p * BINS..(p + 1) * BINS];
            let gain = &self.gain[p * BINS..(p + 1) * BINS];
            let variance = &mut self.variance[p * BINS..(p + 1) * BINS];
            for b in 0..BINS {
                let q = variance[b];
                // At most 1 in exact arithmetic; rounding can carry it a few
                // units above.
                let factor = (1.0 - 0.5 * gain[b] * spectrum[b].norm_sqr()).max(0.0);
                variance[b] = a2 * (factor * q) + complement * weights[b].norm_sqr();
            }
        }
    }
}

/// Writes `values` as their real and imaginary parts in turn.
fn put_complex(put: &mut Put<'_>, values: &[Complex]) {
    for value in values {
        put.f32(value.re);
        put.f32(value.im);
    }
}

/// Copies values [`put_complex`] wrote into `to`, as long as they are.
fn copy_complex(from: &F32s<'_>, to: &mut [Complex]) {
    let mut parts = from.iter();
    for value in to {
        let re = parts.next().expect("a real part for each value");
        let im = parts.next().expect("an imaginary part for each value");
        *value = Complex::new(re, im);
    }
}

/// Fills `scratch`, `M` values, with the full spectrum whose bins
/// `0..=BLOCK` are `bins`, the rest their conjugates.
fn hermitian(scratch: &mut [Complex], bins: &[Complex]) {
    scratch[..BINS].copy_from_slice(bins);
    mirror(scratch);
}

/// Fills `scratch[BINS..]` with the conjugates of `scratch[1..BLOCK]`, in
/// reverse, completing the spectrum of a real signal from its bins
/// `0..=BLOCK`.
fn mirror(scratch: &mut [Complex]) {
    let (bins, high) = scratch.split_at_mut(BINS);
    for (b, value) in high.iter_mut().rev().enumerate() {
        *value = bins[b + 1].conj();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::{
        FS, REFERENCE_POWER, amplified, bits, convolve, frames, gain_db, low_passed, mean_square,
        noise_below, out_span, over_noise, power_db, room, sum, test_path, white,
    };
    use brenn_stage::{Pieces, Planar, PlanarMut, StreamKey};

    const PARTITIONS: usize = 16;
    const TAPS: usize = PARTITIONS * BLOCK;

    fn config(mics: usize) -> KalmanConfig {
        KalmanConfig {
            mics,
            partitions: PARTITIONS,
            drift: 0.99999,
        }
    }

    fn canceller(mics: usize) -> KalmanCanceller {
        KalmanCanceller::new(config(mics)).unwrap()
    }

    /// A scene of `seconds`, with `BLOCK` frames more so that the block
    /// holding the last frame of `seconds` completes.
    fn scene_len(seconds: f64) -> usize {
        frames(seconds) + BLOCK
    }

    /// `path` padded with zeros to the canceller's length.
    fn as_filter(path: &[f32]) -> Vec<f32> {
        let mut taps = path.to_vec();
        taps.resize(TAPS, 0.0);
        taps
    }

    /// The stream the tests' microphones are of.
    const MICS: StreamKey = StreamKey(7);

    /// A block's observations, folded from its per-microphone messages,
    /// owned, with the powers' bits.
    #[derive(Debug, PartialEq)]
    struct Seen {
        frame: u64,
        held: bool,
        mic_power: Vec<u32>,
        output_power: Vec<u32>,
    }

    /// Folds `message` into `seen`: microphone 0 opens a block, the others
    /// join the last, and every message of a block carries its span and
    /// hold.
    fn fold(seen: &mut Vec<Seen>, message: Message<Observation>) {
        let Message { stream, span, body } = message;
        assert_eq!(stream, MICS);
        assert_eq!(span.len(), BLOCK as u64);
        if body.mic == 0 {
            seen.push(Seen {
                frame: span.end(),
                held: body.held,
                mic_power: Vec::new(),
                output_power: Vec::new(),
            });
        }
        let last = seen.last_mut().expect("microphone 0 comes first");
        assert_eq!((last.frame, last.held), (span.end(), body.held));
        assert_eq!(last.mic_power.len(), body.mic);
        last.mic_power.push(body.mic_power.to_bits());
        last.output_power.push(body.output_power.to_bits());
    }

    /// Slices of `vectors`.
    fn views(vectors: &[Vec<f32>]) -> Vec<&[f32]> {
        vectors.iter().map(|v| v.as_slice()).collect()
    }

    /// Slices of `vectors`, to write.
    fn views_mut(vectors: &mut [Vec<f32>]) -> Vec<&mut [f32]> {
        vectors.iter_mut().map(|v| v.as_mut_slice()).collect()
    }

    /// Consumes frames `range` of `reference` and `mics`, each holding the
    /// frames from 0 on, writing the outputs at the same indices into
    /// `outs` and folding the messages into `seen`; through sources and a
    /// sink handing out pieces of at most `most` frames. Returns the span
    /// written.
    #[allow(clippy::too_many_arguments)]
    fn feed_in_pieces(
        canceller: &mut KalmanCanceller,
        reference: &[f32],
        mics: &[Vec<f32>],
        outs: &mut [Vec<f32>],
        range: std::ops::Range<usize>,
        seen: &mut Vec<Seen>,
        most: u64,
    ) -> Span {
        let reference = [reference];
        let mics = views(mics);
        let mut out_views = views_mut(outs);
        let reference = Pieces::new(Planar::new(StreamKey(1), 0, &reference).unwrap(), most);
        let mics = Pieces::new(Planar::new(MICS, 0, &mics).unwrap(), most);
        let mut out = Pieces::new(PlanarMut::new(0, &mut out_views).unwrap(), most);
        let span = Span::new(range.start as u64, range.end as u64).unwrap();
        canceller
            .process(&reference, &mics, span, &mut out, &mut |m| fold(seen, m))
            .unwrap()
    }

    /// As [`feed_in_pieces`], every span read and written in one piece.
    fn feed_range(
        canceller: &mut KalmanCanceller,
        reference: &[f32],
        mics: &[Vec<f32>],
        outs: &mut [Vec<f32>],
        range: std::ops::Range<usize>,
        seen: &mut Vec<Seen>,
    ) -> Span {
        feed_in_pieces(canceller, reference, mics, outs, range, seen, u64::MAX)
    }

    /// Calls `lost` with the output vectors `outs`, frames from 0 on, as the
    /// sink, in pieces of at most `most` frames. Returns the span written.
    fn lost_in_pieces(canceller: &mut KalmanCanceller, outs: &mut [Vec<f32>], most: u64) -> Span {
        let mut out_views = views_mut(outs);
        let mut out = Pieces::new(PlanarMut::new(0, &mut out_views).unwrap(), most);
        canceller.lost(&mut out).unwrap()
    }

    /// As [`lost_in_pieces`], in one piece.
    fn lost_into(canceller: &mut KalmanCanceller, outs: &mut [Vec<f32>]) -> Span {
        lost_in_pieces(canceller, outs, u64::MAX)
    }

    /// The outputs of `canceller` over the whole of `mics`, frames from
    /// `first` on, consumed in one call, and the observations. The outputs
    /// hold frames from the start of the partial block `first` falls in, if
    /// any, else from `first`, to the end of the input.
    fn feed_at(
        canceller: &mut KalmanCanceller,
        first: usize,
        reference: &[f32],
        mics: &[Vec<f32>],
    ) -> (Vec<Vec<f32>>, Vec<Seen>) {
        let len = reference.len();
        let reference = [reference];
        let mics = views(mics);
        let fill = canceller.fill;
        let mut outs = vec![vec![0.0; fill + len]; mics.len()];
        let mut out_views = views_mut(&mut outs);
        let mut seen = Vec::new();
        let first = first as u64;
        canceller
            .process(
                &Planar::new(StreamKey(1), first, &reference).unwrap(),
                &Planar::new(MICS, first, &mics).unwrap(),
                Span::new(first, first + len as u64).unwrap(),
                &mut PlanarMut::new(first - fill as u64, &mut out_views).unwrap(),
                &mut |m| fold(&mut seen, m),
            )
            .unwrap();
        (outs, seen)
    }

    /// [`feed_at`] from frame 0.
    fn feed(
        canceller: &mut KalmanCanceller,
        reference: &[f32],
        mics: &[Vec<f32>],
    ) -> (Vec<Vec<f32>>, Vec<Seen>) {
        feed_at(canceller, 0, reference, mics)
    }

    /// A white reference through `room(200, 2)`, noise 20 dB below the echo,
    /// from seeds `seed` and `seed + 1`. Returns the reference, the
    /// microphone and the noise.
    fn white_scene(seconds: f64, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let reference = white(scene_len(seconds), REFERENCE_POWER, seed);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 20.0, seed + 1);
        let mic = sum(&echo, &noise);
        (reference, mic, noise)
    }

    /// A canceller fed the white scene's 12 s, its output and the noise.
    fn converged() -> (KalmanCanceller, Vec<f32>, Vec<f32>) {
        let (reference, mic, noise) = white_scene(12.0, 1);
        let mut canceller = canceller(1);
        let (mut outs, _) = feed(&mut canceller, &reference, &[mic]);
        (canceller, outs.remove(0), noise)
    }

    #[test]
    fn white_reference_converges() {
        let (_, out, noise) = converged();
        let early = over_noise(&out, &noise, 0.0, 1.0, 0);
        assert!(early >= 15.0, "over [0, 1] {early} dB over the noise");
        let late = over_noise(&out, &noise, 10.0, 12.0, 0);
        assert!(late <= 1.5, "over [10, 12] {late} dB over the noise");
    }

    #[test]
    fn speech_like_reference_converges() {
        let reference = low_passed(scene_len(16.0), REFERENCE_POWER, 3);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 15.0, 4);
        let (outs, _) = feed(&mut canceller(1), &reference, &[sum(&echo, &noise)]);
        let early = over_noise(&outs[0], &noise, 0.0, 1.0, 0);
        assert!(early >= 10.0, "over [0, 1] {early} dB over the noise");
        let late = over_noise(&outs[0], &noise, 13.0, 16.0, 0);
        assert!(late <= 1.5, "over [13, 16] {late} dB over the noise");
    }

    /// The near-end tests' scene: a reference made by `signal` through
    /// `room(200, 2)`, noise 20 dB under the echo, and a near end made by
    /// `signal` at the echo's power over [14, 18] s; 22 s. Asserts the near
    /// end passes and the echo stays cancelled under and after it.
    fn near_end_passes(signal: fn(usize, f64, u64) -> Vec<f32>, seed: u64) {
        let len = scene_len(22.0);
        let reference = signal(len, REFERENCE_POWER, seed);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 20.0, seed + 1);
        let mut near = signal(len, mean_square(&echo), seed + 2);
        near[..frames(14.0)].fill(0.0);
        near[frames(18.0)..].fill(0.0);
        let mic = sum(&sum(&echo, &noise), &near);
        let (outs, _) = feed(&mut canceller(1), &reference, &[mic]);
        let out = &outs[0];

        let span = |s: &[f32], start: f64, end: f64| s[frames(start)..frames(end)].to_vec();
        let gain = gain_db(out_span(out, 14.0, 18.0, 0), &span(&near, 14.0, 18.0));
        assert!(gain.abs() <= 0.1, "near end's gain {gain} dB");
        let level = power_db(out_span(out, 14.0, 18.0, 0))
            - power_db(&sum(&span(&near, 14.0, 18.0), &span(&noise, 14.0, 18.0)));
        assert!(
            level.abs() <= 0.2,
            "output {level} dB over near end and noise"
        );
        for (start, end) in [(17.0, 18.0), (18.0, 19.0)] {
            let left = out_span(out, start, end, 0)
                .iter()
                .zip(&near[frames(start)..frames(end)])
                .map(|(o, n)| o - n)
                .collect::<Vec<f32>>();
            let over = power_db(&left) - power_db(&noise[frames(start)..frames(end)]);
            assert!(
                over <= 1.5,
                "near end taken off, over [{start}, {end}] {over} dB over the noise"
            );
        }
    }

    #[test]
    fn white_near_end_as_loud_as_the_echo_passes() {
        near_end_passes(white, 5);
    }

    #[test]
    fn speech_like_near_end_on_speech_like_reference_passes() {
        near_end_passes(low_passed, 8);
    }

    #[test]
    fn a_replaced_path_is_followed_and_the_variance_stays_sound() {
        let len = scene_len(58.0);
        let reference = white(len, REFERENCE_POWER, 11);
        let switch = frames(12.0);
        let mut echo = convolve(&reference, &room(200.0, 2));
        let after = convolve(&reference, &room(300.0, 5));
        echo[switch..].copy_from_slice(&after[switch..]);
        let noise = noise_below(&echo, 20.0, 12);
        let mut canceller = canceller(1);
        let (outs, _) = feed(&mut canceller, &reference, &[sum(&echo, &noise)]);
        let early = over_noise(&outs[0], &noise, 12.0, 13.0, 0);
        assert!(early >= 10.0, "over [12, 13] {early} dB over the noise");
        let late = over_noise(&outs[0], &noise, 56.0, 58.0, 0);
        assert!(late <= 1.5, "over [56, 58] {late} dB over the noise");
        assert!(
            canceller
                .variance
                .iter()
                .all(|q| q.is_finite() && *q >= 0.0)
        );
    }

    #[test]
    fn a_reference_that_starts_silent() {
        let mut reference = white(scene_len(14.0), REFERENCE_POWER, 13);
        reference[..frames(2.0)].fill(0.0);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 20.0, 14);
        let mic = sum(&echo, &noise);
        let (outs, _) = feed(&mut canceller(1), &reference, std::slice::from_ref(&mic));
        let silent = frames(2.0);
        assert_eq!(bits(&outs[0][..silent]), bits(&mic[..silent]));
        let late = over_noise(&outs[0], &noise, 12.0, 14.0, 0);
        assert!(late <= 1.5, "over [12, 14] {late} dB over the noise");
    }

    #[test]
    fn the_hold_keeps_the_filter() {
        let mut reference = white(scene_len(18.0), REFERENCE_POWER, 15);
        let (silence, resume) = (frames(12.0), frames(14.0));
        reference[silence..resume].fill(0.0);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 20.0, 16);
        let mics = [sum(&echo, &noise)];
        let mut canceller = canceller(1);
        let mut outs = vec![vec![0.0; reference.len()]];
        let mut seen = Vec::new();
        let mut run = |canceller: &mut KalmanCanceller, range| {
            feed_range(canceller, &reference, &mics, &mut outs, range, &mut seen)
        };
        run(&mut canceller, 0..silence + BLOCK);
        let weights = canceller.weights.clone();
        let variance = canceller.variance.clone();
        run(&mut canceller, silence + BLOCK..resume);
        assert!(bits_of(&canceller.weights) == bits_of(&weights));
        assert!(bits(&canceller.variance) == bits(&variance));
        run(&mut canceller, resume..reference.len());
        assert_eq!(seen.len(), reference.len() / BLOCK);
        assert!(seen[silence / BLOCK..resume / BLOCK].iter().all(|s| s.held));
        let level = over_noise(&outs[0], &noise, 14.0, 15.0, 0);
        assert!(level <= 1.5, "over [14, 15] {level} dB over the noise");
    }

    /// The bit patterns of complex weights, real and imaginary parts.
    fn bits_of(values: &[Complex]) -> Vec<(u32, u32)> {
        values
            .iter()
            .map(|v| (v.re.to_bits(), v.im.to_bits()))
            .collect()
    }

    #[test]
    fn several_microphones_on_different_paths() {
        let reference = white(scene_len(14.0), REFERENCE_POWER, 17);
        let behind = |zeros: usize, path: Vec<f32>| {
            let mut delayed = vec![0.0; zeros];
            delayed.extend(path);
            delayed
        };
        let paths = [
            room(200.0, 2),
            behind(10, test_path(300.0, 5)),
            behind(90, amplified(&test_path(120.0, 9), 0.5)),
            amplified(&room(200.0, 11), 2.0),
        ];
        let mut mics = Vec::new();
        let mut noises = Vec::new();
        for (m, path) in paths.iter().enumerate() {
            let echo = convolve(&reference, path);
            let noise = noise_below(&echo, 20.0, 18 + m as u64);
            mics.push(sum(&echo, &noise));
            noises.push(noise);
        }
        let (outs, _) = feed(&mut canceller(4), &reference, &mics);
        for (m, (out, noise)) in outs.iter().zip(&noises).enumerate() {
            let late = over_noise(out, noise, 12.0, 14.0, 0);
            assert!(
                late <= 1.5,
                "microphone {m}: over [12, 14] {late} dB over the noise"
            );
        }
    }

    #[test]
    fn a_silent_microphone_0_diverges_the_others() {
        let (reference, mic, _) = white_scene(4.0, 1);
        let silent = vec![0.0; reference.len()];
        let (outs, seen) = feed(&mut canceller(2), &reference, &[silent, mic]);
        assert!(outs[0].iter().all(|&s| s == 0.0));
        assert!(seen.iter().all(|s| !s.held));
        for (k, s) in seen.iter().enumerate().skip(16) {
            let mic_power = f32::from_bits(s.mic_power[1]);
            let output_power = f32::from_bits(s.output_power[1]);
            assert!(
                output_power >= 1e6 * mic_power,
                "block {k}: microphone 1 in {mic_power}, out {output_power}"
            );
        }
    }

    #[test]
    fn a_filter_read_out_is_the_path() {
        let (mut canceller, _, _) = converged();
        let mut taps = vec![0.0; TAPS];
        canceller.read_filter(0, &mut taps).unwrap();
        let path = as_filter(&room(200.0, 2));
        let error: f64 = taps
            .iter()
            .zip(&path)
            .map(|(t, h)| (f64::from(*t) - f64::from(*h)).powi(2))
            .sum();
        let energy: f64 = path.iter().map(|h| f64::from(*h).powi(2)).sum();
        let db = 10.0 * (error / energy).log10();
        assert!(db <= -25.0, "squared error {db} dB of the path's energy");
    }

    #[test]
    fn a_filter_set_is_a_start() {
        let (mut trained, _, _) = converged();
        let mut taps = vec![0.0; TAPS];
        trained.read_filter(0, &mut taps).unwrap();

        let (reference, mic, noise) = white_scene(2.0, 30);
        let mut started = canceller(1);
        started.set_filter(&[&taps], 1e-4).unwrap();
        assert!(started.variance.iter().all(|q| *q == 1e-4));
        let mut read = vec![0.0; TAPS];
        started.read_filter(0, &mut read).unwrap();
        for (t, (got, want)) in read.iter().zip(&taps).enumerate() {
            assert!((got - want).abs() <= 1e-5, "tap {t}: {got} against {want}");
        }

        let (outs, _) = feed(&mut started, &reference, std::slice::from_ref(&mic));
        let level = over_noise(&outs[0], &noise, 0.0, 0.25, 0);
        assert!(level <= 1.5, "started: {level} dB over the noise");
        let (fresh, _) = feed(&mut canceller(1), &reference, &[mic]);
        let level = over_noise(&fresh[0], &noise, 0.0, 0.25, 0);
        assert!(level >= 15.0, "fresh: {level} dB over the noise");
    }

    #[test]
    fn silent_reference_passes_the_microphones() {
        let len = frames(2.0);
        let mics = vec![white(len, 1e-3, 40), white(len, 1e-2, 41)];
        let mut canceller = canceller(2);
        let (outs, seen) = feed(&mut canceller, &vec![0.0; len], &mics);
        for (out, mic) in outs.iter().zip(&mics) {
            assert_eq!(bits(out), bits(mic));
        }
        assert!(canceller.weights.iter().all(|w| *w == Complex::ZERO));
        assert_eq!(seen.len(), len / BLOCK);
        for s in &seen {
            assert!(s.held, "block ending at {} not held", s.frame);
            assert_eq!(s.output_power, s.mic_power);
        }
    }

    #[test]
    fn near_silent_reference_is_held() {
        let len = frames(2.0);
        let reference = white(len, 1e-12, 42);
        let mic = convolve(&reference, &room(200.0, 2));
        let mut canceller = canceller(1);
        let (outs, seen) = feed(&mut canceller, &reference, std::slice::from_ref(&mic));
        assert!(seen.iter().all(|s| s.held));
        assert!(canceller.weights.iter().all(|w| *w == Complex::ZERO));
        assert_eq!(bits(&outs[0]), bits(&mic));
    }

    #[test]
    fn the_output_lag() {
        let (reference, mic, _) = white_scene(0.1, 43);
        let mics = [mic];
        let mut canceller = canceller(1);
        assert_eq!(
            canceller.timing(),
            Timing {
                lag: BLOCK as u64 - 1,
                context: TAPS as u64
            }
        );
        let mut outs = vec![vec![7.0f32; reference.len()]];
        let mut seen = Vec::new();
        let mut run = |canceller: &mut KalmanCanceller, range| {
            feed_range(canceller, &reference, &mics, &mut outs, range, &mut seen)
        };
        let block = |k: u64| Span::new(k * BLOCK as u64, (k + 1) * BLOCK as u64).unwrap();
        assert_eq!(run(&mut canceller, 0..300), block(0));
        assert_eq!(run(&mut canceller, 300..700), block(1));
        assert_eq!(run(&mut canceller, 700..760), Span::new(512, 512).unwrap());
        assert_eq!(run(&mut canceller, 760..760), Span::new(760, 760).unwrap());
        assert_eq!(seen.iter().map(|s| s.frame).collect::<Vec<_>>(), [256, 512]);
        // The first block, under a filter of zeros, is the microphone
        // unchanged at its own indices.
        assert_eq!(bits(&outs[0][..BLOCK]), bits(&mics[0][..BLOCK]));
        assert!(outs[0][..512].iter().all(|x| *x != 7.0));
        assert!(outs[0][512..].iter().all(|x| *x == 7.0));
    }

    /// Where the cut test calls `lost` and `set_filter`.
    const LOST_AT: usize = 20_000;
    const SET_AT: usize = 30_001;

    /// The two-microphone scene of the cut test: 3 s of white reference,
    /// each microphone its own room plus noise 20 dB under its echo.
    fn cut_scene() -> (Vec<f32>, Vec<Vec<f32>>) {
        let reference = white(frames(3.0), REFERENCE_POWER, 44);
        let mics = [room(200.0, 2), room(300.0, 5)]
            .iter()
            .enumerate()
            .map(|(m, path)| {
                let echo = convolve(&reference, path);
                sum(&echo, &noise_below(&echo, 20.0, 45 + m as u64))
            })
            .collect();
        (reference, mics)
    }

    /// The cut test's run: the scene consumed in calls of `sizes`, cycled,
    /// through sources and a sink handing out pieces of at most `most`
    /// frames, with `lost` before frame `LOST_AT` and `set_filter` before
    /// `SET_AT`. The span after `lost` starts where the loss was stated.
    fn cut_run(
        reference: &[f32],
        mics: &[Vec<f32>],
        sizes: &[usize],
        most: u64,
    ) -> (Vec<Vec<f32>>, Vec<Seen>) {
        let filter = as_filter(&room(250.0, 7));
        let mut canceller = canceller(2);
        let mut outs = vec![vec![0.0; reference.len()]; mics.len()];
        let mut seen = Vec::new();
        let mut start = 0;
        let mut sizes = sizes.iter().cycle();
        while start < reference.len() {
            let mut end = (start + sizes.next().unwrap()).min(reference.len());
            for event in [LOST_AT, SET_AT] {
                if start < event && end > event {
                    end = event;
                }
            }
            feed_in_pieces(
                &mut canceller,
                reference,
                mics,
                &mut outs,
                start..end,
                &mut seen,
                most,
            );
            if start < end && end == LOST_AT {
                lost_in_pieces(&mut canceller, &mut outs, most);
            }
            if start < end && end == SET_AT {
                canceller.set_filter(&[&filter, &filter], 1e-3).unwrap();
            }
            start = end;
        }
        (outs, seen)
    }

    #[test]
    fn any_cut_gives_the_same_output() {
        let (reference, mics) = cut_scene();
        let (whole, whole_seen) = cut_run(&reference, &mics, &[reference.len()], u64::MAX);
        assert_eq!(
            whole_seen.len(),
            (LOST_AT / BLOCK) + (reference.len() - LOST_AT) / BLOCK
        );
        let irregular = [0, 1, 1023, 0, 5000, 17, 0, 160, 2048, 3];
        let cuts: [&[usize]; 7] = [
            &[reference.len()],
            &[1],
            &[7],
            &[256],
            &[320],
            &[1024],
            &irregular,
        ];
        for most in [u64::MAX, 7] {
            for sizes in cuts {
                let (outs, seen) = cut_run(&reference, &mics, sizes, most);
                for (m, (out, want)) in outs.iter().zip(&whole).enumerate() {
                    assert!(
                        bits(out) == bits(want),
                        "microphone {m}: cut {sizes:?}, pieces of {most}, differs from one call"
                    );
                }
                assert!(
                    seen == whole_seen,
                    "cut {sizes:?}, pieces of {most}: observations differ"
                );
            }
        }
    }

    #[test]
    fn observations_agree_with_the_samples() {
        let len = frames(2.0);
        let mut reference = white(len, REFERENCE_POWER, 46);
        reference[frames(0.5)..frames(1.0)].fill(0.0);
        let mics: Vec<Vec<f32>> = [room(200.0, 2), room(300.0, 5)]
            .iter()
            .enumerate()
            .map(|(m, path)| {
                let echo = convolve(&reference, path);
                sum(&echo, &white(len, 1e-5, 47 + m as u64))
            })
            .collect();
        let (outs, seen) = feed(&mut canceller(2), &reference, &mics);
        assert_eq!(seen.len(), len / BLOCK);
        assert!(seen.iter().any(|s| s.held) && seen.iter().any(|s| !s.held));
        let close =
            |got: u32, want: f64| (f64::from(f32::from_bits(got)) - want).abs() <= 1e-5 * want;
        for (k, s) in seen.iter().enumerate() {
            let block = k * BLOCK..(k + 1) * BLOCK;
            assert_eq!(s.frame, ((k + 1) * BLOCK) as u64);
            assert_eq!(
                s.held,
                mean_square(&reference[block.clone()]) < 1e-10,
                "block {k}"
            );
            for m in 0..2 {
                let fed = mean_square(&mics[m][block.clone()]);
                assert!(close(s.mic_power[m], fed), "block {k} microphone {m}");
                let out = mean_square(&outs[m][block.clone()]);
                assert!(close(s.output_power[m], out), "block {k} output {m}");
            }
        }
    }

    #[test]
    fn lost_with_nothing_to_do() {
        let (reference, mic, _) = white_scene(1.0, 48);
        let mics = [mic];
        let (plain, plain_seen) = feed(&mut canceller(1), &reference, &mics);

        let mut told = canceller(1);
        let mut untouched = vec![vec![7.0f32; reference.len()]];
        assert!(lost_into(&mut told, &mut untouched).is_empty());
        assert!(untouched[0].iter().all(|x| *x == 7.0));
        assert_eq!(feed(&mut told, &reference, &mics), (plain, plain_seen));

        let half = 5000;
        let run = |times: usize| {
            let mut canceller = canceller(1);
            let mut outs = vec![vec![0.0; reference.len()]];
            let mut seen = Vec::new();
            feed_range(
                &mut canceller,
                &reference,
                &mics,
                &mut outs,
                0..half,
                &mut seen,
            );
            for _ in 0..times {
                lost_into(&mut canceller, &mut outs);
            }
            feed_range(
                &mut canceller,
                &reference,
                &mics,
                &mut outs,
                half..reference.len(),
                &mut seen,
            );
            (outs, seen)
        };
        assert_eq!(run(2), run(1));
    }

    #[test]
    fn lost_samples() {
        let at = frames(12.0) + 100;
        let missing = 3000;
        let resume = at + missing;
        let (reference, mic, noise) = {
            let len = resume + FS + BLOCK;
            let reference = white(len, REFERENCE_POWER, 19);
            let echo = convolve(&reference, &room(200.0, 2));
            let noise = noise_below(&echo, 20.0, 20);
            let mic = sum(&echo, &noise);
            (reference, mic, noise)
        };
        let mics = [mic];
        let mut canceller = canceller(1);
        let mut outs = vec![vec![0.0; reference.len()]];
        let mut before = Vec::new();
        feed_range(
            &mut canceller,
            &reference,
            &mics,
            &mut outs,
            0..at,
            &mut before,
        );
        assert_eq!(before.last().map(|s| s.frame), Some(frames(12.0) as u64));

        let weights = bits_of(&canceller.weights);
        let variance = bits(&canceller.variance);
        let waiting = Span::new(frames(12.0) as u64, at as u64).unwrap();
        assert_eq!(lost_into(&mut canceller, &mut outs), waiting);
        assert!(bits_of(&canceller.weights) == weights);
        assert!(bits(&canceller.variance) == variance);

        let mut after = Vec::new();
        feed_range(
            &mut canceller,
            &reference,
            &mics,
            &mut outs,
            resume..reference.len(),
            &mut after,
        );
        let out = &outs[0];
        assert_eq!(
            after.first().map(|s| s.frame),
            Some((resume + BLOCK) as u64)
        );
        let last_fed = power_db(&out[at - BLOCK..at]) - power_db(&noise[at - BLOCK..at]);
        assert!(
            last_fed <= 1.5,
            "the last block fed before the loss: {last_fed} dB over the noise"
        );
        let (start, end) = (1536, FS);
        let settled = power_db(&out[resume + start..resume + end])
            - power_db(&noise[resume + start..resume + end]);
        assert!(
            settled <= 1.5,
            "after the loss, frames {start} to {end}: {settled} dB over the noise"
        );
    }

    #[test]
    fn lost_samples_clear_the_history() {
        let (mut canceller, _, _) = converged();
        lost_into(&mut canceller, &mut [vec![0.0; scene_len(12.0)]]);
        let mic = white(frames(1.0), 1e-3, 49);
        // The span after the loss starts below the frames already consumed.
        let (outs, seen) = feed(
            &mut canceller,
            &vec![0.0; mic.len()],
            std::slice::from_ref(&mic),
        );
        let done = mic.len() / BLOCK * BLOCK;
        assert_eq!(bits(&outs[0][..done]), bits(&mic[..done]));
        assert!(seen.iter().all(|s| s.held));
    }

    #[test]
    fn invalid_configurations_are_refused() {
        let with = |mics, partitions, drift| {
            KalmanCanceller::new(KalmanConfig {
                mics,
                partitions,
                drift,
            })
            .err()
        };
        for mics in [0, 65] {
            assert_eq!(
                with(mics, 16, 0.5),
                Some(KalmanError::MicsOutOfRange { mics })
            );
        }
        for partitions in [0, 65] {
            assert_eq!(
                with(1, partitions, 0.5),
                Some(KalmanError::PartitionsOutOfRange { partitions })
            );
        }
        for drift in [0.0, 1.0, 1.5, -0.5, f32::NAN, f32::INFINITY] {
            assert_eq!(
                with(1, 16, drift),
                Some(KalmanError::DriftOutOfRange),
                "drift {drift}"
            );
        }
        assert!(with(64, 64, 0.99999).is_none());
    }

    /// At 1, 3 and 64 partitions: a filter set to the exact paths reads back
    /// as set and cancels a noiseless echo through every partition to
    /// rounding, and any cut of the input gives the same output.
    #[test]
    fn other_partition_counts() {
        for partitions in [1, 3, 64] {
            let taps = partitions * BLOCK;
            let config = KalmanConfig {
                mics: 2,
                partitions,
                drift: 0.99999,
            };
            let paths: Vec<Vec<f32>> = (0..2).map(|m| white(taps, 1e-3, 60 + m)).collect();
            let start = |paths: &[Vec<f32>]| {
                let mut canceller = KalmanCanceller::new(config).unwrap();
                let views: Vec<&[f32]> = paths.iter().map(|p| p.as_slice()).collect();
                canceller.set_filter(&views, 1e-6).unwrap();
                canceller
            };

            let mut read = vec![0.0; taps];
            for (m, path) in paths.iter().enumerate() {
                start(&paths).read_filter(m, &mut read).unwrap();
                for (t, (got, want)) in read.iter().zip(path).enumerate() {
                    assert!(
                        (got - want).abs() <= 1e-5,
                        "{partitions} partitions, microphone {m}, tap {t}: {got} against {want}"
                    );
                }
            }

            let reference = white(taps + frames(0.25), REFERENCE_POWER, 62);
            let mics: Vec<Vec<f32>> = paths.iter().map(|p| convolve(&reference, p)).collect();
            let (whole, whole_seen) = feed(&mut start(&paths), &reference, &mics);
            for (m, (out, mic)) in whole.iter().zip(&mics).enumerate() {
                let depth =
                    power_db(&mic[..mic.len() - BLOCK]) - power_db(&out[..out.len() - BLOCK]);
                assert!(
                    depth >= 60.0,
                    "{partitions} partitions, microphone {m}: {depth} dB under the microphone"
                );
            }

            let irregular = [1, 1023, 0, 17, 300, 3];
            let mut canceller = start(&paths);
            let mut outs = vec![vec![0.0; reference.len()]; 2];
            let mut seen = Vec::new();
            let mut at = 0;
            for size in irregular.iter().cycle() {
                if at == reference.len() {
                    break;
                }
                let end = (at + size).min(reference.len());
                feed_range(
                    &mut canceller,
                    &reference,
                    &mics,
                    &mut outs,
                    at..end,
                    &mut seen,
                );
                at = end;
            }
            for (m, (out, want)) in outs.iter().zip(&whole).enumerate() {
                assert!(
                    bits(out) == bits(want),
                    "{partitions} partitions, microphone {m}: cut output differs"
                );
            }
            assert!(
                seen == whole_seen,
                "{partitions} partitions: cut observations differ"
            );
        }
    }

    /// Feeds `canceller` and `control` the same scene, from the frame where
    /// `canceller` would continue, and asserts their outputs and
    /// observations are bit-identical.
    fn assert_runs_alike(canceller: &mut KalmanCanceller, control: &mut KalmanCanceller) {
        let mics = canceller.config.mics;
        let first = canceller.cursor.end() as usize;
        let reference = white(frames(0.5), REFERENCE_POWER, 50);
        let inputs: Vec<Vec<f32>> = (0..mics)
            .map(|m| {
                let echo = convolve(&reference, &room(200.0, 2 + m as u64));
                sum(&echo, &white(reference.len(), 1e-5, 51 + m as u64))
            })
            .collect();
        let (outs, seen) = feed_at(canceller, first, &reference, &inputs);
        let (want, want_seen) = feed_at(control, first, &reference, &inputs);
        for (out, want) in outs.iter().zip(&want) {
            assert!(bits(out) == bits(want), "outputs differ");
        }
        assert!(seen == want_seen, "observations differ");
    }

    #[test]
    fn a_clone_taken_mid_block_continues_as_the_original() {
        let mut canceller = running();
        assert!(canceller.fill > 0);
        let mut control = canceller.clone();
        assert_runs_alike(&mut canceller, &mut control);
    }

    fn saved(canceller: &KalmanCanceller) -> Vec<u8> {
        let mut out = Vec::new();
        canceller.save(&mut Put::new(&mut out));
        out
    }

    #[test]
    fn a_restored_canceller_continues_as_the_saved_one() {
        let mut canceller = running();
        // Adapted, and with a partial block held.
        assert!(canceller.fill > 0);
        assert!(canceller.weights.iter().any(|w| *w != Complex::ZERO));
        let bytes = saved(&canceller);
        let mut restored = KalmanCanceller::new(config(2)).unwrap();
        let mut take = Take::new(&bytes);
        restored.restore(&mut take).unwrap();
        take.finish().unwrap();
        assert_eq!(saved(&restored), bytes);
        assert_runs_alike(&mut restored, &mut canceller);
    }

    #[test]
    fn bytes_of_another_canceller_are_refused_and_change_nothing() {
        let bytes = saved(&running());
        let three = saved(&KalmanCanceller::new(config(3)).unwrap());
        let other_partitions = saved(
            &KalmanCanceller::new(KalmanConfig {
                partitions: config(2).partitions + 1,
                ..config(2)
            })
            .unwrap(),
        );
        let mut wrong_mark = bytes.clone();
        wrong_mark[0] ^= 1;
        // The fill is the `u64` after the mark and the two counts; the newest
        // slot follows the cursor (mark, end, anchor) and the block count.
        let patched = |at: usize, value: usize| {
            let mut patched = bytes.clone();
            patched[at..at + 8].copy_from_slice(&(value as u64).to_le_bytes());
            patched
        };
        let whole_block = patched(20, BLOCK);
        let newest_past = patched(49, PARTITIONS);
        let cases: [(&[u8], Refused); 7] = [
            (
                &three,
                Refused::Value {
                    what: "count of microphones",
                },
            ),
            (
                &other_partitions,
                Refused::Value {
                    what: "count of partitions",
                },
            ),
            (
                &wrong_mark,
                Refused::Mark {
                    expected: MARK,
                    found: MARK ^ 1,
                },
            ),
            (
                &bytes[..bytes.len() - 1],
                Refused::Short {
                    wanted: 1028,
                    left: 1027,
                },
            ),
            // Cut inside the cursor, before its anchor.
            (&bytes[..40], Refused::Short { wanted: 1, left: 0 }),
            (&whole_block, Refused::Value { what: "fill" }),
            (
                &newest_past,
                Refused::Value {
                    what: "newest spectrum",
                },
            ),
        ];
        for (offered, refused) in cases {
            let mut canceller = running();
            let control = canceller.clone();
            let before = saved(&canceller);
            let mut take = Take::new(offered);
            assert_eq!(canceller.restore(&mut take), Err(refused));
            assert_eq!(take.left(), offered.len());
            assert_eq!(saved(&canceller), before);
            assert_runs_alike(&mut canceller, &mut control.clone());
        }
    }

    #[test]
    fn lost_refuses_writes_the_waiting_frames_and_lets_a_span_start_lower() {
        let mut canceller = running();
        let control = canceller.clone();
        let next = canceller.cursor.end();
        let waiting = Span::new(next - canceller.fill as u64, next).unwrap();
        let len = next as usize + BLOCK;
        let mut one = vec![vec![7.0f32; len]];
        assert_eq!(
            canceller.lost(&mut PlanarMut::new(0, &mut views_mut(&mut one)).unwrap()),
            Err(KalmanError::OutputCount {
                expected: 2,
                got: 1
            })
        );
        let mut short = vec![vec![7.0f32; next as usize - 1]; 2];
        let room = Span::new(0, next - 1).unwrap();
        assert_eq!(
            canceller.lost(&mut PlanarMut::new(0, &mut views_mut(&mut short)).unwrap()),
            Err(KalmanError::Span(SpanError::NoRoom {
                asked: waiting,
                room
            }))
        );
        assert!(one.iter().chain(&short).flatten().all(|x| *x == 7.0));
        assert_runs_alike(&mut canceller.clone(), &mut control.clone());

        let mut outs = vec![vec![7.0f32; len]; 2];
        assert_eq!(lost_into(&mut canceller, &mut outs), waiting);
        for out in &outs {
            let range = waiting.start() as usize..waiting.end() as usize;
            assert!(out[range.clone()].iter().all(|x| *x != 7.0));
            assert!(
                out[..range.start]
                    .iter()
                    .chain(&out[range.end..])
                    .all(|x| *x == 7.0)
            );
        }
        assert!(lost_into(&mut canceller, &mut outs).is_empty());

        let reference = white(BLOCK, REFERENCE_POWER, 55);
        let mics = vec![white(BLOCK, 1e-3, 56); 2];
        let (_, seen) = feed_at(&mut canceller, 10, &reference, &mics);
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].frame, 10 + BLOCK as u64);
        assert_eq!(canceller.cursor.end(), 10 + BLOCK as u64);
    }

    /// A two-microphone canceller part way through a white scene, partial
    /// block included.
    fn running() -> KalmanCanceller {
        let mut canceller = canceller(2);
        let reference = white(frames(0.5) + 100, REFERENCE_POWER, 52);
        let mics: Vec<Vec<f32>> = (0..2)
            .map(|m| convolve(&reference, &room(200.0, 2 + m)))
            .collect();
        feed(&mut canceller, &reference, &mics);
        canceller
    }

    #[test]
    fn set_filter_and_read_filter_refuse() {
        let mut canceller = running();
        let mut control = canceller.clone();
        let good = vec![0.01; TAPS];
        let short = vec![0.01; TAPS - 1];
        let mut nan = good.clone();
        nan[100] = f32::NAN;
        let mut infinite = good.clone();
        infinite[TAPS - 1] = f32::INFINITY;

        assert_eq!(
            canceller.set_filter(&[&good], 1e-3),
            Err(KalmanError::MicCount {
                expected: 2,
                got: 1
            })
        );
        assert_eq!(
            canceller.set_filter(&[&good, &short], 1e-3),
            Err(KalmanError::FilterLength {
                expected: TAPS,
                got: TAPS - 1
            })
        );
        for bad in [&nan, &infinite] {
            assert_eq!(
                canceller.set_filter(&[&good, bad], 1e-3),
                Err(KalmanError::NonFinite)
            );
        }
        for variance in [0.0, -1e-3, f32::NAN, f32::INFINITY, 1e-40] {
            assert_eq!(
                canceller.set_filter(&[&good, &good], variance),
                Err(KalmanError::VarianceOutOfRange),
                "variance {variance}"
            );
        }
        let mut taps = vec![0.0; TAPS];
        assert_eq!(
            canceller.read_filter(2, &mut taps),
            Err(KalmanError::MicOutOfRange { mic: 2, mics: 2 })
        );
        assert_eq!(
            canceller.read_filter(0, &mut taps[..TAPS - 1]),
            Err(KalmanError::FilterLength {
                expected: TAPS,
                got: TAPS - 1
            })
        );
        assert_runs_alike(&mut canceller, &mut control);
    }

    #[test]
    fn reading_the_filter_changes_nothing() {
        let mut canceller = running();
        let mut control = canceller.clone();
        let mut taps = vec![0.0; TAPS];
        for mic in 0..2 {
            canceller.read_filter(mic, &mut taps).unwrap();
        }
        assert_runs_alike(&mut canceller, &mut control);
    }

    #[test]
    fn invalid_blocks_are_refused_and_change_nothing() {
        let mut canceller = running();
        let mut control = canceller.clone();
        let next = canceller.cursor.end();
        let block_start = next - canceller.fill as u64;
        let len = 300;
        let reference = white(len, REFERENCE_POWER, 53);
        let mic = white(len, 1e-3, 54);

        /// The reference's and the microphones' channels and first frames,
        /// the output's channels and first frame, the span's first frame,
        /// and the error.
        struct Case {
            reference: Vec<Vec<f32>>,
            reference_first: u64,
            mics: Vec<Vec<f32>>,
            mics_first: u64,
            outputs: usize,
            out_first: u64,
            start: u64,
            error: KalmanError,
        }
        let base = |error| Case {
            reference: vec![reference.clone()],
            reference_first: next,
            mics: vec![mic.clone(), mic.clone()],
            mics_first: next,
            outputs: 2,
            out_first: block_start,
            start: next,
            error,
        };
        let end = next + len as u64;
        let asked = Span::new(next, end).unwrap();
        let mut cases = vec![
            Case {
                mics: vec![mic.clone()],
                ..base(KalmanError::MicCount {
                    expected: 2,
                    got: 1,
                })
            },
            Case {
                outputs: 3,
                ..base(KalmanError::OutputCount {
                    expected: 2,
                    got: 3,
                })
            },
            Case {
                reference: vec![reference.clone(); 2],
                ..base(KalmanError::ReferenceChannels { got: 2 })
            },
            Case {
                start: next + 1,
                ..base(KalmanError::Span(SpanError::NotContinuous {
                    expected: next,
                    got: next + 1,
                }))
            },
            Case {
                reference_first: next + 1,
                ..base(KalmanError::Span(SpanError::NotHeld {
                    asked,
                    held: Span::new(next + 1, end + 1).unwrap(),
                }))
            },
            Case {
                mics_first: next - 1,
                ..base(KalmanError::Span(SpanError::NotHeld {
                    asked,
                    held: Span::new(next - 1, end - 1).unwrap(),
                }))
            },
            Case {
                out_first: next,
                ..base(KalmanError::Span(SpanError::NoRoom {
                    asked: Span::new(block_start, block_start + BLOCK as u64).unwrap(),
                    room: Span::new(next, next + 2 * BLOCK as u64).unwrap(),
                }))
            },
        ];
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut signal = reference.clone();
            signal[200] = value;
            cases.push(Case {
                reference: vec![signal],
                ..base(KalmanError::NonFinite)
            });
            let mut signal = mic.clone();
            signal[10] = value;
            cases.push(Case {
                mics: vec![mic.clone(), signal],
                ..base(KalmanError::NonFinite)
            });
        }
        for case in cases {
            let reference = views(&case.reference);
            let mics = views(&case.mics);
            let mut outs = vec![vec![7.0f32; 2 * BLOCK]; case.outputs];
            let mut out_views = views_mut(&mut outs);
            let error = case.error;
            let mut called = false;
            assert_eq!(
                canceller.process(
                    &Planar::new(StreamKey(1), case.reference_first, &reference).unwrap(),
                    &Planar::new(MICS, case.mics_first, &mics).unwrap(),
                    Span::new(case.start, end).unwrap(),
                    &mut PlanarMut::new(case.out_first, &mut out_views).unwrap(),
                    &mut |_: Message<Observation>| called = true,
                ),
                Err(error)
            );
            assert!(!called, "{error:?}: a message was emitted");
            assert!(
                outs.iter().flatten().all(|x| *x == 7.0),
                "{error:?}: an output was written"
            );
        }

        // A span of no frames returns at once, unchecked.
        let empty = Span::new(next + 5, next + 5).unwrap();
        let nothing: [&[f32]; 0] = [];
        let mut no_outs: [&mut [f32]; 0] = [];
        assert_eq!(
            canceller.process(
                &Planar::new(StreamKey(1), 0, &nothing).unwrap(),
                &Planar::new(MICS, 0, &nothing).unwrap(),
                empty,
                &mut PlanarMut::new(0, &mut no_outs).unwrap(),
                &mut |_: Message<Observation>| panic!("a message was emitted"),
            ),
            Ok(empty)
        );
        assert_runs_alike(&mut canceller, &mut control);
    }
}
