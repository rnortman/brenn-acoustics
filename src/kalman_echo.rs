//! An echo canceller for several microphones against one reference: a
//! ready-made assembly of the reference's pre-processing and a canceller per
//! microphone.
//!
//! [`KalmanCanceller`] is a stage on the stage protocol, [`brenn_stage`]. It
//! reads the loudspeaker's reference, one channel, and the microphones, one
//! channel each, from two [`FrameSource`]s, and writes each microphone with
//! its estimate of the reference's echo taken out to a [`FrameSink`]. The
//! canceller is the stage's state: the caller creates it with
//! [`KalmanCanceller::new`], owns it and passes it to every call, and a
//! clone is a snapshot that continues exactly as the original would.
//!
//! # The blocks it wires
//!
//! - One [`ReferenceSpectra`], keeping `partitions` spectra: the reference's
//!   transform, its powers and its hold, computed once a block whatever the
//!   number of microphones.
//! - One [`MicCanceller`] per microphone, each with its own weights, their
//!   variance and its error's power, handed each block's [`ReferenceBlock`].
//! - One [`Workspace`], the cancellers' working space, used by each in turn.
//! - The framing: the block grid, the frames of the block being filled, and
//!   the view of every microphone's block together.
//!
//! Each block is public and usable without this assembly; a caller that
//! wants another arrangement (cancellers of different lengths on one
//! reference, the reference's spectra from elsewhere, a retention ring in
//! place of the assembly's lines) wires them itself.
//!
//! # Clocks
//!
//! The reference and the microphones are on one clock, in one epoch:
//! [`KalmanCanceller::process`] reads reference frame `n` against microphone
//! frame `n`. Only the microphones' stream key is read for the output; the
//! reference's stamps its own spectra and is compared with nothing, and the
//! canceller does not check that the two share a clock: that is its
//! caller's to hold. A reference on another clock is brought onto the
//! microphones' clock by a stage that crosses clocks, which writes it as a
//! new stream there, and not by an argument of the canceller. The reference
//! is any one-channel stream on that clock.
//!
//! The output is on the microphones' clock and epoch, at their indices, and
//! every message is stamped with the microphones' stream. The canceller reads
//! no rate: [`BLOCK`], `partitions * BLOCK` and the lag are frames, and "tens
//! of seconds" and the tested setting are at a nominal 16 kHz. A filter read
//! in one epoch is a valid prior in another: it is a function of the room
//! and of the two streams being on one clock, not of an index.
//!
//! # The recurrences
//!
//! The reference's are [`crate::reference_spectra`]'s and each microphone's
//! are [`crate::kalman_mic`]'s, on that microphone's frames alone. What the
//! canceller writes for a microphone, the messages it emits for it and its
//! part of each view are, to the bit, what a canceller of that one
//! microphone writes, emits and hands on the same reference: no quantity
//! passes between microphones, and which channel is first does not matter.
//!
//! **The block and the lag.** [`KalmanCanceller::process`] consumes spans in
//! order and accepts any cut of the input: the output, and the views of the
//! blocks it hands (**Spectra**), depend on the sequence of frames consumed
//! and on where in it [`KalmanCanceller::lost`] and
//! [`KalmanCanceller::set_filter`] were called, and on nothing else, and a
//! span of no frames does nothing. Output frame `n` is microphone frame `n`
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
//! `1e-10` adapts nothing on any microphone: `W` and `Q` stay as they were.
//! It still enters the reference history, moves each microphone's
//! constraint rotation and updates each `Psi`. A reference of zeros leaves
//! every `W` at zero and the output the microphones exactly. A held block's
//! spectra are still computed for every microphone, for the view it hands:
//! `C - 1` transforms of 512 points more than one microphone needs, about
//! 4 M operations per second at four microphones on a device that is not
//! playing.
//!
//! **Near end.** Each microphone's gain falls when its own error rises, so a
//! near-end talker slows adaptation without a separate detector, on each
//! microphone by what that microphone hears. Noise or a near end on one
//! microphone slows that microphone alone. A microphone of zeros keeps its
//! own filter at zero, writes zeros and leaves the others as they would be
//! without it. A microphone that goes silent after its filter converged,
//! muted under playback, writes its echo estimate, inverted, until its
//! filter has unlearned the path, and its output is louder than its input
//! for that time; on a block that is not held, an `output_power` above
//! `mic_power` is the sign.
//!
//! **Starting.** Each microphone adapts from its own level against the
//! reference, measured as it adapts, as [`crate::kalman_mic`]'s module
//! documentation states; [`KalmanCanceller::mic`]'s
//! [`MicCanceller::start`] says where each stands.
//!
//! **Tracking.** At the tested setting a path replaced outright takes tens
//! of seconds to be followed again. A caller that knows the path moved sets
//! the filter it reads back with a larger variance.
//!
//! **Observations.** For each block it completes, `process` emits one
//! [`Message`] of an [`Observation`] per microphone, in microphone order,
//! each stamped with the microphones' stream and the block's span: whether
//! the block was held, whether the microphone's canceller was starting, the
//! microphone's mean square as consumed and as written, and that canceller's
//! three figures of its own convergence, as [`crate::kalman_mic`]'s module
//! documentation states them. The bodies are plain `Copy` data, and a call over `n` frames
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
//! both, or the start of a new epoch. Frames waiting in a partial block are
//! cancelled at once with the weights as they stand, the rest of the block's
//! reference taken as zero, with no adaptation, no observation and no view,
//! and written at their own indices: the reference's
//! [`ReferenceSpectra::lost`] hands their [`ReferenceTail`] and each
//! microphone's [`MicCanceller::flush`] writes them. The reference history is
//! cleared, the weights, `Q` and `Psi` are kept, and the next span consumed
//! anchors a new block grid at whatever index it starts, earlier ones
//! included. The echo of what was played before and during the loss is not
//! cancelled after it, for as long as the path.
//!
//! **A filter as a prior.** [`KalmanCanceller::set_filter`] starts the
//! canceller from a filter given as `partitions * BLOCK` taps per
//! microphone, the path's impulse response, with a `variance`: the variance
//! of each bin's weight error. It makes every microphone's start. A small
//! variance trusts the filter, and a right filter cancels from the first
//! blocks; a wrong one set with a small variance stays wrong for a long
//! time. A variance of the order of the path's energy re-adapts from it as
//! from zero.
//! [`KalmanCanceller::read_filter`] reads a microphone's filter in the same
//! form: the constrained part of the weights, so that setting what was read
//! is a start from the same filter, not a bit-identical resume.
//!
//! **Saved state.** [`KalmanCanceller::save`] writes the canceller to bytes
//! and [`KalmanCanceller::restore`] reads them into a canceller built from
//! the same configuration: the frames of the block being filled, the cursor,
//! and each part's own saved state, so that the restored canceller writes
//! and says what the saved one would have, to the bit. That is the
//! bit-identical resume a filter read and set is not. A filter set from what
//! was read keeps only the constrained part of `W` and none of `Q`, `Psi` or
//! the history. About 120 KiB at four microphones and eight partitions,
//! almost all of it `W`. The saved cursor is of the microphones' clock in
//! the epoch they were counting in; whoever restores hands both inputs on
//! from there. [`KalmanCanceller::set_reference`] and
//! [`KalmanCanceller::set_mic`] build a state of chosen contents, and
//! [`KalmanCanceller::reference`] and [`KalmanCanceller::mic`] read it.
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
//! **Memory and cost.** With `C` microphones and `P` partitions, in bytes:
//! per microphone, weights `8 * 257 * P`, `Q` `4 * 257 * P` and `Psi`
//! `4 * 257`; once, the reference's spectra `8 * 257 * P` and their powers
//! `4 * 257 * P`, the working space's gain `4 * 257 * P`, and about 20 kB of
//! transform tables, scratch and lines; and the assembly's lines
//! `1024 * C`, residual spectra `8 * 257 * C` and echo powers `4 * 257 * C`.
//! Everything is allocated at construction: no call allocates. These are
//! counts on paper, not measured: per block that is not held, each
//! microphone costs about `17 * 257 * P` real multiplies, `257 * P` divides
//! and four transforms of 512 points, and the reference one transform and
//! `2 * 257` multiplies. Besides these, each microphone's frames are copied
//! twice, from the caller's source into the assembly's line and from the
//! line into the working space, and checked to be finite twice, by the
//! assembly over the span and by the microphone's canceller over its block;
//! the reference's frames are checked twice the same way. That is about
//! `3 * 256` loads per microphone a block, which the assembly spends so that
//! a refusal changes nothing in any part.
//!
//! # Spectra
//!
//! For each block it completes, after the block's frames are written and its
//! observations emitted, [`KalmanCanceller::process`] calls its `blocks`
//! argument once with a [`CancelledBlock`], lent for that call, in held
//! blocks as in others. It hands what the canceller computed for the block,
//! at no transform of its own:
//!
//! - [`CancelledBlock::residual`]: `E_c` for every microphone, the block
//!   transform of the block as written, by the definition in
//!   [`crate::spectrum`]. It is of the output, so it holds whatever echo the
//!   canceller left.
//! - [`CancelledBlock::echo_power`]: `|Y_c|^2` for every microphone, read
//!   from `Y_c` between the sum over partitions and the inverse transform.
//!   `Y_c` is the spectrum of the filter's output over the previous block
//!   and this one, of which only the last `BLOCK` frames are taken out; it
//!   is not the block transform of the echo taken out, and for steady
//!   playback its power is about twice that. A reader that sets the power
//!   against a residual scales it by the part of the echo it takes the
//!   canceller to leave; a cold filter leaves more than a converged one.
//! - [`CancelledBlock::held`]: as the block's observations say.
//! - [`CancelledBlock::reference`]: the reference's [`ReferenceBlock`], its
//!   spectra, their powers, the hold and the mean square, as the
//!   [`ReferenceSpectra`] inside handed it. Those spectra are of
//!   `[previous block ; block]` and not [`crate::spectrum`]'s block
//!   transform.
//!
//! The microphones' own spectra are not handed. [`KalmanCanceller::lost`]
//! hands no view: the frames it writes of a partial block have no spectra,
//! and a reader of the views is told of the discontinuity by its own
//! operation, which glue calls with the canceller's. A view's span is a
//! block of the output's grid, on the microphones' clock and in their epoch,
//! stamped with their stream, and each view starts where the last ended
//! until a `lost`. The residual spectra and the echo powers are scratch the
//! block step recomputes: they are not saved, and a restored canceller hands
//! what the saved one would have.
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

use crate::kalman_mic::{
    MicBlock, MicCanceller, MicConfig, MicError, MicFrames, MicObservation, MicRoom, Start,
    Workspace, check_finite_taps, check_variance,
};
use crate::reference_spectra::{ReferenceBlock, ReferenceError, ReferenceSpectra, ReferenceTail};
use crate::spectrum::{Complex, Spectra};
use crate::stage_io::{all_finite, copy_from};
use brenn_stage::saved::{Put, Refused, Take};
use brenn_stage::{
    Cursor, FrameSink, FrameSource, Message, MessageSink, Planar, Span, SpanError, Timing,
    check_held, check_room,
};
use std::fmt;

/// [`KalmanCanceller`]'s mark in saved bytes.
const MARK: u32 = u32::from_le_bytes(*b"kal3");

/// The block the filter works on, in frames of the clock the reference and
/// the microphones share: [`crate::reference_spectra::BLOCK`].
pub const BLOCK: usize = crate::reference_spectra::BLOCK;

/// The bins kept of a transform of real samples.
const BINS: usize = BLOCK + 1;
/// The most microphones a canceller is built with.
const MAX_MICS: usize = 64;

/// The most partitions a canceller is built with: [`KalmanConfig::partitions`]
/// above it is refused, so the longest path modelled is `MAX_PARTITIONS *
/// BLOCK` frames.
pub const MAX_PARTITIONS: usize = crate::kalman_mic::MAX_PARTITIONS;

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
    /// [`KalmanCanceller::set_reference`] was refused by the reference's
    /// [`ReferenceSpectra::set`], whose error this is.
    Reference(ReferenceError),
    /// [`KalmanCanceller::set_mic`] was refused by the microphone's
    /// [`MicCanceller::set`], whose error this is.
    Mic(MicError),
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
            KalmanError::Reference(error) => error.fmt(f),
            KalmanError::Mic(error) => error.fmt(f),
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
// TODO(quality-observation-copies-mic-observation-field-by-field): carry
// `MicObservation` once beside `mic` rather than restating its fields.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observation {
    /// The microphone, below `mics`.
    pub mic: usize,
    /// The block's reference was under the hold threshold: nothing adapted.
    pub held: bool,
    /// The microphone's canceller, having taken the block, was measuring its
    /// start and held no starting variance: it adapted nothing, as
    /// [`MicObservation::starting`].
    pub starting: bool,
    /// The mean square of the microphone's block as consumed.
    pub mic_power: f32,
    /// The mean square of the microphone's block as written.
    pub output_power: f32,
    /// The microphone's [`MicObservation::unlearned_power`].
    pub unlearned_power: f32,
    /// The microphone's [`MicObservation::weight_energy`].
    pub weight_energy: f32,
    /// The microphone's [`MicObservation::weight_variance`].
    pub weight_variance: f32,
}

/// What [`KalmanCanceller::process`] hands of one block besides its frames
/// and observations, lent for the length of one call of its `blocks`
/// argument: a reader keeps only what it copies. The module documentation's
/// **Spectra** section says what each quantity is.
///
/// **Clocks.** Everything describes the block of [`CancelledBlock::residual`]'s
/// span: frames of the microphones' clock in one epoch, stamped with the
/// microphones' stream, as the block's output and observations are. The
/// reference's view has the same span, of the clock the reference shares
/// with the microphones, stamped with the reference's stream.
#[derive(Clone, Copy, Debug)]
pub struct CancelledBlock<'a> {
    residual: Spectra<'a>,
    echo_power: &'a [f32],
    held: bool,
    reference: ReferenceBlock<'a>,
}

impl<'a> CancelledBlock<'a> {
    /// The block transform, as `crate::spectrum` defines it, of the block as
    /// written to the output: one channel per microphone, in microphone
    /// order, stamped with the microphones' stream and the block's span.
    /// Channel `c` is `E_c`. It holds whatever echo the canceller left.
    pub fn residual(&self) -> Spectra<'a> {
        self.residual
    }

    /// `|Y_c[k]|^2`, the power of the canceller's echo estimate in this block
    /// per microphone and bin: `mics * (BLOCK + 1)` values, microphone by
    /// microphone, in the layout of [`CancelledBlock::residual`]'s values.
    /// All zeros while the weights are zero or the reference history is
    /// silent; not zero in a held block whose history still holds what was
    /// played.
    ///
    /// It is the spectrum of the filter's output over the previous block and
    /// this one, not the block transform of the echo taken out, and for
    /// steady playback about twice its power. A reader scales it by the part
    /// of the echo it takes the canceller to leave; a canceller that has not
    /// converged leaves more than a converged one, for the tens of seconds a
    /// filter of zeros takes.
    pub fn echo_power(&self) -> &'a [f32] {
        self.echo_power
    }

    /// The block's reference was under the hold, as [`Observation::held`].
    pub fn held(&self) -> bool {
        self.held
    }

    /// The reference's spectra and their powers for the block and the
    /// `partitions - 1` before it, its hold and its mean square, as the
    /// canceller's [`ReferenceSpectra`] handed them: no transform is made
    /// for this view.
    pub fn reference(&self) -> ReferenceBlock<'a> {
        self.reference
    }
}

/// A microphone's refusal of a filter, as the canceller's: the refusals of
/// [`MicCanceller`]'s checks of taps and a variance.
fn filter_error(error: MicError) -> KalmanError {
    match error {
        MicError::FilterLength { expected, got } => KalmanError::FilterLength { expected, got },
        MicError::NonFinite => KalmanError::NonFinite,
        MicError::VarianceOutOfRange => KalmanError::VarianceOutOfRange,
        other => unreachable!("a microphone's check of a filter refused {other:?}"),
    }
}

/// The first `len` frames of each microphone's line in `lines`, one line of
/// `BLOCK` slots per microphone, written into `channels` as one slice per
/// microphone: what a [`Planar`] of the block being filled reads. Returns the
/// microphones' slices.
fn line_slices<'a>(
    lines: &'a [f32],
    len: usize,
    channels: &'a mut [&'a [f32]; MAX_MICS],
) -> &'a [&'a [f32]] {
    let lines = lines.as_chunks::<BLOCK>().0;
    for (slot, line) in channels.iter_mut().zip(lines) {
        *slot = &line[..len];
    }
    &channels[..lines.len()]
}

/// A streaming echo canceller for several microphones against one
/// reference. The [module documentation](self) gives the blocks it wires
/// and the behaviour, and its **Clocks** section what it assumes of the
/// clock the reference and the microphones share.
#[derive(Clone, Debug)]
pub struct KalmanCanceller {
    config: KalmanConfig,
    reference: ReferenceSpectra,
    /// One per microphone.
    mics: Vec<MicCanceller>,
    space: Workspace,
    /// Per microphone, `BLOCK` slots: slots below the reference's count of
    /// waiting frames hold the frames consumed into the current block. The
    /// reference's cursor and waiting frames are the canceller's.
    lines: Vec<f32>,
    /// `E_c` of the last block, microphone by microphone, `BINS` each.
    residuals: Vec<Complex>,
    /// `|Y_c|^2` of the last block, microphone by microphone, `BINS` each.
    echo_power: Vec<f32>,
}

impl KalmanCanceller {
    /// A canceller with every weight zero and every microphone measuring its
    /// start, as [`MicCanceller::new`] builds one. Refuses `mics`
    /// or `partitions` outside `1..=64` and a `drift` that is not finite or
    /// not within `(0, 1)`.
    pub fn new(config: KalmanConfig) -> Result<KalmanCanceller, KalmanError> {
        if !(1..=MAX_MICS).contains(&config.mics) {
            return Err(KalmanError::MicsOutOfRange { mics: config.mics });
        }
        let (mics, partitions) = (config.mics, config.partitions);
        let mic = MicCanceller::new(MicConfig {
            partitions,
            drift: config.drift,
        })
        .map_err(|error| match error {
            MicError::PartitionsOutOfRange { partitions } => {
                KalmanError::PartitionsOutOfRange { partitions }
            }
            MicError::DriftOutOfRange => KalmanError::DriftOutOfRange,
            other => unreachable!("a microphone's construction refused {other:?}"),
        })?;
        // A microphone's partitions are within the history a reference keeps
        // and the partitions a working space serves.
        Ok(KalmanCanceller {
            config,
            reference: ReferenceSpectra::new(partitions)
                .expect("the partitions are a history the reference keeps"),
            mics: vec![mic; mics],
            space: Workspace::new(partitions).expect("the partitions are a working space's"),
            lines: vec![0.0; mics * BLOCK],
            residuals: vec![Complex::ZERO; mics * BINS],
            echo_power: vec![0.0; mics * BINS],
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
    /// frames emits at most `mics * (n / BLOCK + 1)`. After a block's frames
    /// are written and its messages emitted, `blocks` is called once with the
    /// block's [`CancelledBlock`], lent for that call; a call over `n` frames
    /// hands at most `n / BLOCK + 1`. A caller with no reader passes
    /// `&mut |_| {}`.
    ///
    /// `reference` and `mics` are on one clock, in one epoch: reference frame
    /// `n` is read against microphone frame `n`. `reference.stream()` stamps
    /// the reference's spectra in the view and is compared with nothing, and
    /// nothing checks that the two share a clock. The output is on the
    /// microphones' clock and epoch. `span` holds no break and no lost frame
    /// of either input; frames missing from either are stated with
    /// [`KalmanCanceller::lost`].
    ///
    /// Returns the span written: from the start of the first block the call
    /// completes to the end of the last, empty when none completes. A span of
    /// no frames returns at once, having checked and changed nothing.
    ///
    /// Refuses, in this order and before anything changes (the canceller,
    /// `out`, `messages` and `blocks` are untouched): microphones of other than `mics`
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
        blocks: &mut impl FnMut(CancelledBlock<'_>),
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
        self.reference.cursor().check(span)?;
        check_held(reference, span)?;
        check_held(mics, span)?;
        // Unanchored, nothing waits and the grid starts at the span.
        let fill = self.fill();
        let block_start = span.start() - fill as u64;
        let completed = (fill as u64 + span.len()) / BLOCK as u64;
        let written = Span::from_len(block_start, completed * BLOCK as u64)
            .expect("the blocks completed end within the span");
        check_room(out, written)?;
        if !all_finite(reference, 1, span) || !all_finite(mics, count, span) {
            return Err(KalmanError::NonFinite);
        }

        let stream = mics.stream();
        let mut at = span.start();
        while at < span.end() {
            let fill = self.fill();
            let take = ((BLOCK - fill) as u64).min(span.end() - at);
            let piece = Span::from_len(at, take).expect("a piece within the span");
            let lines = self.lines.as_chunks_mut::<BLOCK>().0;
            for (c, line) in lines.iter_mut().enumerate() {
                copy_from(mics, c, piece, &mut line[fill..fill + take as usize]);
            }
            at += take;
            let KalmanCanceller {
                reference: spectra,
                mics: cancellers,
                space,
                lines,
                residuals,
                echo_power,
                ..
            } = self;
            // The piece ends at or before the block's end, so the reference
            // completes at most the one block whose frames the lines hold.
            spectra
                .process(reference, piece, &mut |block: ReferenceBlock<'_>| {
                    let mut channels = [&[][..]; MAX_MICS];
                    let source = Planar::new(
                        stream,
                        block.span().start(),
                        line_slices(lines, BLOCK, &mut channels),
                    )
                    .expect("a block's frames are a span");
                    for (c, canceller) in cancellers.iter_mut().enumerate() {
                        let at = c * BINS..(c + 1) * BINS;
                        canceller
                            .process(
                                space,
                                block,
                                MicFrames {
                                    source: &source,
                                    channel: c,
                                },
                                MicRoom {
                                    sink: &mut *out,
                                    channel: c,
                                },
                                &mut |message: Message<MicObservation>| {
                                    let MicObservation {
                                        held,
                                        starting,
                                        mic_power,
                                        output_power,
                                        unlearned_power,
                                        weight_energy,
                                        weight_variance,
                                    } = message.body;
                                    messages.emit(Message {
                                        stream: message.stream,
                                        span: message.span,
                                        body: Observation {
                                            mic: c,
                                            held,
                                            starting,
                                            mic_power,
                                            output_power,
                                            unlearned_power,
                                            weight_energy,
                                            weight_variance,
                                        },
                                    });
                                },
                                &mut |view: MicBlock<'_>| {
                                    residuals[at.clone()]
                                        .copy_from_slice(view.residual().channel(0));
                                    echo_power[at.clone()].copy_from_slice(view.echo_power());
                                },
                            )
                            .expect("the canceller's checks are each microphone's");
                    }
                    let residual = Spectra::new(stream, block.span(), count, residuals)
                        .expect("a block's spectra are of its microphones and bins");
                    blocks(CancelledBlock {
                        residual,
                        echo_power,
                        held: block.held(),
                        reference: block,
                    });
                })
                .expect("the canceller's checks are the reference's");
        }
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
    /// starts. Emits no message and hands no [`CancelledBlock`]: a reader of
    /// the views is told of the discontinuity by its own operation. Called
    /// twice, or before anything is consumed, it writes nothing and changes
    /// nothing further.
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
        let end = self.reference.cursor().end();
        let written =
            Span::new(end - self.fill() as u64, end).expect("the waiting frames end the input");
        check_room(out, written)?;
        let KalmanCanceller {
            reference: spectra,
            mics: cancellers,
            space,
            lines,
            ..
        } = self;
        let mut flushed = false;
        spectra.lost(&mut |tail: ReferenceTail<'_>| {
            flushed = true;
            let span = tail.span();
            // The reference's stream stamps nothing: a flush emits nothing.
            let mut channels = [&[][..]; MAX_MICS];
            let source = Planar::new(
                tail.stream(),
                span.start(),
                line_slices(lines, span.len() as usize, &mut channels),
            )
            .expect("a tail's frames are a span");
            for (c, canceller) in cancellers.iter_mut().enumerate() {
                canceller
                    .flush(
                        space,
                        tail,
                        MicFrames {
                            source: &source,
                            channel: c,
                        },
                        MicRoom {
                            sink: &mut *out,
                            channel: c,
                        },
                    )
                    .expect("the canceller's checks are each microphone's");
            }
        });
        if !flushed {
            for canceller in cancellers.iter_mut() {
                canceller.lost();
            }
        }
        Ok(written)
    }

    /// Frames in the block being filled: the reference's waiting frames.
    fn fill(&self) -> usize {
        self.reference.waiting().len()
    }

    /// Writes microphone `mic`'s filter to `taps`, `partitions * BLOCK` of
    /// them, tap `t` standing for a delay of `t` frames of the clock the
    /// reference and the microphones share: per partition, the
    /// first `BLOCK` frames of the inverse transform of its weights. Refuses
    /// a `mic` not below `mics` and `taps` of another length. Changes nothing
    /// a later block reads.
    pub fn read_filter(&mut self, mic: usize, taps: &mut [f32]) -> Result<(), KalmanError> {
        let mics = self.config.mics;
        if mic >= mics {
            return Err(KalmanError::MicOutOfRange { mic, mics });
        }
        let canceller = &self.mics[mic];
        canceller.check_taps(taps).map_err(filter_error)?;
        canceller
            .read_filter(&mut self.space, taps)
            .expect("the canceller's checks are the microphone's");
        Ok(())
    }

    /// Sets every microphone's filter from `taps`, one slice of
    /// `partitions * BLOCK` taps per microphone, and every bin of each
    /// microphone's `Q` to `variance`, making every microphone's start, as
    /// [`MicCanceller::set_filter`] does. The reference history, each `Psi`, the
    /// rotation and the block grid are kept; the filter takes effect from the
    /// next block that completes. Refuses a count of slices that is not
    /// `mics`, a slice of another length, a tap that is not finite and a
    /// `variance` that is not above zero, finite and normal, before anything
    /// changes.
    ///
    /// Tap `t` is a delay of `t` frames of the shared clock. A filter read in
    /// one epoch is a valid prior in another: it depends on the room and on
    /// the two streams being on one clock, not on an index.
    pub fn set_filter(&mut self, taps: &[&[f32]], variance: f32) -> Result<(), KalmanError> {
        let mics = self.config.mics;
        if taps.len() != mics {
            return Err(KalmanError::MicCount {
                expected: mics,
                got: taps.len(),
            });
        }
        for (canceller, filter) in self.mics.iter().zip(taps) {
            canceller.check_taps(filter).map_err(filter_error)?;
        }
        for filter in taps {
            check_finite_taps(filter).map_err(filter_error)?;
        }
        check_variance(variance).map_err(filter_error)?;
        for (canceller, filter) in self.mics.iter_mut().zip(taps) {
            canceller
                .set_filter(&mut self.space, filter, variance)
                .expect("the canceller's checks are each microphone's");
        }
        Ok(())
    }

    /// The reference's pre-processing inside the canceller, to read: its
    /// history, the previous block and the frames waiting.
    pub fn reference(&self) -> &ReferenceSpectra {
        &self.reference
    }

    /// Microphone `c`'s canceller, to read: its weights, `Q`, `Psi`, count
    /// of blocks and start. Panics on a `c` not below `mics`, as a slice index does.
    pub fn mic(&self, c: usize) -> &MicCanceller {
        &self.mics[c]
    }

    /// Sets the reference's previous block and history to chosen contents,
    /// as [`ReferenceSpectra::set`] does; the frames waiting and the cursor
    /// are kept. Refuses what it refuses, as [`KalmanError::Reference`],
    /// before anything changes.
    ///
    /// The frames and spectra are taken as of the shared clock before the
    /// block being filled; nothing checks it.
    pub fn set_reference(
        &mut self,
        previous: &[f32],
        spectra: &[Complex],
    ) -> Result<(), KalmanError> {
        self.reference
            .set(previous, spectra)
            .map_err(KalmanError::Reference)
    }

    /// Sets microphone `c`'s weights, `Q`, `Psi`, count of blocks and start
    /// to chosen contents, as [`MicCanceller::set`] does. Refuses, before
    /// anything changes, a `c` not below `mics`
    /// ([`KalmanError::MicOutOfRange`]), then what [`MicCanceller::set`]
    /// refuses, as [`KalmanError::Mic`].
    pub fn set_mic(
        &mut self,
        c: usize,
        weights: &[Complex],
        variance: &[f32],
        error_power: &[f32],
        blocks: u64,
        start: Start,
    ) -> Result<(), KalmanError> {
        let mics = self.config.mics;
        if c >= mics {
            return Err(KalmanError::MicOutOfRange { mic: c, mics });
        }
        self.mics[c]
            .set(weights, variance, error_power, blocks, start)
            .map_err(KalmanError::Mic)
    }

    /// Saves the canceller, as `brenn_stage::saved` states: its mark,
    /// `kal3`; the counts of microphones and partitions it was built with;
    /// the fill; the cursor; each microphone's frames of the block being
    /// filled, below the fill; then the reference's saved state and each
    /// microphone's, in order. The configuration's drift and the scratch the
    /// block step recomputes are not saved. Allocates nothing where `put`'s
    /// vector has room.
    ///
    /// The cursor's end is an index of the microphones' clock in the epoch
    /// they were counting in; the bytes name no stream of the microphones
    /// and no epoch.
    pub fn save(&self, put: &mut Put<'_>) {
        let fill = self.fill();
        put.mark(MARK);
        put.usize(self.config.mics);
        put.usize(self.config.partitions);
        put.usize(fill);
        self.reference.cursor().save(put);
        for line in self.lines.as_chunks::<BLOCK>().0 {
            put.f32s(&line[..fill]);
        }
        self.reference.save(put);
        for canceller in &self.mics {
            canceller.save(put);
        }
    }

    /// Restores a canceller [`KalmanCanceller::save`] saved into this one,
    /// built from the same configuration, which then continues exactly as
    /// the saved one would: the same frames written and the same
    /// observations, to the bit. This is the bit-identical resume that
    /// [`KalmanCanceller::read_filter`] and [`KalmanCanceller::set_filter`]
    /// are not. Refuses, changing nothing: another mark, bytes that end
    /// early, another count of microphones or partitions, a fill of a whole
    /// block or more, a waiting frame that is not finite (`"fill"`), what a
    /// part's own restore refuses, and parts that do not stand together:
    /// the reference's cursor and count of waiting frames other than the
    /// cursor and fill saved before it,
    /// or a microphone's cursor anchored other than at the start of the
    /// block being filled (`"kalman parts"`). Bytes saved under the earlier
    /// marks `kal1` and `kal2` are refused by their mark. Allocates nothing.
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
        let lines = ahead.f32s(mics * fill)?;
        if !lines.iter().all(f32::is_finite) {
            return Err(Refused::Value { what: "fill" });
        }

        let parts = ahead.clone();
        let (reference_cursor, reference_fill) = self.reference.check(&mut ahead)?;
        let block_start = cursor.end().checked_sub(fill as u64);
        let mut together =
            reference_cursor == cursor && reference_fill == fill && block_start.is_some();
        for canceller in &self.mics {
            let mic = canceller.check_saved(&mut ahead)?;
            together &= !mic.anchored() || (cursor.anchored() && block_start == Some(mic.end()));
        }
        if !together {
            return Err(Refused::Value {
                what: "kalman parts",
            });
        }
        *take = ahead;

        for (i, value) in lines.iter().enumerate() {
            self.lines[(i / fill) * BLOCK + i % fill] = value;
        }
        let mut parts = parts;
        self.reference
            .restore(&mut parts)
            .expect("the reference's bytes were checked");
        for canceller in &mut self.mics {
            canceller
                .restore(&mut parts)
                .expect("each microphone's bytes were checked");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::Fft;
    use crate::spectrum::block_transform;
    use crate::test_signals::{
        FS, REFERENCE_POWER, amplified, bits, complex_bits, convolve, dft, frames, gain_db,
        low_passed, mean_square, noise_below, out_span, over_noise, power_db, room, scene_len, sum,
        test_path, white, white_scene,
    };
    use brenn_stage::{Pieces, Planar, PlanarMut, StreamKey};
    use std::cell::RefCell;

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

    /// A canceller of zeros with every microphone's start stated: no taps
    /// and every bin of `Q` at `1e-2`, adapting from its first block.
    fn stated(mics: usize) -> KalmanCanceller {
        let mut canceller = canceller(mics);
        let zeros = vec![0.0; TAPS];
        canceller.set_filter(&vec![&zeros[..]; mics], 1e-2).unwrap();
        canceller
    }

    /// The transform's length.
    const M: usize = 2 * BLOCK;

    /// Every microphone's `W`, microphone by microphone.
    fn all_weights(canceller: &KalmanCanceller) -> Vec<Complex> {
        (0..canceller.config.mics)
            .flat_map(|c| canceller.mic(c).weights().to_vec())
            .collect()
    }

    /// Every microphone's `Q`, microphone by microphone.
    fn all_variance(canceller: &KalmanCanceller) -> Vec<f32> {
        (0..canceller.config.mics)
            .flat_map(|c| canceller.mic(c).variance().to_vec())
            .collect()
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
    /// owned, with the powers' bits, and its view's values' bits.
    #[derive(Debug, PartialEq)]
    struct Seen {
        frame: u64,
        held: bool,
        mic_power: Vec<u32>,
        output_power: Vec<u32>,
        /// Per microphone: `starting`, then the bits of `unlearned_power`,
        /// `weight_energy` and `weight_variance`.
        figures: Vec<(bool, [u32; 3])>,
        viewed: bool,
        residual: Vec<(u32, u32)>,
        echo_power: Vec<u32>,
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
                figures: Vec::new(),
                viewed: false,
                residual: Vec::new(),
                echo_power: Vec::new(),
            });
        }
        let last = seen.last_mut().expect("microphone 0 comes first");
        assert_eq!((last.frame, last.held), (span.end(), body.held));
        assert!(!last.viewed, "an observation after its block's view");
        assert_eq!(last.mic_power.len(), body.mic);
        last.mic_power.push(body.mic_power.to_bits());
        last.output_power.push(body.output_power.to_bits());
        last.figures.push((
            body.starting,
            [
                body.unlearned_power.to_bits(),
                body.weight_energy.to_bits(),
                body.weight_variance.to_bits(),
            ],
        ));
    }

    /// Joins `view` to the last block in `seen`, whose every microphone's
    /// observation has come and which has no view yet, and checks its stamp
    /// and shape.
    fn attach(seen: &mut [Seen], view: CancelledBlock<'_>) {
        let last = seen
            .last_mut()
            .expect("a view follows its block's observations");
        assert!(!last.viewed, "two views of one block");
        let residual = view.residual();
        assert_eq!(residual.stream(), MICS);
        assert_eq!(
            residual.span(),
            Span::new(last.frame - BLOCK as u64, last.frame).unwrap()
        );
        assert_eq!(residual.channels(), last.mic_power.len());
        assert_eq!(residual.bins(), BINS);
        assert_eq!(view.held(), last.held);
        assert_eq!(view.echo_power().len(), residual.channels() * BINS);
        last.residual = (0..residual.channels())
            .flat_map(|c| residual.channel(c))
            .map(|v| (v.re.to_bits(), v.im.to_bits()))
            .collect();
        last.echo_power = bits(view.echo_power());
        last.viewed = true;
    }

    /// Calls `process`, folding the messages and the views into `seen`, and
    /// checks that every block seen has its view. Returns the span written.
    fn process_into(
        canceller: &mut KalmanCanceller,
        reference: &(impl FrameSource<f32> + ?Sized),
        mics: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        out: &mut (impl FrameSink<f32> + ?Sized),
        seen: &mut Vec<Seen>,
    ) -> Span {
        let cell = RefCell::new(std::mem::take(seen));
        let written = canceller
            .process(
                reference,
                mics,
                span,
                out,
                &mut |m| fold(&mut cell.borrow_mut(), m),
                &mut |v| attach(&mut cell.borrow_mut(), v),
            )
            .unwrap();
        *seen = cell.into_inner();
        assert!(seen.iter().all(|s| s.viewed), "a block without its view");
        written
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
        process_into(canceller, &reference, &mics, span, &mut out, seen)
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
        let fill = canceller.fill();
        let mut outs = vec![vec![0.0; fill + len]; mics.len()];
        let mut out_views = views_mut(&mut outs);
        let mut seen = Vec::new();
        let first = first as u64;
        process_into(
            canceller,
            &Planar::new(StreamKey(1), first, &reference).unwrap(),
            &Planar::new(MICS, first, &mics).unwrap(),
            Span::new(first, first + len as u64).unwrap(),
            &mut PlanarMut::new(first - fill as u64, &mut out_views).unwrap(),
            &mut seen,
        );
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
        let early = over_noise(&out, &noise, 0.0, 0.5, 0);
        assert!(early >= 15.0, "over [0, 0.5] {early} dB over the noise");
        let late = over_noise(&out, &noise, 10.0, 12.0, 0);
        assert!(late <= 1.5, "over [10, 12] {late} dB over the noise");
    }

    #[test]
    fn speech_like_reference_converges() {
        let reference = low_passed(scene_len(16.0), REFERENCE_POWER, 3);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 15.0, 4);
        let (outs, _) = feed(&mut canceller(1), &reference, &[sum(&echo, &noise)]);
        let early = over_noise(&outs[0], &noise, 0.0, 0.5, 0);
        assert!(early >= 10.0, "over [0, 0.5] {early} dB over the noise");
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
            all_variance(&canceller)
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
        let weights = all_weights(&canceller);
        let variance = all_variance(&canceller);
        run(&mut canceller, silence + BLOCK..resume);
        assert!(complex_bits(&all_weights(&canceller)) == complex_bits(&weights));
        assert!(bits(&all_variance(&canceller)) == bits(&variance));
        run(&mut canceller, resume..reference.len());
        assert_eq!(seen.len(), reference.len() / BLOCK);
        assert!(seen[silence / BLOCK..resume / BLOCK].iter().all(|s| s.held));
        let level = over_noise(&outs[0], &noise, 14.0, 15.0, 0);
        assert!(level <= 1.5, "over [14, 15] {level} dB over the noise");
    }

    /// The reference, microphones and noises of a scene of `seconds` on four
    /// paths, each microphone's noise 20 dB under its echo. Microphone 3's
    /// path has four times the energy of microphone 0's.
    fn four_paths(seconds: f64) -> (Vec<f32>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let reference = white(scene_len(seconds), REFERENCE_POWER, 17);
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
        (reference, mics, noises)
    }

    #[test]
    fn several_microphones_on_different_paths() {
        let (reference, mics, noises) = four_paths(8.0);
        let (outs, _) = feed(&mut canceller(4), &reference, &mics);
        for (m, (out, noise)) in outs.iter().zip(&noises).enumerate() {
            let late = over_noise(out, noise, 6.0, 8.0, 0);
            assert!(
                late <= 1.5,
                "microphone {m}: over [6, 8] {late} dB over the noise"
            );
        }
    }

    /// Asserts that channel `c` of a run of several microphones from a
    /// stated start, `outs` and `seen`, is to the bit what a one-microphone
    /// canceller from the same start writes, emits and hands fed that
    /// channel, `mic`, alone on `reference`.
    fn assert_alone(reference: &[f32], mic: &[f32], c: usize, outs: &[Vec<f32>], seen: &[Seen]) {
        let (alone, alone_seen) = feed(&mut stated(1), reference, &[mic.to_vec()]);
        assert!(bits(&outs[c]) == bits(&alone[0]), "microphone {c}: frames");
        assert_eq!(seen.len(), alone_seen.len());
        for (k, (s, a)) in seen.iter().zip(&alone_seen).enumerate() {
            assert_eq!((s.frame, s.held), (a.frame, a.held), "block {k}");
            assert_eq!(s.mic_power[c], a.mic_power[0], "block {k}, microphone {c}");
            assert_eq!(
                s.output_power[c], a.output_power[0],
                "block {k}, microphone {c}"
            );
            assert_eq!(s.figures[c], a.figures[0], "block {k}, microphone {c}");
            assert!(
                s.residual[c * BINS..(c + 1) * BINS] == a.residual[..],
                "block {k}, microphone {c}: residual"
            );
            assert!(
                s.echo_power[c * BINS..(c + 1) * BINS] == a.echo_power[..],
                "block {k}, microphone {c}: echo power"
            );
        }
    }

    #[test]
    fn a_silent_microphone_leaves_the_others_alone() {
        let (reference, mic, _) = white_scene(4.0, 1);
        let silent = vec![0.0; reference.len()];
        for (heard, inputs) in [
            (1, [silent.clone(), mic.clone()]),
            (0, [mic.clone(), silent]),
        ] {
            let (outs, seen) = feed(&mut stated(2), &reference, &inputs);
            assert!(outs[1 - heard].iter().all(|&s| s == 0.0));
            assert!(seen.iter().all(|s| !s.held));
            assert_alone(&reference, &mic, heard, &outs, &seen);
            for (k, s) in seen.iter().enumerate() {
                let mic_power = f32::from_bits(s.mic_power[heard]);
                let output_power = f32::from_bits(s.output_power[heard]);
                assert!(
                    output_power <= mic_power,
                    "block {k}: microphone {heard} in {mic_power}, out {output_power}"
                );
            }
        }
    }

    #[test]
    fn each_microphone_is_cancelled_alone() {
        let len = scene_len(4.0);
        let reference = white(len, REFERENCE_POWER, 80);
        let echo = |path: &[f32]| convolve(&reference, path);
        let quiet = echo(&amplified(&room(300.0, 5), 0.1));
        let mut near = low_passed(len, mean_square(&quiet), 81);
        near[..frames(1.0)].fill(0.0);
        let mics = vec![
            sum(&echo(&room(200.0, 2)), &white(len, 1e-5, 82)),
            sum(&quiet, &near),
            vec![0.0; len],
            sum(
                &echo(&amplified(&room(150.0, 9), 2.0)),
                &white(len, 1e-4, 83),
            ),
        ];
        let (outs, seen) = feed(&mut stated(4), &reference, &mics);
        for (c, mic) in mics.iter().enumerate() {
            assert_alone(&reference, mic, c, &outs, &seen);
        }
    }

    /// A reference view's stream, span, hold, mean square's bits, and every
    /// spectrum's and power's bits, newest first.
    type ReferenceBits = (u32, Span, bool, u32, Vec<(u32, u32)>, Vec<u32>);

    /// The bits of a reference view, as [`ReferenceBits`] lists them.
    fn reference_bits(view: ReferenceBlock<'_>) -> ReferenceBits {
        let spectra = (0..view.history())
            .flat_map(|p| view.spectrum(p).to_vec())
            .collect::<Vec<_>>();
        let powers = (0..view.history())
            .flat_map(|p| view.power(p).to_vec())
            .collect::<Vec<_>>();
        (
            view.stream().0,
            view.span(),
            view.held(),
            view.mean_square().to_bits(),
            complex_bits(&spectra),
            bits(&powers),
        )
    }

    #[test]
    fn the_view_hands_the_reference() {
        let len = frames(1.5) / BLOCK * BLOCK;
        let mut reference = white(len, REFERENCE_POWER, 84);
        reference[frames(0.5)..frames(1.0)].fill(0.0);
        let mics = vec![convolve(&reference, &room(200.0, 2)); 2];
        let source = [reference.as_slice()];
        let source = Planar::new(StreamKey(1), 0, &source).unwrap();
        let span = Span::new(0, len as u64).unwrap();

        let mut want = Vec::new();
        ReferenceSpectra::new(PARTITIONS)
            .unwrap()
            .process(&source, span, &mut |view| want.push(reference_bits(view)))
            .unwrap();

        let mic_views = views(&mics);
        let mut outs = vec![vec![0.0; len]; 2];
        let mut out_views = views_mut(&mut outs);
        let mut got = Vec::new();
        stated(2)
            .process(
                &source,
                &Planar::new(MICS, 0, &mic_views).unwrap(),
                span,
                &mut PlanarMut::new(0, &mut out_views).unwrap(),
                &mut |_: Message<Observation>| {},
                &mut |view: CancelledBlock<'_>| {
                    assert_eq!(view.held(), view.reference().held());
                    assert_eq!(view.reference().span(), view.residual().span());
                    got.push(reference_bits(view.reference()));
                },
            )
            .unwrap();
        assert_eq!(got.len(), len / BLOCK);
        assert!(got.iter().any(|g| g.2) && got.iter().any(|g| !g.2));
        assert!(got == want, "the view's reference is not the stage's");
    }

    #[test]
    fn set_mic_and_set_reference_build_a_canceller_that_continues() {
        // Whole blocks only: the setters leave the frames waiting.
        let mut reached = stated(2);
        let reference = white(8 * BLOCK, REFERENCE_POWER, 85);
        let mics: Vec<Vec<f32>> = (0..2)
            .map(|m| convolve(&reference, &room(200.0, 2 + m)))
            .collect();
        feed(&mut reached, &reference, &mics);
        assert_eq!(reached.fill(), 0);

        let mut built = canceller(2);
        let spectra: Vec<Complex> = (0..PARTITIONS)
            .flat_map(|p| reached.reference().spectrum(p).to_vec())
            .collect();
        built
            .set_reference(reached.reference().previous(), &spectra)
            .unwrap();
        for c in 0..2 {
            let mic = reached.mic(c);
            built
                .set_mic(
                    c,
                    mic.weights(),
                    mic.variance(),
                    mic.error_power(),
                    mic.blocks(),
                    mic.start(),
                )
                .unwrap();
            assert_eq!(built.mic(c).start(), Start::Made);
        }
        assert!(complex_bits(&all_weights(&built)) == complex_bits(&all_weights(&reached)));
        assert!(bits(&all_variance(&built)) == bits(&all_variance(&reached)));
        assert_runs_alike(&mut reached, &mut built);

        let mut canceller = running();
        let control = canceller.clone();
        let before = saved(&canceller);
        let mic = control.mic(0);
        let short = &mic.weights()[1..];
        let mut negative = mic.variance().to_vec();
        negative[3] = -1.0;
        let previous = control.reference().previous();
        let mut nan = control.reference().spectrum(0).to_vec();
        nan.resize(PARTITIONS * BINS, Complex::ZERO);
        nan[5] = Complex::new(f32::NAN, 0.0);
        let made = Start::Made;
        let too_long = Start::Measuring {
            blocks: mic.start_blocks(),
            mic: 1.0,
            reference: 1.0,
        };
        let (weights, variance, error_power) = (mic.weights(), mic.variance(), mic.error_power());
        let cases = [
            (
                canceller.set_mic(2, weights, variance, error_power, 0, made),
                KalmanError::MicOutOfRange { mic: 2, mics: 2 },
            ),
            (
                canceller.set_mic(0, short, variance, error_power, 0, made),
                KalmanError::Mic(MicError::Length {
                    expected: PARTITIONS * BINS,
                    got: PARTITIONS * BINS - 1,
                }),
            ),
            (
                canceller.set_mic(1, weights, &negative, error_power, 0, made),
                KalmanError::Mic(MicError::NegativeVariance),
            ),
            (
                canceller.set_mic(1, weights, variance, error_power, 0, too_long),
                KalmanError::Mic(MicError::Start),
            ),
            (
                canceller.set_reference(&previous[1..], &nan),
                KalmanError::Reference(ReferenceError::Length {
                    expected: BLOCK,
                    got: BLOCK - 1,
                }),
            ),
            (
                canceller.set_reference(previous, &nan),
                KalmanError::Reference(ReferenceError::NonFinite),
            ),
        ];
        for (got, want) in cases {
            assert_eq!(got, Err(want));
            let text = match want {
                KalmanError::Mic(error) => error.to_string(),
                KalmanError::Reference(error) => error.to_string(),
                other => other.to_string(),
            };
            assert_eq!(want.to_string(), text);
        }
        assert_eq!(saved(&canceller), before);
        assert_runs_alike(&mut canceller, &mut control.clone());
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
        assert!(all_variance(&started).iter().all(|q| *q == 1e-4));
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
        assert!(all_weights(&canceller).iter().all(|w| *w == Complex::ZERO));
        assert_eq!(seen.len(), len / BLOCK);
        for s in &seen {
            assert!(s.held, "block ending at {} not held", s.frame);
            assert_eq!(s.output_power, s.mic_power);
            assert!(s.echo_power.iter().all(|p| f32::from_bits(*p) == 0.0));
        }
    }

    #[test]
    fn every_view_is_the_transform_of_the_output() {
        let len = frames(1.5) / BLOCK * BLOCK;
        let mut reference = white(len, REFERENCE_POWER, 70);
        let (stop, resume) = (frames(0.5), frames(1.0));
        reference[stop..resume].fill(0.0);
        let mics: Vec<Vec<f32>> = [room(200.0, 2), room(300.0, 5), room(150.0, 9)]
            .iter()
            .enumerate()
            .map(|(m, path)| {
                let echo = convolve(&reference, path);
                sum(&echo, &white(len, 1e-5, 71 + m as u64))
            })
            .collect();
        let (outs, seen) = feed(&mut stated(3), &reference, &mics);
        assert_eq!(seen.len(), len / BLOCK);
        assert!(seen.iter().any(|s| s.held) && seen.iter().any(|s| !s.held));

        let fft = Fft::new(M);
        let mut scratch = vec![Complex::ZERO; M];
        let mut bins = vec![Complex::ZERO; BINS];
        for (k, s) in seen.iter().enumerate() {
            for (c, out) in outs.iter().enumerate() {
                block_transform(
                    &fft,
                    &mut scratch,
                    &out[k * BLOCK..(k + 1) * BLOCK],
                    &mut bins,
                );
                assert!(
                    s.residual[c * BINS..(c + 1) * BINS] == complex_bits(&bins),
                    "block {k}, microphone {c}: the view is not the output's transform"
                );
            }
        }

        // The first block wholly after playback stops is held, and its
        // history still holds what was played.
        let after = seen[stop.div_ceil(BLOCK)].echo_power.chunks(BINS);
        assert!(seen[stop.div_ceil(BLOCK)].held);
        for (c, power) in after.enumerate() {
            assert!(
                power.iter().any(|p| f32::from_bits(*p) > 0.0),
                "microphone {c}: no echo power in a held block after playback"
            );
        }
    }

    #[test]
    fn the_echo_power_is_the_estimates() {
        let (gain, delay) = (0.5f32, 37);
        let reference = white(4 * BLOCK, REFERENCE_POWER, 72);
        let mics = vec![white(4 * BLOCK, 1e-4, 73), white(4 * BLOCK, 1e-4, 74)];
        let mut canceller = canceller(2);
        let mut outs = vec![vec![0.0; reference.len()]; 2];
        let mut seen = Vec::new();
        feed_range(
            &mut canceller,
            &reference,
            &mics,
            &mut outs,
            0..3 * BLOCK,
            &mut seen,
        );
        let mut taps = vec![0.0; TAPS];
        taps[delay] = gain;
        canceller.set_filter(&[&taps, &taps], 1e-2).unwrap();
        feed_range(
            &mut canceller,
            &reference,
            &mics,
            &mut outs,
            3 * BLOCK..4 * BLOCK,
            &mut seen,
        );

        // R, the 512-point transform of the previous block and this one.
        let line = &reference[2 * BLOCK..4 * BLOCK];
        let line: Vec<Complex> = line.iter().map(|&r| Complex::new(r, 0.0)).collect();
        let want: Vec<f64> = dft(&line, -1.0)[..BINS]
            .iter()
            .map(|(re, im)| f64::from(gain).powi(2) * (re * re + im * im))
            .collect();
        let peak = want.iter().copied().fold(0.0, f64::max);
        let last = seen.last().unwrap();
        for (c, power) in last.echo_power.chunks(BINS).enumerate() {
            for (k, (got, want)) in power.iter().zip(&want).enumerate() {
                let got = f64::from(f32::from_bits(*got));
                assert!(
                    (got - want).abs() <= 1e-3 * want + 1e-5 * peak,
                    "microphone {c}, bin {k}: {got} against {want}"
                );
            }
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
        assert!(all_weights(&canceller).iter().all(|w| *w == Complex::ZERO));
        assert_eq!(bits(&outs[0]), bits(&mic));
    }

    #[test]
    fn the_output_lag() {
        let (reference, mic, _) = white_scene(0.1, 43);
        let mics = [mic];
        let mut canceller = stated(1);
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

    /// The cut test's run: the scene consumed by a canceller `start` builds
    /// in calls of `sizes`, cycled, through sources and a sink handing out
    /// pieces of at most `most` frames, with `lost` before frame `LOST_AT`
    /// and `set_filter` before `SET_AT`. The span after `lost` starts where
    /// the loss was stated.
    fn cut_run(
        start: fn(usize) -> KalmanCanceller,
        reference: &[f32],
        mics: &[Vec<f32>],
        sizes: &[usize],
        most: u64,
    ) -> (Vec<Vec<f32>>, Vec<Seen>) {
        let filter = as_filter(&room(250.0, 7));
        let mut canceller = start(2);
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

    /// From a stated start, and from `new`, whose start the scene crosses.
    #[test]
    fn any_cut_gives_the_same_output() {
        any_cut_from(stated);
        any_cut_from(canceller);
    }

    fn any_cut_from(start: fn(usize) -> KalmanCanceller) {
        let (reference, mics) = cut_scene();
        let (whole, whole_seen) = cut_run(start, &reference, &mics, &[reference.len()], u64::MAX);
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
                let (outs, seen) = cut_run(start, &reference, &mics, sizes, most);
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
        let (outs, seen) = feed(&mut stated(2), &reference, &mics);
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
        let (plain, plain_seen) = feed(&mut stated(1), &reference, &mics);

        let mut told = stated(1);
        let mut untouched = vec![vec![7.0f32; reference.len()]];
        assert!(lost_into(&mut told, &mut untouched).is_empty());
        assert!(untouched[0].iter().all(|x| *x == 7.0));
        assert_eq!(feed(&mut told, &reference, &mics), (plain, plain_seen));

        let half = 5000;
        let run = |times: usize| {
            let mut canceller = stated(1);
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

        let weights = complex_bits(&all_weights(&canceller));
        let variance = bits(&all_variance(&canceller));
        let waiting = Span::new(frames(12.0) as u64, at as u64).unwrap();
        assert_eq!(lost_into(&mut canceller, &mut outs), waiting);
        assert!(complex_bits(&all_weights(&canceller)) == weights);
        assert!(bits(&all_variance(&canceller)) == variance);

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

    #[test]
    fn max_partitions_is_the_most_a_canceller_is_built_with() {
        let with = |partitions| {
            KalmanCanceller::new(KalmanConfig {
                mics: 1,
                partitions,
                drift: 0.5,
            })
        };
        assert!(with(MAX_PARTITIONS).is_ok());
        assert_eq!(
            with(MAX_PARTITIONS + 1).err(),
            Some(KalmanError::PartitionsOutOfRange {
                partitions: MAX_PARTITIONS + 1
            })
        );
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
        let first = canceller.reference.cursor().end() as usize;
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
        assert!(canceller.fill() > 0);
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
        assert!(canceller.fill() > 0);
        assert!(all_weights(&canceller).iter().any(|w| *w != Complex::ZERO));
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
        let mut earlier = bytes.clone();
        earlier[..4].copy_from_slice(b"kal2");
        // The fill is the `u64` after the mark and the two counts; the cursor
        // (mark, end, anchor) follows it, then each microphone's waiting
        // frames, then the reference's bytes and each microphone's.
        let patched = |at: usize, value: &[u8]| {
            let mut patched = bytes.clone();
            patched[at..at + value.len()].copy_from_slice(value);
            patched
        };
        let whole_block = patched(20, &(BLOCK as u64).to_le_bytes());
        let end = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
        let parts_apart = patched(32, &(end + 1).to_le_bytes());
        let frame_nan = patched(41, &f32::NAN.to_le_bytes());
        let reference_at = 41 + 2 * running().fill() * 4;
        let reference_mark = u32::from_le_bytes(*b"ref1");
        let reference_wrong = patched(reference_at, &(reference_mark ^ 1).to_le_bytes());
        let mic_nan = patched(bytes.len() - 4, &f32::NAN.to_le_bytes());
        let cases: [(&[u8], Refused); 11] = [
            (
                &earlier,
                Refused::Mark {
                    expected: MARK,
                    found: u32::from_le_bytes(*b"kal2"),
                },
            ),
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
            (&frame_nan, Refused::Value { what: "fill" }),
            (
                &parts_apart,
                Refused::Value {
                    what: "kalman parts",
                },
            ),
            (
                &reference_wrong,
                Refused::Mark {
                    expected: reference_mark,
                    found: reference_mark ^ 1,
                },
            ),
            (&mic_nan, Refused::Value { what: "mic values" }),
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
        let next = canceller.reference.cursor().end();
        let waiting = Span::new(next - canceller.fill() as u64, next).unwrap();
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
        assert_eq!(canceller.reference.cursor().end(), 10 + BLOCK as u64);
    }

    /// A two-microphone canceller part way through a white scene, partial
    /// block included.
    fn running() -> KalmanCanceller {
        let mut canceller = stated(2);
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
        let next = canceller.reference.cursor().end();
        let block_start = next - canceller.fill() as u64;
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
            let mut viewed = false;
            assert_eq!(
                canceller.process(
                    &Planar::new(StreamKey(1), case.reference_first, &reference).unwrap(),
                    &Planar::new(MICS, case.mics_first, &mics).unwrap(),
                    Span::new(case.start, end).unwrap(),
                    &mut PlanarMut::new(case.out_first, &mut out_views).unwrap(),
                    &mut |_: Message<Observation>| called = true,
                    &mut |_: CancelledBlock<'_>| viewed = true,
                ),
                Err(error)
            );
            assert!(!called, "{error:?}: a message was emitted");
            assert!(!viewed, "{error:?}: a view was handed");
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
                &mut |_: CancelledBlock<'_>| panic!("a view was handed"),
            ),
            Ok(empty)
        );
        assert_runs_alike(&mut canceller, &mut control);
    }
}
