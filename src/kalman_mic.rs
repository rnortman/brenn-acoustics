//! The echo canceller for one microphone: the frequency-domain adaptive
//! Kalman filter on a partitioned-block (multidelay) filter, taking the
//! reference's spectra from a [`ReferenceBlock`].
//!
//! [`MicCanceller`] is a stage on the stage protocol, [`brenn_stage`]. For
//! each block of [`BLOCK`] frames it is handed the reference's spectra as a
//! [`ReferenceBlock`], from [`crate::reference_spectra::ReferenceSpectra`]
//! or built by its caller, reads that block of one channel of a
//! [`FrameSource`], and writes the channel with its estimate of the
//! reference's echo taken out to one channel of a [`FrameSink`]. Everything
//! its filter keeps is its own: its weights, their variance and its error's
//! power, so what it writes depends on its microphone and the reference and
//! on no other microphone. The canceller is the stage's state: the caller
//! creates it with [`MicCanceller::new`], owns it and passes it to every
//! call, and a clone is a snapshot that continues exactly as the original
//! would. Its working space, a [`Workspace`], is a resource passed beside it.
//!
//! # The recurrences
//!
//! Transforms are of `M = 2 BLOCK` points, keeping bins `0..=BLOCK`. For the
//! block `k` of a [`ReferenceBlock`] with spectra `R(k - p)` and powers
//! `S(k - p)`, `x` the microphone's frames of that block's span, and `P` the
//! partitions:
//!
//! ```text
//! Y      = sum_{p < P} W_p R(k - p)
//! e      = x - last BLOCK frames of IFFT Y                     the output
//! E      = FFT [0 ; e]
//! Psi    = |E|^2  where |E|^2 > Psi,  else  0.9 Psi + 0.1 |E|^2
//! unless the reference block is held, while measuring:
//!   v' = v(m, r)
//!   m += mean square of x;  r += mean square of the reference block;  n += 1
//!   v(m, r) = min(0.3 m / r, 1)          the starting variance; none where
//!                                        m = 0 or it is zero or subnormal
//!   v and no v':  Q_p = v                every p and bin
//!   v and v':     Q_p = (v / v') Q_p     every p and bin
//!   where n = N = max(32, 2 P):
//!     v:     measured at v; measures no more
//!     no v:  m, r, n = 0
//! D      = 1/2 sum_q Q_q S(k - q) + Psi + 1e-12
//! unless the reference block is held, or the canceller is measuring with no
//! starting variance:
//!   W_p += (Q_p / D) conj(R(k - p)) E                          every p
//!   partition (blocks mod P) of W: IFFT, frames BLOCK.. set to zero, FFT
//!   Q_p  = max(0, 1 - 1/2 (Q_p / D) S(k - p)) Q_p
//!   Q_p  = A^2 Q_p + (1 - A^2) |W_p|^2
//! blocks += 1                                                  mod 2^64
//! ```
//!
//! per bin, with `W`, `Q`, `Psi`, `m`, `r` and `n` starting at zero, and the
//! canceller measuring. `r` of zero gives the ceiling, 1. `A`
//! is the configuration's `drift`. The gain uses `Q` as it stood before the
//! block's update, after the measuring step; the drift of `Q` uses `W` after
//! the block's update and constraint.
//! Only one partition is constrained per block, in rotation by the count of
//! blocks, held ones included: the others carry a small part beyond `BLOCK`
//! taps until their turn. `S` is read from the view and not computed here.
//!
//! **The hold.** A block whose [`ReferenceBlock::held`] is true adapts
//! nothing: `W` and `Q` stay as they were. Its frames are still written, its
//! residual and echo power computed and handed, `Psi` updated and the count
//! advanced. A reference of zeros leaves `W` at zero and the output the
//! microphone exactly.
//!
//! **Near end.** The gain falls when the microphone's own error rises, so a
//! near-end talker or noise on the microphone slows its adaptation without a
//! separate detector. Sound on other microphones does not enter it.
//!
//! **A microphone that goes silent.** A microphone of zeros from the start
//! keeps its filter at zero and writes zeros. One that goes silent after its
//! filter converged, muted under playback, writes the echo estimate,
//! inverted, until its filter has unlearned the path: its output is louder
//! than its input for that time. On a block that is not held, an
//! `output_power` above `mic_power` is the sign.
//!
//! **Starting.** A canceller built by [`MicCanceller::new`] measures its
//! microphone against the reference while it adapts. On each block not
//! held, before the block's `D`, it adds the microphone's mean square to one
//! sum, `m`, and the reference's to another, `r`. The **level** is `m / r`,
//! the microphone's level against the reference: what the microphone heard
//! over what was played. The **starting variance** is 0.3 of the level, at
//! most the ceiling, 1; `r` of zero gives the ceiling. There is none where
//! `m` is zero or where it rounds to a zero or subnormal `f32`, and then the
//! canceller adapts nothing and writes the microphone as it read it. From
//! the first block that gives a starting variance it adapts: that block
//! sets every bin of `Q` to it, and each later block of the measure
//! multiplies `Q` by the new starting variance over the one before, so the
//! scale of `Q` follows the level as the measure of it grows, and what the
//! recurrences have done to `Q` since is kept. Held blocks are not measured
//! and adapt nothing. On the block that brings the count to
//! `N = max(32, 2 P)`, 0.512 s at 16 kHz for up to 16 partitions, the start
//! is made at the starting variance and nothing more is measured; a
//! microphone that gave only zeros over the stretch has nothing to measure,
//! and the measure starts again. [`MicCanceller::start`] says which it is
//! doing and the variance a measured start was made at. `N` is how long the
//! level is revised: twice the filter's length lets the echo of the first
//! reference measured arrive within the stretch, so an echo that arrives
//! after the first blocks, whose first levels are the room's over the
//! reference and low, carries `Q` up with the level when it arrives; 32
//! blocks lets a short filter measure half a second.
//!
//! The level is the energy of the path, with whatever else the microphone
//! heard added. The recurrences are the same when the microphone's samples
//! are scaled by `g` and `Q` by `g^2`; every level scales by `g^2` and every
//! ratio of two starting variances stands, so below the ceiling how a
//! microphone converges does not depend on how loud it hears the
//! loudspeaker. The factor 0.3 is a constant chosen by hand on recordings of
//! one device, a pod of four microphones in a room: between 0.2 and 0.5 the
//! canceller converged there as it did from a constant start of `1e-2`, and
//! at 1 and at 0.1 later. The crate's scenes do not tell those factors
//! apart. The crate's tests hold, on the white scene with noise 20 dB under
//! the echo: paths of a hundredth, a quarter, one and four times unit energy
//! each within 1.5 dB of their noise over [6, 8] s; a microphone and the
//! same microphone scaled by a quarter cancelled alike to 0.1 dB; and an
//! echo 2560 frames late, at a hundredth and at one times unit energy,
//! within 1.5 dB of its noise over [6, 8] s, its start within 3 dB of 0.3 of
//! the path's energy.
//!
//! The ceiling of 1 bounds a start measured on little echo, and binds where
//! the level is above about 3.3 times unit energy. The measure holds
//! everything the microphone heard: a near end in that half second raises
//! it, and a stretch with a quiet reference and a noisy microphone, or a
//! reference the microphone does not hear, reads as a loud path. The filter
//! then fits the room to the reference from the first block, and when
//! playback begins it writes a wrong echo estimate until it has relearned.
//! The tests hold that cost on a path of a hundredth of unit energy whose
//! start is measured on a reference 40 dB under what follows, a start at
//! least twenty-five times the path's energy: in the second after the rise
//! the output is no more than 20 dB over the microphone, and from two
//! seconds after it never over the microphone in a window of 1 s. A path
//! whose level is above the ceiling's starts at the ceiling and so
//! converges more slowly the louder it is. A caller that knows better
//! states the start with [`MicCanceller::set_filter`], a variance of the
//! order of the path's energy. Measured by hand, and held by no test: on
//! recordings of a four-microphone pod, two conditions, against a constant
//! start of `1e-2`, from a filter of zeros 243 and 207 of 274 one-second
//! intervals converged against 242 and 206, 0.1 and 0.3 of an interval
//! sooner on average, with at most 1.4 dB of depth lost in a play's first
//! second; from another play's filter 252 and 225 against 252 and 222, 0.0
//! and 0.2 sooner, with none lost.
//!
//! **Tracking.** At the tested setting a path replaced outright takes tens
//! of seconds to be followed again. A caller that knows the path moved sets
//! the filter it reads back with a larger variance.
//!
//! # Clocks
//!
//! The reference and the microphone are on one clock, in one epoch:
//! [`MicCanceller::process`] reads microphone frame `n` against the
//! reference block's frame `n`. It reads the reference block's span and not
//! its stream key, compares no stream, and does not check that the two share
//! a clock: that is its caller's to hold. A reference on another clock is
//! brought onto the microphone's clock by a stage that crosses clocks.
//!
//! The output is on the microphone's clock and epoch, at its indices, and
//! every message and view is stamped with the microphone source's stream and
//! the block's span. The canceller reads no rate: [`BLOCK`] and
//! `partitions * BLOCK` are frames, and "tens of seconds" and the tested
//! setting are at a nominal 16 kHz. A filter read in one epoch is a valid
//! prior in another: it is a function of the room and of the two streams
//! being on one clock, not of an index.
//!
//! **Blocks and timing.** Each call is one block, the span of the
//! [`ReferenceBlock`] it is handed, written in that call: the lag is 0.
//! Each block starts where the last ended, except the first after
//! construction or a discontinuity, which may start at any index. The
//! context, [`MicCanceller::timing`], is `partitions * BLOCK` frames of the
//! reference: the history the echo estimate reads, which the reference
//! block holds. The figure is for a canceller that already holds a filter:
//! the filter it has learned is state, and the time a filter of zeros takes
//! to converge is not context.
//!
//! **A caller that drives the blocks itself.** The canceller reads the whole
//! of a block's span of the microphone when it is handed the reference's
//! block, which completes only with the block's last reference frame. Its
//! caller holds the microphone's frames of a block back until then: in lines
//! of its own or in a retention ring.
//!
//! **Observations.** For each block, after its frames are written,
//! `process` emits one [`Message`] of a [`MicObservation`], stamped with the
//! microphone source's stream and the block's span: whether the block was
//! held, whether the canceller was starting, the microphone's mean square as
//! consumed and as written, and three figures of its own convergence (below).
//! `10 log10(mic_power / output_power)` is the block's cancellation depth.
//! `held` says the block's own reference was under the hold; it does not say
//! the block had no echo: for `P` blocks after playback stops the echo of
//! what was played is still in the microphone, is cancelled from the
//! history, and the depth of those blocks is real. `starting` says the
//! canceller, having taken the block, was measuring and held no starting
//! variance, held or not: a canceller just built on a held block, or one
//! whose microphone has given only zeros. It adapted nothing, its output is
//! its input, and a reader of the messages alone is told so and need not
//! infer it. Every other block says `starting` false, those of a canceller
//! measuring with a starting variance among them; whether that variance is
//! still being revised is [`MicCanceller::start`]'s to say.
//!
//! **What it says of its convergence.** Three figures on every block, from
//! the state the recurrences already walk, with no allocation:
//!
//! ```text
//! unlearned_power  = sum_k c_k (1/2 sum_q Q_q S(k - q)) / (M BLOCK)   Q before the block
//! weight_energy    = sum_p mean_k |W_p|^2                             after the block
//! weight_variance  = sum_p mean_k Q_p                                 after the block
//! ```
//!
//! with `c_k` 1 for bins 0 and `BLOCK` and 2 between, the means over the
//! `BLOCK + 1` bins. `unlearned_power` is the first term of `D`, the
//! canceller's estimate of the power its weights' error puts in the output,
//! summed as Parseval sums a real signal's, so that the same sum of `|E|^2`
//! is `output_power` to rounding. `unlearned_power / output_power` near 1
//! says the canceller takes what it wrote for echo it has yet to learn; far
//! below 1, for something else: noise, a near end, or nothing.
//! `weight_energy` is its estimate of the path's energy and
//! `weight_variance` of the error of those weights, in the same units, and
//! `weight_variance / weight_energy` is its own account of how wrong its
//! filter is against how large it is. All three scale with `g^2` when the
//! microphone is scaled by `g`, so every ratio between them and the two
//! powers stands at every level.
//!
//! They are the canceller's own estimates, what the recurrences believe,
//! and not a measurement of what it leaves: a filter that believes itself
//! right while wrong, a path that moved a moment ago before `Q` has grown
//! back, reads as converged by them.
//!
//! A near end lowers `unlearned_power / output_power`, as it lowers depth:
//! the output holds more than the canceller takes for unlearned echo. Of
//! `weight_variance` it does two things. While the filter is far from
//! converged, a near end raises `D`, lowers the gain and slows the
//! variance's fall. Once the filter has converged, `Q` stands where what the
//! update takes from it, `1/2 Q^2 S / D`, equals what the drift adds,
//! `(1 - A^2) |W_p|^2`; a near end raises `D`, the update takes less, the
//! drift adds what it added, and `Q` rises towards a higher balance while
//! the near end lasts, and falls back after it, not at once. Where `Q` is
//! far under `|W_p|^2` the balance is at `Q^2 = 2 (1 - A^2) |W_p|^2 D / S`,
//! so it rises by about half of `D`'s rise in dB, and `Q` climbs towards it
//! by no more than the drift's `(1 - A^2) |W_p|^2` a block. `weight_energy`
//! stays where it was. The crate's test holds, on its scene, a near end as
//! loud as the echo for four seconds on a filter that has converged: depth
//! falls by at least 2 dB, `unlearned_power / output_power` by at least
//! 2 dB, `weight_variance / weight_energy` rises by at least 1 and at most
//! 8 dB and by no more than half of depth's fall, and two seconds after the
//! near end ends it is within 2 dB of where it stood before. Of a longer or a
//! louder near end nothing has been measured. The recurrences bound the
//! balance, not the figure: the update's factor is at most 1, so a block
//! leaves `Q_p` no higher than the larger of what it was and `|W_p|^2`, and
//! no error power puts the balance above `|W_p|^2`, which is far above
//! where a converged filter's `Q` stands. Nothing keeps the rise under
//! depth's fall.
//!
//! On a block that says `starting` the three are zero and are no estimate.
//! On every other block they are as above, those of a canceller measuring
//! with a starting variance among them, `unlearned_power` from `Q` as the
//! measuring step left it: the first block that gives a starting variance
//! states a `weight_variance` and an `unlearned_power` above zero and,
//! having adapted, a `weight_energy` above zero. While the level is revised
//! `weight_variance` moves with it as well as with the recurrences: by a
//! large step when a late echo arrives, by little otherwise. A block after
//! which the filter is still zeros (a held block after a filter of zero
//! taps set with [`MicCanceller::set_filter`]) states a zero
//! `weight_energy` while `weight_variance` is not zero, and
//! `unlearned_power` is not zero where the reference history holds sound: a
//! filter known to be all error. A zero `weight_energy` is no estimate of
//! the path, never a filter without error, and no ratio is taken where
//! either of its terms is zero. On a held block of a canceller that is not
//! starting, `unlearned_power` is computed as on any other and the weights'
//! pair is as the last block left it.
//!
//! **Lost samples.** A discontinuity, frames the canceller will not be given
//! after the last block, a break or a new epoch, is told with one of two
//! operations. [`MicCanceller::flush`], where the reference had frames of a
//! partial block waiting and hands them as a [`ReferenceTail`]: the
//! microphone's frames of that span are cancelled with the weights as they
//! stand and written, with no adaptation, no observation and no view.
//! [`MicCanceller::lost`], where none waited. Both keep `W`, `Q`, `Psi`, the
//! count and the start, so a start being measured goes on measuring with
//! its level's sums and what it has learned, and the next block may start
//! at any index. The echo of what
//! was played before and during the loss is not cancelled after it, for as
//! long as the path.
//!
//! **A filter as a prior.** [`MicCanceller::set_filter`] starts the
//! canceller from a filter given as `partitions * BLOCK` taps, the path's
//! impulse response, with a `variance`: the variance of each bin's weight
//! error. It makes the start: nothing is measured after it. A small variance
//! trusts the filter, and a right filter cancels from the first blocks; a
//! wrong one set with a small variance stays wrong for a long time.
//! [`MicCanceller::read_filter`] reads the filter in the same form: the
//! constrained part of the weights, so that setting what was read is a start
//! from the same filter, not a bit-identical resume.
//!
//! **Saved state.** [`MicCanceller::save`] writes `W`, `Q`, `Psi`, the count
//! of blocks, the start and the cursor to bytes by the rules of
//! `brenn_stage::saved`, and [`MicCanceller::restore`] reads them into a
//! canceller of the same partitions, which then writes and says what the
//! saved one would have, handed the same blocks, to the bit; a canceller
//! saved while measuring its start goes on measuring, with its level's sums
//! and what it has learned.
//! [`MicCanceller::set`] builds a state of chosen contents and
//! [`MicCanceller::weights`], [`MicCanceller::variance`],
//! [`MicCanceller::error_power`], [`MicCanceller::blocks`] and
//! [`MicCanceller::start`] read it. The canceller holds no frames.
//!
//! **Delay.** The filter covers echoes delayed 0 to `partitions * BLOCK`
//! frames behind the reference. An echo that lags further is brought in by
//! delaying the reference by what [`crate::delay::reference_delay`]
//! measures; an echo that leads its reference by delaying the microphone.
//!
//! **Scale.** The canceller is meant for samples of full scale about 1. A
//! sample near `f32::MAX`, or taps or a variance of that order, can overflow
//! inside it, and the output is then not finite.
//!
//! # Departures from the protocol
//!
//! Two, beside `brenn_stage`'s conventions. The canceller reads and writes
//! one channel of a source and of a sink, named by [`MicFrames`] and
//! [`MicRoom`], so that a caller holding all its microphones in one source
//! hands that source to each microphone's canceller. And it takes its
//! working space, a [`Workspace`], as a resource beside its state: tables
//! and scratch, nothing that carries from one call to the next, so one
//! [`Workspace`] serves any number of cancellers in turn, and two cancellers
//! handed one compute what they would with one each.
//!
//! # Spectra
//!
//! For each block, after its frames are written and its observation
//! emitted, [`MicCanceller::process`] calls its `blocks` argument once with
//! a [`MicBlock`], lent from the working space for that call, in held blocks
//! as in others. It hands what the canceller computed, at no transform of
//! its own: [`MicBlock::residual`], `E`, the block transform of the block as
//! written by [`crate::spectrum`]'s definition; [`MicBlock::echo_power`],
//! `|Y|^2`; and [`MicBlock::held`]. Neither is saved: a restored canceller
//! hands what the saved one would have.
//!
//! # Memory and cost
//!
//! With `P` partitions, in bytes: the canceller's weights `8 * 257 * P`,
//! `Q` `4 * 257 * P` and `Psi` `4 * 257`; the working space's transform
//! twiddles and scratch `6 * 1024`, its line `4 * 256`, `D` `4 * 257`, the
//! gain `4 * 257 * P`, the residual `8 * 257` and the echo power `4 * 257`.
//! Everything is allocated at construction: no call allocates. Per block
//! that is not held, about `17 * 257 * P` real multiplies, `257 * P`
//! divides and four transforms of 512 points; per held block, the estimate,
//! `D` and the four transforms. On every block with a starting variance,
//! the blocks of a canceller measuring with one among them, the update of
//! `Q` also sums `W`'s and `Q`'s `257 * P` values for its observation.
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

use crate::fft::Fft;
use crate::reference_spectra::{BLOCK, ReferenceBlock, ReferenceTail};
use crate::spectrum::{Complex, Spectra, block_transform, put_complex};
use crate::stage_io::copy_from;
use brenn_stage::saved::{F32s, Put, Refused, Take};
use brenn_stage::{
    Cursor, FrameSink, FrameSource, Message, MessageSink, Span, SpanError, Timing, check_held,
    check_room, write,
};
use std::fmt;

/// [`MicCanceller`]'s mark in saved bytes.
const MARK: u32 = u32::from_le_bytes(*b"kmc2");
/// The saved bytes' tags of a [`Start`].
const START_MADE: u8 = 0;
const START_MEASURING: u8 = 1;
const START_MEASURED: u8 = 2;

/// The transform's length.
const M: usize = 2 * BLOCK;
/// The bins kept of a transform of real samples.
const BINS: usize = BLOCK + 1;
/// The smoothing of the error's power, `Psi`, while it falls.
const BETA: f32 = 0.9;
/// The largest variance a measured start makes: [`START_FACTOR`] times the
/// microphone's level against the reference is taken at no more than this.
const START_CEILING: f64 = 1.0;
/// The starting variance's part of the microphone's level against the
/// reference, chosen by hand on recordings of one device.
// TODO(canceller-start-calibrated-per-device)
const START_FACTOR: f64 = 0.3;
/// The fewest blocks not held a start is measured over.
const START_BLOCKS: u32 = 32;
/// Added to `D`, keeping it above zero.
const DELTA: f32 = 1e-12;
/// The most partitions: the most spectra a reference keeps.
pub(crate) const MAX_PARTITIONS: usize = crate::reference_spectra::MAX_HISTORY;

/// How a [`MicCanceller`] is built. There is no default; the setting the
/// crate's tests hold it at, for a nominal 16 kHz and samples of full scale
/// 1, is `partitions` 16 and `drift` 0.99999.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicConfig {
    /// Partitions of BLOCK taps each, 1..=64: the filter covers path delays
    /// of 0 to partitions * BLOCK frames of the shared clock.
    pub partitions: usize,
    /// A, the per-block factor of the path's random walk, within (0, 1): per
    /// block of [`BLOCK`] frames.
    pub drift: f32,
}

/// Why a [`MicCanceller`] or a [`Workspace`] refused its configuration or a
/// call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MicError {
    /// `partitions` is not within `1..=64`.
    PartitionsOutOfRange { partitions: usize },
    /// `drift` is not finite or not within `(0, 1)`.
    DriftOutOfRange,
    /// The microphone's channel is not below the source's channels.
    MicChannel { channel: usize, channels: usize },
    /// The output's channel is not below the sink's channels.
    OutputChannel { channel: usize, channels: usize },
    /// The reference's view holds fewer spectra than the partitions.
    History { history: usize, partitions: usize },
    /// The working space was built for fewer partitions than the canceller.
    Workspace { space: usize, partitions: usize },
    /// A block does not continue, the source does not hold it, or the output
    /// has no room for it: indices of the shared clock.
    Span(SpanError),
    /// A sample, a tap or a value is NaN or infinite.
    NonFinite,
    /// A filter's length is not `partitions * BLOCK`, a count of taps of one
    /// frame each.
    FilterLength { expected: usize, got: usize },
    /// A variance handed to [`MicCanceller::set_filter`] is not above zero,
    /// finite and normal.
    VarianceOutOfRange,
    /// A slice handed to [`MicCanceller::set`] is not of the length the
    /// partitions fix.
    Length { expected: usize, got: usize },
    /// A variance handed to [`MicCanceller::set`] is below zero.
    NegativeVariance,
    /// An error power handed to [`MicCanceller::set`] is below zero.
    NegativeErrorPower,
    /// A start handed to [`MicCanceller::set`] that no canceller holds: a
    /// [`Start::Measuring`] that counts as many blocks as the start is
    /// measured over, or more, or holds a sum that is not finite or is below
    /// zero, or whose sums give no starting variance and that comes with a
    /// weight or a variance that is not zero; or a [`Start::Measured`] whose
    /// variance is not normal, not above zero or above 1.
    Start,
}

impl fmt::Display for MicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MicError::PartitionsOutOfRange { partitions } => write!(
                f,
                "{partitions} partitions is not within 1 to {MAX_PARTITIONS}"
            ),
            MicError::DriftOutOfRange => {
                write!(f, "the drift is not finite and strictly between 0 and 1")
            }
            MicError::MicChannel { channel, channels } => write!(
                f,
                "microphone channel {channel} of a source of {channels} channels"
            ),
            MicError::OutputChannel { channel, channels } => write!(
                f,
                "output channel {channel} of a sink of {channels} channels"
            ),
            MicError::History {
                history,
                partitions,
            } => write!(
                f,
                "a reference of {history} spectra for a filter of {partitions} partitions"
            ),
            MicError::Workspace { space, partitions } => write!(
                f,
                "a working space of {space} partitions for a filter of {partitions}"
            ),
            MicError::Span(error) => error.fmt(f),
            MicError::NonFinite => write!(f, "a sample, a tap or a value is not finite"),
            MicError::FilterLength { expected, got } => {
                write!(f, "a filter of {got} taps where there are {expected}")
            }
            MicError::VarianceOutOfRange => {
                write!(f, "the variance is not above zero, finite and normal")
            }
            MicError::Length { expected, got } => {
                write!(f, "{got} values where there are {expected}")
            }
            MicError::NegativeVariance => write!(f, "a variance is below zero"),
            MicError::NegativeErrorPower => write!(f, "an error power is below zero"),
            MicError::Start => write!(
                f,
                "a start being measured counts too many blocks, holds a sum not finite or below zero, \
                 or gives no starting variance and comes with a weight or a variance not zero; \
                 or a measured start's variance is not normal, above zero and at most 1"
            ),
        }
    }
}

impl std::error::Error for MicError {}

impl From<SpanError> for MicError {
    fn from(error: SpanError) -> MicError {
        MicError::Span(error)
    }
}

/// One channel of a source of microphones: the channel a [`MicCanceller`]
/// reads. The source's frames are indices of the microphone's clock in one
/// epoch, which the reference shares.
pub struct MicFrames<'a, S: ?Sized> {
    /// The source, of any number of channels.
    pub source: &'a S,
    /// The channel read, below the source's channels.
    pub channel: usize,
}

/// One channel of a sink: the channel a [`MicCanceller`] writes, at the
/// microphone's own frame indices.
pub struct MicRoom<'a, K: ?Sized> {
    /// The sink, of any number of channels.
    pub sink: &'a mut K,
    /// The channel written, below the sink's channels.
    pub channel: usize,
}

/// Where a [`MicCanceller`] stands with its start, as the
/// [module documentation](self)'s **Starting** states it.
///
/// **Clocks.** The count is of blocks of [`BLOCK`] frames whose reference
/// was not held, on the clock the microphone and the reference share, across
/// discontinuities and epochs: a discontinuity keeps it. The sums are of
/// mean squares, which read no rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Start {
    /// The canceller is measuring its microphone against the reference:
    /// `blocks` blocks not held measured so far, below
    /// [`MicCanceller::start_blocks`], `mic` the sum of the microphone's mean
    /// squares over them and `reference` the sum of the reference's. Where
    /// the sums give a starting variance it adapts at it; where they give
    /// none it has adapted nothing.
    Measuring {
        blocks: u32,
        mic: f64,
        reference: f64,
    },
    /// The start was made by measuring, at `variance`: the starting variance
    /// on the block that brought the count to
    /// [`MicCanceller::start_blocks`], 0.3 of the microphone's level against
    /// the reference and at most the ceiling, 1. It is not the level. Above
    /// zero, normal, at most 1, and exactly 1 where the ceiling bound.
    Measured { variance: f32 },
    /// The start was stated, by [`MicCanceller::set_filter`] or
    /// [`MicCanceller::set`].
    Made,
}

impl Start {
    /// The start of a canceller just built: nothing measured.
    const NOTHING: Start = Start::Measuring {
        blocks: 0,
        mic: 0.0,
        reference: 0.0,
    };

    /// Whether this is a start a canceller measuring over `needed` blocks
    /// may hold, up to what it holds of `W` and `Q`: a count below `needed`
    /// and sums finite and not below zero; a measured variance normal, above
    /// zero and at most the ceiling.
    fn is_sound(self, needed: u32) -> bool {
        match self {
            Start::Measuring {
                blocks,
                mic,
                reference,
            } => {
                blocks < needed
                    && mic.is_finite()
                    && reference.is_finite()
                    && mic >= 0.0
                    && reference >= 0.0
            }
            Start::Measured { variance } => {
                variance.is_normal() && variance > 0.0 && f64::from(variance) <= START_CEILING
            }
            Start::Made => true,
        }
    }

    /// Whether this is a start being measured whose sums give no starting
    /// variance: a canceller holding it has adapted nothing.
    fn is_starting(self) -> bool {
        match self {
            Start::Measuring { mic, reference, .. } => starting_variance(mic, reference).is_none(),
            Start::Measured { .. } | Start::Made => false,
        }
    }
}

/// The starting variance sums `mic` and `reference` of mean squares give:
/// `min(0.3 mic / reference, 1)`, the ceiling where `reference` is zero;
/// none where `mic` is zero or the variance, rounded to `f32`, is zero or
/// subnormal.
fn starting_variance(mic: f64, reference: f64) -> Option<f32> {
    if mic <= 0.0 {
        return None;
    }
    let variance = if reference > 0.0 {
        (START_FACTOR * mic / reference).min(START_CEILING)
    } else {
        START_CEILING
    } as f32;
    variance.is_normal().then_some(variance)
}

/// What one block did, the body of a [`Message`] stamped with the
/// microphone source's stream and the block's span: frames of the
/// microphone's clock in one epoch, naming no epoch.
///
/// The last three fields are the canceller's own estimates, in the units of
/// the microphone's mean square, as the module documentation's **What it
/// says of its convergence** states; each is zero on a block that says
/// `starting`, and is then no estimate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MicObservation {
    /// The block's reference was under the hold: nothing adapted.
    pub held: bool,
    /// The canceller, having taken the block, was measuring its start and
    /// held no starting variance, held or not: a canceller just built on a
    /// held block, or one whose microphone has given only zeros. It adapted
    /// nothing, wrote the block as it read it and holds no estimate. False
    /// on every other block, those of a canceller measuring with a starting
    /// variance among them.
    pub starting: bool,
    /// The mean square of the microphone's block as consumed.
    pub mic_power: f32,
    /// The mean square of the microphone's block as written.
    pub output_power: f32,
    /// The power the canceller expects in this block's output from echo
    /// its filter has not learned, on the scale of `output_power`: the
    /// first term of `D`, from `Q` before the block.
    pub unlearned_power: f32,
    /// The sum over partitions of the mean over bins of `|W_p|^2` after the
    /// block: its estimate of the path's energy. Zero for a filter of zeros,
    /// which is no estimate of the path.
    pub weight_energy: f32,
    /// The same sum of `Q_p` after the block: its estimate of the error of
    /// those weights. A near end slows its fall while the filter is far
    /// from converged; once it has converged, a near end raises it while it
    /// lasts and it falls back after.
    pub weight_variance: f32,
}

/// What [`MicCanceller::process`] hands of one block besides its frames and
/// observation, lent from the [`Workspace`] for the length of one call of
/// its `blocks` argument: a reader keeps only what it copies.
///
/// **Clocks.** Everything describes the block of [`MicBlock::residual`]'s
/// span: frames of the microphone's clock in one epoch, stamped with the
/// microphone source's stream, as the block's output and observation are.
#[derive(Clone, Copy, Debug)]
pub struct MicBlock<'a> {
    residual: Spectra<'a>,
    echo_power: &'a [f32],
    held: bool,
}

impl<'a> MicBlock<'a> {
    /// `E`, the block transform, as `crate::spectrum` defines it, of the
    /// block as written: one channel, stamped with the microphone source's
    /// stream and the block's span. It holds whatever echo the canceller
    /// left.
    pub fn residual(&self) -> Spectra<'a> {
        self.residual
    }

    /// `|Y[k]|^2`, the power of the echo estimate per bin, `BLOCK + 1`
    /// values. All zeros while the weights are zero or the reference history
    /// is silent; not zero in a held block whose history still holds what
    /// was played.
    ///
    /// It is the spectrum of the filter's output over the previous block and
    /// this one, not the block transform of the echo taken out, and for
    /// steady playback about twice its power. A reader scales it by the part
    /// of the echo it takes the canceller to leave; a canceller that has not
    /// converged leaves more than a converged one.
    pub fn echo_power(&self) -> &'a [f32] {
        self.echo_power
    }

    /// The block's reference was under the hold, as
    /// [`MicObservation::held`].
    pub fn held(&self) -> bool {
        self.held
    }
}

/// The working space of [`MicCanceller`]s: the transform's tables and
/// scratch, the microphone's line, `D`, the gain and the view's residual and
/// echo power. Nothing in it carries from one call to the next, so it is not
/// state and is not saved; it serves any canceller of at most its
/// partitions, and any number of them in turn.
#[derive(Clone, Debug)]
pub struct Workspace {
    partitions: usize,
    fft: Fft,
    /// The transform's working space, `M` values.
    scratch: Vec<Complex>,
    /// The microphone's frames of the block, then its output.
    line: Vec<f32>,
    /// `D`.
    denominator: Vec<f32>,
    /// `Q_p / D`, partition by partition, `BINS` each: the block's gain.
    gain: Vec<f32>,
    /// `E` of the last block.
    residual: Vec<Complex>,
    /// `|Y|^2` of the last block.
    echo_power: Vec<f32>,
}

impl Workspace {
    /// A working space for cancellers of up to `partitions` partitions.
    /// Refuses `partitions` outside `1..=64`.
    pub fn new(partitions: usize) -> Result<Workspace, MicError> {
        check_partitions(partitions)?;
        Ok(Workspace {
            partitions,
            fft: Fft::new(M),
            scratch: vec![Complex::ZERO; M],
            line: vec![0.0; BLOCK],
            denominator: vec![0.0; BINS],
            gain: vec![0.0; partitions * BINS],
            residual: vec![Complex::ZERO; BINS],
            echo_power: vec![0.0; BINS],
        })
    }

    /// The most partitions of a canceller it serves.
    pub fn partitions(&self) -> usize {
        self.partitions
    }
}

fn check_partitions(partitions: usize) -> Result<(), MicError> {
    if !(1..=MAX_PARTITIONS).contains(&partitions) {
        return Err(MicError::PartitionsOutOfRange { partitions });
    }
    Ok(())
}

/// Refuses a tap of a filter that is not finite, as
/// [`MicCanceller::set_filter`] does.
pub(crate) fn check_finite_taps(taps: &[f32]) -> Result<(), MicError> {
    if !taps.iter().all(|x| x.is_finite()) {
        return Err(MicError::NonFinite);
    }
    Ok(())
}

/// Refuses a filter's variance that is not above zero, finite and normal, as
/// [`MicCanceller::set_filter`] does.
pub(crate) fn check_variance(variance: f32) -> Result<(), MicError> {
    if !(variance > 0.0 && variance.is_normal()) {
        return Err(MicError::VarianceOutOfRange);
    }
    Ok(())
}

/// The echo canceller for one microphone. The
/// [module documentation](self) gives the recurrences, the clocks and the
/// behaviour.
#[derive(Clone, Debug)]
pub struct MicCanceller {
    config: MicConfig,
    /// `A^2` and `1 - A^2`, rounded from `f64`.
    drift_squared: f32,
    drift_complement: f32,
    /// Where the last block ended, and whether one has been since
    /// construction or the last discontinuity.
    cursor: Cursor,
    /// Blocks processed, held ones included: the constraint's rotation.
    blocks: u64,
    /// `W`, partition by partition, `BINS` each.
    weights: Vec<Complex>,
    /// `Q`, partition by partition, `BINS` each.
    variance: Vec<f32>,
    /// `Psi`.
    error_power: Vec<f32>,
    /// The start: measuring, or made.
    start: Start,
    /// `sum_p mean_k |W_p|^2` and `sum_p mean_k Q_p` as `W` and `Q` stand.
    weight_sums: (f32, f32),
}

impl MicCanceller {
    /// A canceller with every weight zero, `Q` and `Psi` at zero, measuring
    /// its start. Refuses `partitions` outside `1..=64` and a `drift` that is
    /// not finite or not within `(0, 1)`.
    pub fn new(config: MicConfig) -> Result<MicCanceller, MicError> {
        check_partitions(config.partitions)?;
        if !(config.drift > 0.0 && config.drift < 1.0) {
            return Err(MicError::DriftOutOfRange);
        }
        let drift = f64::from(config.drift);
        let partitions = config.partitions;
        Ok(MicCanceller {
            config,
            drift_squared: (drift * drift) as f32,
            drift_complement: (1.0 - drift * drift) as f32,
            cursor: Cursor::new(),
            blocks: 0,
            weights: vec![Complex::ZERO; partitions * BINS],
            variance: vec![0.0; partitions * BINS],
            error_power: vec![0.0; BINS],
            start: Start::NOTHING,
            weight_sums: (0.0, 0.0),
        })
    }

    /// The configuration it was built with.
    pub fn config(&self) -> MicConfig {
        self.config
    }

    /// `N`, the blocks not held a start is measured over:
    /// `max(32, 2 * partitions)`, blocks of [`BLOCK`] frames of the clock the
    /// microphone and the reference share.
    pub fn start_blocks(&self) -> u32 {
        START_BLOCKS.max(2 * self.config.partitions as u32)
    }

    /// The start: [`Start::Measuring`] with what has been measured,
    /// [`Start::Measured`] with the variance a measured start was made at,
    /// or [`Start::Made`] for a start stated.
    pub fn start(&self) -> Start {
        self.start
    }

    /// Refuses `taps` of another length than `partitions * BLOCK`, as
    /// [`MicCanceller::read_filter`] and [`MicCanceller::set_filter`] do.
    pub(crate) fn check_taps(&self, taps: &[f32]) -> Result<(), MicError> {
        let expected = self.config.partitions * BLOCK;
        if taps.len() != expected {
            return Err(MicError::FilterLength {
                expected,
                got: taps.len(),
            });
        }
        Ok(())
    }

    /// The stage's lag, 0, and its context, `partitions * BLOCK` frames of
    /// the reference, as the [module documentation](self) states them.
    pub fn timing(&self) -> Timing {
        Timing {
            lag: 0,
            context: (self.config.partitions * BLOCK) as u64,
        }
    }

    /// Cancels the block of `reference`'s span: reads that span of `mic`'s
    /// channel, writes it with the echo estimate taken out to `out`'s
    /// channel at the same indices, emits one message stamped with
    /// `mic.source.stream()` and the block's span, then calls `blocks` once
    /// with the block's [`MicBlock`], lent for that call. A caller with no
    /// reader passes `&mut |_| {}`.
    ///
    /// The reference and the microphone are on one clock, in one epoch:
    /// microphone frame `n` is read against the reference block's frame `n`.
    /// The reference's stream is not read, and nothing checks that the two
    /// share a clock. The block holds no break and no lost frame of either;
    /// frames missing are stated with [`MicCanceller::flush`] or
    /// [`MicCanceller::lost`].
    ///
    /// Refuses, in this order and before anything changes (the canceller,
    /// `out`, `messages` and `blocks` are untouched): a channel not below the
    /// source's ([`MicError::MicChannel`]), a channel not below the sink's
    /// ([`MicError::OutputChannel`]), a reference of fewer spectra than the
    /// partitions ([`MicError::History`]), a working space built for fewer
    /// partitions ([`MicError::Workspace`]), a block that does not start
    /// where the last one ended, unless it is the first since construction
    /// or a discontinuity, a source that does not hold the block, a sink
    /// without room for it (each [`MicError::Span`]), and a sample of the
    /// block that is not finite ([`MicError::NonFinite`]).
    pub fn process<S, K>(
        &mut self,
        space: &mut Workspace,
        reference: ReferenceBlock<'_>,
        mic: MicFrames<'_, S>,
        out: MicRoom<'_, K>,
        messages: &mut impl MessageSink<Message<MicObservation>>,
        blocks: &mut impl FnMut(MicBlock<'_>),
    ) -> Result<(), MicError>
    where
        S: FrameSource<f32> + ?Sized,
        K: FrameSink<f32> + ?Sized,
    {
        let span = reference.span();
        self.check(space, reference.history(), span, &mic, &out)?;
        self.read(space, span, &mic)?;

        let held = reference.held();
        self.estimate(space, |p| reference.spectrum(p));
        let (mut mic_sum, mut out_sum) = (0.0f64, 0.0f64);
        for (x, y) in space.line.iter_mut().zip(&space.scratch[BLOCK..]) {
            let e = *x - y.re;
            mic_sum += f64::from(*x).powi(2);
            out_sum += f64::from(e).powi(2);
            *x = e;
        }
        block_transform(
            &space.fft,
            &mut space.scratch,
            &space.line,
            &mut space.residual,
        );
        let mic_power = mic_sum / BLOCK as f64;
        if !held && matches!(self.start, Start::Measuring { .. }) {
            self.measure(mic_power, f64::from(reference.mean_square()));
        }
        let starting = self.start.is_starting();
        let unlearned = self.update_error_power(space, &reference);
        if !held && !starting {
            let rotation = (self.blocks % self.config.partitions as u64) as usize;
            self.update_gain(space);
            self.update_weights(space, &reference);
            self.constrain(space, rotation);
            self.update_variance(space, &reference);
        }
        self.blocks = self.blocks.wrapping_add(1);
        self.cursor.advance(span);

        write(out.sink, out.channel, span.start(), &space.line);
        let (unlearned_power, weight_energy, weight_variance) = if starting {
            (0.0, 0.0, 0.0)
        } else {
            let (energy, variance) = self.weight_sums;
            (unlearned as f32, energy, variance)
        };
        let stream = mic.source.stream();
        messages.emit(Message {
            stream,
            span,
            body: MicObservation {
                held,
                starting,
                mic_power: mic_power as f32,
                output_power: (out_sum / BLOCK as f64) as f32,
                unlearned_power,
                weight_energy,
                weight_variance,
            },
        });
        let residual = Spectra::new(stream, span, 1, &space.residual)
            .expect("a block's spectra are of one channel and its bins");
        blocks(MicBlock {
            residual,
            echo_power: &space.echo_power,
            held,
        });
        Ok(())
    }

    /// The discontinuity where the reference had frames of a partial block
    /// waiting: cancels `tail`'s span of `mic`'s channel with the weights as
    /// they stand, the rest of the block's reference taken as zero, and
    /// writes it to `out`'s channel at its own indices. Adapts nothing,
    /// emits nothing and hands no view; keeps `W`, `Q`, `Psi`, the count and
    /// the start; the next block may start at any index. Refuses as
    /// [`MicCanceller::process`] does, of the tail's span, before anything
    /// changes.
    ///
    /// The tail's span is of the clock the microphone and the reference
    /// share, and continues the last block handed, unless none was since
    /// construction or a discontinuity.
    pub fn flush<S, K>(
        &mut self,
        space: &mut Workspace,
        tail: ReferenceTail<'_>,
        mic: MicFrames<'_, S>,
        out: MicRoom<'_, K>,
    ) -> Result<(), MicError>
    where
        S: FrameSource<f32> + ?Sized,
        K: FrameSink<f32> + ?Sized,
    {
        let span = tail.span();
        self.check(space, tail.history(), span, &mic, &out)?;
        self.read(space, span, &mic)?;
        self.estimate(space, |p| tail.spectrum(p));
        let len = span.len() as usize;
        let line = &mut space.line[..len];
        for (x, y) in line.iter_mut().zip(&space.scratch[BLOCK..]) {
            *x -= y.re;
        }
        write(out.sink, out.channel, span.start(), line);
        self.cursor.lost();
        Ok(())
    }

    /// The discontinuity where no reference frames waited: frames after the
    /// last block that the canceller will not be given, a break or a new
    /// epoch. Keeps `W`, `Q`, `Psi`, the count and the start; the next block
    /// may start at any index. Takes no index.
    pub fn lost(&mut self) {
        self.cursor.lost();
    }

    /// Writes the filter to `taps`, `partitions * BLOCK` of them, tap `t`
    /// standing for a delay of `t` frames of the clock the reference and the
    /// microphone share: per partition, the first `BLOCK` frames of the
    /// inverse transform of its weights. Refuses `taps` of another length
    /// ([`MicError::FilterLength`]). Changes nothing a later block reads.
    pub fn read_filter(&self, space: &mut Workspace, taps: &mut [f32]) -> Result<(), MicError> {
        self.check_taps(taps)?;
        let weights = self.weights.as_chunks::<BINS>().0;
        for (chunk, partition) in taps.as_chunks_mut::<BLOCK>().0.iter_mut().zip(weights) {
            hermitian(&mut space.scratch, partition);
            space.fft.inverse(&mut space.scratch);
            for (tap, value) in chunk.iter_mut().zip(&space.scratch) {
                *tap = value.re;
            }
        }
        Ok(())
    }

    /// Sets the filter from `taps`, `partitions * BLOCK` of them, and every
    /// bin of `Q` to `variance`, and makes the start: a canceller measuring
    /// its start stops and measures nothing after. `Psi`, the count and the
    /// cursor are kept; the filter takes effect from the next block. Refuses, in this order
    /// and before anything changes, `taps` of another length
    /// ([`MicError::FilterLength`]), a tap that is not finite
    /// ([`MicError::NonFinite`]) and a `variance` that is not above zero,
    /// finite and normal ([`MicError::VarianceOutOfRange`]).
    ///
    /// Tap `t` is a delay of `t` frames of the shared clock. A filter read in
    /// one epoch is a valid prior in another.
    pub fn set_filter(
        &mut self,
        space: &mut Workspace,
        taps: &[f32],
        variance: f32,
    ) -> Result<(), MicError> {
        self.check_taps(taps)?;
        check_finite_taps(taps)?;
        check_variance(variance)?;
        let weights = self.weights.as_chunks_mut::<BINS>().0;
        for (chunk, partition) in taps.as_chunks::<BLOCK>().0.iter().zip(weights) {
            for (value, tap) in space.scratch.iter_mut().zip(chunk) {
                *value = Complex::new(*tap, 0.0);
            }
            space.scratch[BLOCK..].fill(Complex::ZERO);
            space.fft.forward(&mut space.scratch);
            partition.copy_from_slice(&space.scratch[..BINS]);
        }
        self.variance.fill(variance);
        self.start = Start::Made;
        self.sum_weights();
        Ok(())
    }

    /// Sets the state to chosen contents, in the layout the accessors hand:
    /// `weights` and `variance`, `partitions * (BLOCK + 1)` values partition
    /// by partition; `error_power`, `BLOCK + 1`; the count of blocks; and the
    /// start. The cursor is kept. Refuses, in this order and before anything
    /// changes, a slice of another length ([`MicError::Length`]), a value not
    /// finite ([`MicError::NonFinite`]), a variance below zero
    /// ([`MicError::NegativeVariance`]), an error power below zero
    /// ([`MicError::NegativeErrorPower`]) and a start no canceller holds
    /// ([`MicError::Start`]): a [`Start::Measuring`] whose count is not below
    /// [`MicCanceller::start_blocks`] or whose sums are not finite or are
    /// below zero; one whose sums give no starting variance and that comes
    /// with a weight or a variance that is not zero, which a canceller
    /// measuring without a starting variance never holds; and a
    /// [`Start::Measured`] whose variance is not normal, not above zero or
    /// above 1. A variance of zero is taken: it is a state the recurrences
    /// reach.
    pub fn set(
        &mut self,
        weights: &[Complex],
        variance: &[f32],
        error_power: &[f32],
        blocks: u64,
        start: Start,
    ) -> Result<(), MicError> {
        for (expected, got) in [
            (self.weights.len(), weights.len()),
            (self.variance.len(), variance.len()),
            (BINS, error_power.len()),
        ] {
            if expected != got {
                return Err(MicError::Length { expected, got });
            }
        }
        if !(weights.iter().all(|w| w.is_finite())
            && variance.iter().all(|q| q.is_finite())
            && error_power.iter().all(|e| e.is_finite()))
        {
            return Err(MicError::NonFinite);
        }
        if variance.iter().any(|q| *q < 0.0) {
            return Err(MicError::NegativeVariance);
        }
        if error_power.iter().any(|e| *e < 0.0) {
            return Err(MicError::NegativeErrorPower);
        }
        if !start.is_sound(self.start_blocks())
            || (start.is_starting()
                && !(weights.iter().all(|w| *w == Complex::ZERO)
                    && variance.iter().all(|q| *q == 0.0)))
        {
            return Err(MicError::Start);
        }
        self.weights.copy_from_slice(weights);
        self.variance.copy_from_slice(variance);
        self.error_power.copy_from_slice(error_power);
        self.blocks = blocks;
        self.start = start;
        self.sum_weights();
        Ok(())
    }

    /// `W`, `partitions * (BLOCK + 1)` values, partition by partition.
    pub fn weights(&self) -> &[Complex] {
        &self.weights
    }

    /// `Q`, `partitions * (BLOCK + 1)` values, partition by partition.
    pub fn variance(&self) -> &[f32] {
        &self.variance
    }

    /// `Psi`, `BLOCK + 1` values.
    pub fn error_power(&self) -> &[f32] {
        &self.error_power
    }

    /// The count of blocks: those processed, held ones included, added to the
    /// count last set or restored (zero at construction), modulo `2^64`. The
    /// constraint's rotation is this count modulo the partitions.
    pub fn blocks(&self) -> u64 {
        self.blocks
    }

    /// Saves the canceller, as `brenn_stage::saved` states: its mark,
    /// `kmc2`; the partitions, for the check; the cursor; the count of
    /// blocks; the start; `W`, `Q` and `Psi`. The configuration's drift is
    /// not saved. Allocates nothing where `put`'s vector has room.
    ///
    /// The cursor's end is an index of the microphone's clock in the epoch
    /// it was counting in; the bytes name no stream and no epoch.
    pub fn save(&self, put: &mut Put<'_>) {
        put.mark(MARK);
        put.usize(self.config.partitions);
        self.cursor.save(put);
        put.u64(self.blocks);
        match self.start {
            Start::Measuring {
                blocks,
                mic,
                reference,
            } => {
                put.u8(START_MEASURING);
                put.u32(blocks);
                put.f64(mic);
                put.f64(reference);
            }
            Start::Measured { variance } => {
                put.u8(START_MEASURED);
                put.f32(variance);
            }
            Start::Made => put.u8(START_MADE),
        }
        put_complex(put, &self.weights);
        put.f32s(&self.variance);
        put.f32s(&self.error_power);
    }

    /// Restores a canceller [`MicCanceller::save`] saved into this one, of
    /// the same partitions, which then continues exactly as the saved one
    /// would and saves to the same bytes. Refuses, changing nothing: another
    /// mark ([`Refused::Mark`]), bytes that end early ([`Refused::Short`]),
    /// and as [`Refused::Value`] other partitions (`"mic partitions"`), a
    /// start [`MicCanceller::set`] refuses (`"mic start"`; a start being
    /// measured whose sums give no starting variance, over a weight or a
    /// variance not zero, is refused after the values are read) and a value
    /// not finite, or a variance or an error
    /// power below zero (`"mic values"`).
    /// Bytes saved under the earlier mark `kmc1` are refused by their mark.
    /// Allocates nothing.
    ///
    /// The blocks handed next continue the saved one on the shared clock in
    /// the saved epoch, or a discontinuity is stated first.
    pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused> {
        let mut ahead = take.clone();
        let saved = read(self.config.partitions, self.start_blocks(), &mut ahead)?;
        *take = ahead;
        self.cursor = saved.cursor;
        self.blocks = saved.blocks;
        self.start = saved.start;
        let mut parts = saved.weights.iter();
        for value in &mut self.weights {
            let re = parts.next().expect("a real part for each value");
            let im = parts.next().expect("an imaginary part for each value");
            *value = Complex::new(re, im);
        }
        saved.variance.copy_to(&mut self.variance);
        saved.error_power.copy_to(&mut self.error_power);
        self.sum_weights();
        Ok(())
    }

    /// Reads past a canceller [`MicCanceller::save`] saved, refusing what
    /// [`MicCanceller::restore`] refuses and changing nothing; returns the
    /// saved cursor.
    pub(crate) fn check_saved(&self, take: &mut Take<'_>) -> Result<Cursor, Refused> {
        read(self.config.partitions, self.start_blocks(), take).map(|saved| saved.cursor)
    }

    /// Adds a block not held to the start being measured, `mic` the
    /// microphone's mean square and `reference` the reference's, before the
    /// block's `D` is computed. Where the sums now give a starting variance
    /// and gave none before, every bin of `Q` is set to it; where they gave
    /// one before, `Q` is multiplied by the new over the old. On the block
    /// that brings the count to [`MicCanceller::start_blocks`] the start is
    /// [`Start::Measured`] at the starting variance, or, where there is none,
    /// the measure starts again. Where the sums give none `W` and `Q` are
    /// zero.
    fn measure(&mut self, mic: f64, reference: f64) {
        let needed = self.start_blocks();
        let Start::Measuring {
            blocks,
            mic: mic_sum,
            reference: reference_sum,
        } = &mut self.start
        else {
            return;
        };
        let before = starting_variance(*mic_sum, *reference_sum);
        *blocks += 1;
        *mic_sum += mic;
        *reference_sum += reference;
        let after = starting_variance(*mic_sum, *reference_sum);
        let done = *blocks >= needed;
        match (before, after) {
            (None, Some(variance)) => self.variance.fill(variance),
            (Some(old), Some(new)) => {
                let scale = new / old;
                for q in &mut self.variance {
                    *q *= scale;
                }
            }
            // The sums gave a variance and give none: a reference sum grown
            // so far over the microphone's that the variance underflows.
            (Some(_), None) => {
                self.weights.fill(Complex::ZERO);
                self.variance.fill(0.0);
                self.sum_weights();
            }
            (None, None) => {}
        }
        if done {
            self.start = after.map_or(Start::NOTHING, |variance| Start::Measured { variance });
        }
    }

    /// The refusals [`MicCanceller::process`] and [`MicCanceller::flush`]
    /// share, up to the samples' values.
    fn check<S, K>(
        &self,
        space: &Workspace,
        history: usize,
        span: Span,
        mic: &MicFrames<'_, S>,
        out: &MicRoom<'_, K>,
    ) -> Result<(), MicError>
    where
        S: FrameSource<f32> + ?Sized,
        K: FrameSink<f32> + ?Sized,
    {
        let partitions = self.config.partitions;
        if mic.channel >= mic.source.channels() {
            return Err(MicError::MicChannel {
                channel: mic.channel,
                channels: mic.source.channels(),
            });
        }
        if out.channel >= out.sink.channels() {
            return Err(MicError::OutputChannel {
                channel: out.channel,
                channels: out.sink.channels(),
            });
        }
        if history < partitions {
            return Err(MicError::History {
                history,
                partitions,
            });
        }
        if space.partitions < partitions {
            return Err(MicError::Workspace {
                space: space.partitions,
                partitions,
            });
        }
        self.cursor.check(span)?;
        check_held(mic.source, span)?;
        check_room(out.sink, span)?;
        Ok(())
    }

    /// Copies `span` of the microphone into the working space's line and
    /// refuses a sample that is not finite. Changes no state.
    fn read<S: FrameSource<f32> + ?Sized>(
        &self,
        space: &mut Workspace,
        span: Span,
        mic: &MicFrames<'_, S>,
    ) -> Result<(), MicError> {
        let line = &mut space.line[..span.len() as usize];
        copy_from(mic.source, mic.channel, span, line);
        if !line.iter().all(|x| x.is_finite()) {
            return Err(MicError::NonFinite);
        }
        Ok(())
    }

    /// Leaves the echo estimate from the spectra `spectrum(p)` in
    /// `scratch[BLOCK..]`, as the real parts, and `|Y|^2` in `echo_power`.
    fn estimate<'r>(&self, space: &mut Workspace, spectrum: impl Fn(usize) -> &'r [Complex]) {
        let scratch = &mut space.scratch;
        scratch[..BINS].fill(Complex::ZERO);
        for (p, weights) in self.weights.as_chunks::<BINS>().0.iter().enumerate() {
            for ((sum, w), r) in scratch.iter_mut().zip(weights).zip(spectrum(p)) {
                *sum = sum.add(w.mul(*r));
            }
        }
        for (p, y) in space.echo_power.iter_mut().zip(&scratch[..BINS]) {
            *p = y.norm_sqr();
        }
        mirror(scratch);
        space.fft.inverse(scratch);
    }

    /// Sets the weights' pair from `W` and `Q` as they stand, walking both;
    /// [`MicCanceller::update_variance`] keeps it on an adapting block.
    fn sum_weights(&mut self) {
        let energy: f64 = self.weights.iter().map(|w| f64::from(w.norm_sqr())).sum();
        let variance: f64 = self.variance.iter().map(|q| f64::from(*q)).sum();
        self.weight_sums = per_bin(energy, variance);
    }

    /// `Psi` from the block's `E`, then `D`. Returns the power of the first
    /// term of `D` as the output's: `sum_k c_k (1/2 sum_q Q_q S(k - q)) / (M
    /// BLOCK)`, `c_k` 1 for bins 0 and `BLOCK` and 2 between, as Parseval
    /// sums a real signal's.
    fn update_error_power(&mut self, space: &mut Workspace, reference: &ReferenceBlock<'_>) -> f64 {
        for (psi, e) in self.error_power.iter_mut().zip(&space.residual) {
            let power = e.norm_sqr();
            *psi = if power > *psi {
                power
            } else {
                BETA * *psi + (1.0 - BETA) * power
            };
        }
        let denominator = &mut space.denominator;
        denominator.fill(0.0);
        for (q, variance) in self.variance.as_chunks::<BINS>().0.iter().enumerate() {
            for ((d, v), s) in denominator.iter_mut().zip(variance).zip(reference.power(q)) {
                *d += v * s;
            }
        }
        let mut unlearned = 0.0f64;
        for (k, (d, psi)) in denominator.iter_mut().zip(&self.error_power).enumerate() {
            let term = 0.5 * *d;
            let weight = if k == 0 || k == BLOCK { 1.0 } else { 2.0 };
            unlearned += weight * f64::from(term);
            *d = term + psi + DELTA;
        }
        unlearned / (M * BLOCK) as f64
    }

    /// The gain `Q_p / D` for every partition, from `Q` as it stands before
    /// the block's update.
    fn update_gain(&self, space: &mut Workspace) {
        let gains = space.gain.as_chunks_mut::<BINS>().0;
        for (gain, variance) in gains.iter_mut().zip(self.variance.as_chunks::<BINS>().0) {
            for ((k, q), d) in gain.iter_mut().zip(variance).zip(&space.denominator) {
                *k = q / d;
            }
        }
    }

    /// `W_p += (Q_p / D) conj(R(k - p)) E` for every partition.
    fn update_weights(&mut self, space: &Workspace, reference: &ReferenceBlock<'_>) {
        let gains = space.gain.as_chunks::<BINS>().0;
        let partitions = self.weights.as_chunks_mut::<BINS>().0;
        for (p, (weights, gain)) in partitions.iter_mut().zip(gains).enumerate() {
            let spectrum = reference.spectrum(p);
            for b in 0..BINS {
                let step = spectrum[b].conj().mul(space.residual[b]).scale(gain[b]);
                weights[b] = weights[b].add(step);
            }
        }
    }

    /// Constrains partition `p` to `BLOCK` taps.
    fn constrain(&mut self, space: &mut Workspace, p: usize) {
        let at = p * BINS;
        let scratch = &mut space.scratch;
        hermitian(scratch, &self.weights[at..at + BINS]);
        space.fft.inverse(scratch);
        for value in &mut scratch[..BLOCK] {
            *value = Complex::new(value.re, 0.0);
        }
        scratch[BLOCK..].fill(Complex::ZERO);
        space.fft.forward(scratch);
        self.weights[at..at + BINS].copy_from_slice(&scratch[..BINS]);
    }

    /// `Q`'s update from the block, then its drift towards the weights; sets
    /// the weights' pair from the same walk.
    fn update_variance(&mut self, space: &Workspace, reference: &ReferenceBlock<'_>) {
        let (a2, complement) = (self.drift_squared, self.drift_complement);
        let gains = space.gain.as_chunks::<BINS>().0;
        let weights = self.weights.as_chunks::<BINS>().0;
        let variances = self.variance.as_chunks_mut::<BINS>().0;
        let (mut energy_sum, mut variance_sum) = (0.0f64, 0.0f64);
        for (p, ((variance, weights), gain)) in
            variances.iter_mut().zip(weights).zip(gains).enumerate()
        {
            let power = reference.power(p);
            for b in 0..BINS {
                let q = variance[b];
                // At most 1 in exact arithmetic; rounding can carry it a few
                // units above.
                let factor = (1.0 - 0.5 * gain[b] * power[b]).max(0.0);
                let energy = weights[b].norm_sqr();
                let next = a2 * (factor * q) + complement * energy;
                variance[b] = next;
                energy_sum += f64::from(energy);
                variance_sum += f64::from(next);
            }
        }
        self.weight_sums = per_bin(energy_sum, variance_sum);
    }
}

/// Sums over every partition's bins, as `f32` means over the `BLOCK + 1`
/// bins of each partition, summed over the partitions.
fn per_bin(energy: f64, variance: f64) -> (f32, f32) {
    (
        (energy / BINS as f64) as f32,
        (variance / BINS as f64) as f32,
    )
}

/// A saved [`MicCanceller`], read and checked, not yet copied.
struct Saved<'a> {
    cursor: Cursor,
    blocks: u64,
    start: Start,
    weights: F32s<'a>,
    variance: F32s<'a>,
    error_power: F32s<'a>,
}

/// Reads a canceller of `partitions`, measuring its start over
/// `start_blocks`, that [`MicCanceller::save`] saved.
fn read<'a>(
    partitions: usize,
    start_blocks: u32,
    take: &mut Take<'a>,
) -> Result<Saved<'a>, Refused> {
    take.mark(MARK)?;
    if take.usize("mic partitions")? != partitions {
        return Err(Refused::Value {
            what: "mic partitions",
        });
    }
    let mut cursor = Cursor::new();
    cursor.restore(take)?;
    let blocks = take.u64()?;
    let start = match take.u8()? {
        START_MEASURING => Start::Measuring {
            blocks: take.u32()?,
            mic: take.f64()?,
            reference: take.f64()?,
        },
        START_MEASURED => Start::Measured {
            variance: take.f32()?,
        },
        START_MADE => Start::Made,
        _ => return Err(Refused::Value { what: "mic start" }),
    };
    if !start.is_sound(start_blocks) {
        return Err(Refused::Value { what: "mic start" });
    }
    let weights = take.f32s(2 * partitions * BINS)?;
    let variance = take.f32s(partitions * BINS)?;
    let error_power = take.f32s(BINS)?;
    if !(weights.iter().all(f32::is_finite)
        && variance.iter().all(|q| q.is_finite() && q >= 0.0)
        && error_power.iter().all(|e| e.is_finite() && e >= 0.0))
    {
        return Err(Refused::Value { what: "mic values" });
    }
    if start.is_starting()
        && !(weights.iter().all(|w| w == 0.0) && variance.iter().all(|q| q == 0.0))
    {
        return Err(Refused::Value { what: "mic start" });
    }
    Ok(Saved {
        cursor,
        blocks,
        start,
        weights,
        variance,
        error_power,
    })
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
    use crate::reference_spectra::{ReferenceSpectra, bin_powers};
    use crate::test_signals::{
        FS, REFERENCE_POWER, amplified, bits, complex_bits, convolve, frames, gain_db, low_passed,
        mean_square, noise_below, out_span, over_noise, power_db, reference_transform, room,
        scene_len, sum, white, white_scene,
    };
    use brenn_stage::{Planar, PlanarMut, StreamKey};
    use std::cell::RefCell;
    use std::collections::VecDeque;

    const PARTITIONS: usize = 16;
    const TAPS: usize = PARTITIONS * BLOCK;
    /// The stream the tests' microphones are of.
    const MICS: StreamKey = StreamKey(7);
    /// The stream the tests' reference is of.
    const REFERENCE: StreamKey = StreamKey(1);

    fn config(partitions: usize) -> MicConfig {
        MicConfig {
            partitions,
            drift: 0.99999,
        }
    }

    /// A block's observation and view, as bits.
    #[derive(Clone, Debug, PartialEq)]
    struct Seen {
        span: Span,
        held: bool,
        starting: bool,
        mic_power: u32,
        output_power: u32,
        /// `unlearned_power`, `weight_energy` and `weight_variance`.
        figures: [u32; 3],
        viewed: bool,
        residual: Vec<(u32, u32)>,
        echo_power: Vec<u32>,
    }

    /// A canceller's `W`, `Q` and `Psi` as bits, its count of blocks and its
    /// start.
    type State = (Vec<(u32, u32)>, Vec<u32>, Vec<u32>, u64, Start);

    /// The canceller's state, as bits.
    fn state(canceller: &MicCanceller) -> State {
        (
            complex_bits(canceller.weights()),
            bits(canceller.variance()),
            bits(canceller.error_power()),
            canceller.blocks(),
            canceller.start(),
        )
    }

    fn saved(canceller: &MicCanceller) -> Vec<u8> {
        let mut bytes = Vec::new();
        canceller.save(&mut Put::new(&mut bytes));
        bytes
    }

    /// Calls `process` with one block, recording its observation and view in
    /// `seen` and checking that the frames, the message and the view come
    /// in that order, stamped as the module states.
    #[allow(clippy::too_many_arguments)]
    fn process_into<S, K>(
        canceller: &mut MicCanceller,
        space: &mut Workspace,
        reference: ReferenceBlock<'_>,
        source: &S,
        sink: &mut K,
        channel: usize,
        seen: &mut Vec<Seen>,
    ) -> Result<(), MicError>
    where
        S: FrameSource<f32> + ?Sized,
        K: FrameSink<f32> + ?Sized,
    {
        let span = reference.span();
        let cell: RefCell<Option<Seen>> = RefCell::new(None);
        canceller.process(
            space,
            reference,
            MicFrames { source, channel },
            MicRoom { sink, channel },
            &mut |m: Message<MicObservation>| {
                assert_eq!((m.stream, m.span), (MICS, span));
                assert!(cell.borrow().is_none(), "two messages of one block");
                *cell.borrow_mut() = Some(Seen {
                    span,
                    held: m.body.held,
                    starting: m.body.starting,
                    mic_power: m.body.mic_power.to_bits(),
                    output_power: m.body.output_power.to_bits(),
                    figures: [
                        m.body.unlearned_power.to_bits(),
                        m.body.weight_energy.to_bits(),
                        m.body.weight_variance.to_bits(),
                    ],
                    viewed: false,
                    residual: Vec::new(),
                    echo_power: Vec::new(),
                });
            },
            &mut |view: MicBlock<'_>| {
                let mut s = cell.borrow_mut();
                let s = s.as_mut().expect("a view after its message");
                assert!(!s.viewed, "two views of one block");
                let residual = view.residual();
                assert_eq!((residual.stream(), residual.span()), (MICS, span));
                assert_eq!((residual.channels(), residual.bins()), (1, BINS));
                assert_eq!(view.held(), s.held);
                s.residual = complex_bits(residual.channel(0));
                s.echo_power = bits(view.echo_power());
                s.viewed = true;
            },
        )?;
        let s = cell.into_inner().expect("a message for the block");
        assert!(s.viewed, "a block without its view");
        seen.push(s);
        Ok(())
    }

    /// A canceller, its working space and the reference stage that drives
    /// it.
    #[derive(Clone)]
    struct Rig {
        canceller: MicCanceller,
        space: Workspace,
        stage: ReferenceSpectra,
    }

    /// A canceller of zeros with its start stated: no taps and every bin of
    /// `Q` at `1e-2`, adapting from its first block.
    fn stated(partitions: usize) -> MicCanceller {
        let mut canceller = MicCanceller::new(config(partitions)).unwrap();
        canceller
            .set_filter(
                &mut Workspace::new(partitions).unwrap(),
                &vec![0.0; partitions * BLOCK],
                1e-2,
            )
            .unwrap();
        canceller
    }

    impl Rig {
        fn new(partitions: usize) -> Rig {
            Rig {
                canceller: MicCanceller::new(config(partitions)).unwrap(),
                space: Workspace::new(partitions).unwrap(),
                stage: ReferenceSpectra::new(partitions).unwrap(),
            }
        }

        /// A rig whose canceller's start is stated, as [`stated`].
        fn stated(partitions: usize) -> Rig {
            Rig {
                canceller: stated(partitions),
                ..Rig::new(partitions)
            }
        }

        /// Consumes frames `range` of `reference` and of channel `channel`
        /// of `mics`, each holding frames from 0 on, writing to the same
        /// channel of `outs` at the same indices.
        fn run(
            &mut self,
            reference: &[f32],
            mics: &[&[f32]],
            channel: usize,
            range: std::ops::Range<usize>,
            outs: &mut [Vec<f32>],
            seen: &mut Vec<Seen>,
        ) {
            let refs = [reference];
            let reference = Planar::new(REFERENCE, 0, &refs).unwrap();
            let source = Planar::new(MICS, 0, mics).unwrap();
            let mut out_views: Vec<&mut [f32]> = outs.iter_mut().map(|o| &mut o[..]).collect();
            let mut sink = PlanarMut::new(0, &mut out_views).unwrap();
            let Rig {
                canceller,
                space,
                stage,
            } = self;
            let span = Span::new(range.start as u64, range.end as u64).unwrap();
            stage
                .process(&reference, span, &mut |block| {
                    process_into(canceller, space, block, &source, &mut sink, channel, seen)
                        .unwrap();
                })
                .unwrap();
        }

        /// States a discontinuity to the stage and the canceller, flushing
        /// a tail into `outs` where one waited.
        fn lost(&mut self, mics: &[&[f32]], channel: usize, outs: &mut [Vec<f32>]) {
            let source = Planar::new(MICS, 0, mics).unwrap();
            let mut out_views: Vec<&mut [f32]> = outs.iter_mut().map(|o| &mut o[..]).collect();
            let mut sink = PlanarMut::new(0, &mut out_views).unwrap();
            let Rig {
                canceller,
                space,
                stage,
            } = self;
            let mut flushed = false;
            stage.lost(&mut |tail| {
                let (source, sink) = (&source, &mut sink);
                canceller
                    .flush(
                        space,
                        tail,
                        MicFrames { source, channel },
                        MicRoom { sink, channel },
                    )
                    .unwrap();
                flushed = true;
            });
            if !flushed {
                canceller.lost();
            }
        }
    }

    /// The output and observations of a canceller of `PARTITIONS` over the
    /// whole of `reference` and `mic`.
    fn feed(rig: &mut Rig, reference: &[f32], mic: &[f32]) -> (Vec<f32>, Vec<Seen>) {
        let mut outs = vec![vec![0.0; mic.len()]];
        let mut seen = Vec::new();
        rig.run(reference, &[mic], 0, 0..mic.len(), &mut outs, &mut seen);
        (outs.remove(0), seen)
    }

    #[test]
    fn white_reference_converges_and_its_filter_is_the_path() {
        let (reference, mic, noise) = white_scene(12.0, 1);
        let mut rig = Rig::new(PARTITIONS);
        let (out, seen) = feed(&mut rig, &reference, &mic);
        assert_eq!(seen.len(), mic.len() / BLOCK);
        let early = over_noise(&out, &noise, 0.0, 0.5, 0);
        assert!(early >= 15.0, "over [0, 0.5] {early} dB over the noise");
        let late = over_noise(&out, &noise, 10.0, 12.0, 0);
        assert!(late <= 1.5, "over [10, 12] {late} dB over the noise");

        let mut taps = vec![0.0; TAPS];
        rig.canceller
            .read_filter(&mut rig.space, &mut taps)
            .unwrap();
        let mut path = room(200.0, 2);
        path.resize(TAPS, 0.0);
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
    fn speech_like_reference_converges() {
        let reference = low_passed(scene_len(16.0), REFERENCE_POWER, 3);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 15.0, 4);
        let (out, _) = feed(&mut Rig::new(PARTITIONS), &reference, &sum(&echo, &noise));
        let early = over_noise(&out, &noise, 0.0, 0.5, 0);
        assert!(early >= 10.0, "over [0, 0.5] {early} dB over the noise");
        let late = over_noise(&out, &noise, 13.0, 16.0, 0);
        assert!(late <= 1.5, "over [13, 16] {late} dB over the noise");
    }

    #[test]
    fn a_near_end_as_loud_as_the_echo_passes() {
        let len = scene_len(22.0);
        let reference = white(len, REFERENCE_POWER, 5);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 20.0, 6);
        let mut near = white(len, mean_square(&echo), 7);
        near[..frames(14.0)].fill(0.0);
        near[frames(18.0)..].fill(0.0);
        let mic = sum(&sum(&echo, &noise), &near);
        let (out, _) = feed(&mut Rig::new(PARTITIONS), &reference, &mic);

        let span = |s: &[f32], start: f64, end: f64| s[frames(start)..frames(end)].to_vec();
        let gain = gain_db(out_span(&out, 14.0, 18.0, 0), &span(&near, 14.0, 18.0));
        assert!(gain.abs() <= 0.1, "near end's gain {gain} dB");
        for (start, end) in [(17.0, 18.0), (18.0, 19.0)] {
            let left: Vec<f32> = out_span(&out, start, end, 0)
                .iter()
                .zip(&near[frames(start)..frames(end)])
                .map(|(o, n)| o - n)
                .collect();
            let over = power_db(&left) - power_db(&noise[frames(start)..frames(end)]);
            assert!(
                over <= 1.5,
                "near end taken off, over [{start}, {end}] {over} dB over the noise"
            );
        }
    }

    #[test]
    fn the_hold_keeps_the_filter_and_moves_the_error_power() {
        let mut reference = white(scene_len(16.0), REFERENCE_POWER, 15);
        let (silence, resume) = (frames(12.0), frames(14.0));
        reference[silence..resume].fill(0.0);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 20.0, 16);
        let mic = sum(&echo, &noise);
        let mut rig = Rig::new(PARTITIONS);
        let mut outs = vec![vec![0.0; mic.len()]];
        let mut seen = Vec::new();
        rig.run(
            &reference,
            &[&mic],
            0,
            0..silence + BLOCK,
            &mut outs,
            &mut seen,
        );
        let (weights, variance, error_power, blocks, _) = state(&rig.canceller);
        rig.run(
            &reference,
            &[&mic],
            0,
            silence + BLOCK..resume,
            &mut outs,
            &mut seen,
        );
        let after = state(&rig.canceller);
        assert!(after.0 == weights && after.1 == variance);
        assert_ne!(after.2, error_power);
        assert_eq!(after.3, blocks + ((resume - silence) / BLOCK - 1) as u64);
        rig.run(
            &reference,
            &[&mic],
            0,
            resume..mic.len(),
            &mut outs,
            &mut seen,
        );
        assert!(seen[silence / BLOCK..resume / BLOCK].iter().all(|s| s.held));
        let level = over_noise(&outs[0], &noise, 14.0, 15.0, 0);
        assert!(level <= 1.5, "over [14, 15] {level} dB over the noise");
    }

    /// The reference's history as a test keeps it, newest first.
    struct History {
        previous: Vec<f32>,
        spectra: VecDeque<Vec<Complex>>,
    }

    impl History {
        fn new(history: usize) -> History {
            History {
                previous: vec![0.0; BLOCK],
                spectra: vec![vec![Complex::ZERO; BINS]; history].into(),
            }
        }

        /// Pushes the transform of `[previous ; frames]`, and returns the
        /// spectra newest first.
        fn push(&mut self, frames: &[f32]) -> Vec<Complex> {
            self.spectra.pop_back();
            self.spectra
                .push_front(reference_transform(&self.previous, frames));
            self.spectra.iter().flatten().copied().collect()
        }
    }

    #[test]
    fn views_built_from_parts_drive_it_as_the_stage_does() {
        let partitions = 4;
        let len = 20 * BLOCK + 100;
        let reference = white(len, REFERENCE_POWER, 21);
        let echo = convolve(&reference, &room(100.0, 3));
        let mic = sum(&echo, &noise_below(&echo, 20.0, 22));

        let mut rig = Rig::stated(partitions);
        let mut want = vec![vec![7.0; len]];
        let mut want_seen = Vec::new();
        rig.run(&reference, &[&mic], 0, 0..len, &mut want, &mut want_seen);
        rig.lost(&[&mic], 0, &mut want);

        let mut canceller = stated(partitions);
        let mut space = Workspace::new(partitions).unwrap();
        let mut history = History::new(partitions);
        let mics = [mic.as_slice()];
        let source = Planar::new(MICS, 0, &mics).unwrap();
        let mut got = [vec![7.0; len]];
        let mut views: Vec<&mut [f32]> = got.iter_mut().map(|o| &mut o[..]).collect();
        let mut sink = PlanarMut::new(0, &mut views).unwrap();
        let mut seen = Vec::new();
        let mut powers = vec![0.0; partitions * BINS];
        for (k, frames) in reference.as_chunks::<BLOCK>().0.iter().enumerate() {
            let spectra = history.push(frames);
            history.previous.copy_from_slice(frames);
            bin_powers(&spectra, &mut powers);
            let energy: f32 = frames.iter().map(|r| r * r).sum();
            let span = Span::from_len((k * BLOCK) as u64, BLOCK as u64).unwrap();
            let held = energy < BLOCK as f32 * 1e-10;
            let block = ReferenceBlock::new(
                REFERENCE,
                span,
                held,
                energy / BLOCK as f32,
                &spectra,
                &powers,
            )
            .unwrap();
            process_into(
                &mut canceller,
                &mut space,
                block,
                &source,
                &mut sink,
                0,
                &mut seen,
            )
            .unwrap();
        }
        let waiting = &reference[20 * BLOCK..];
        let spectra = history.push(waiting);
        let span = Span::new((20 * BLOCK) as u64, len as u64).unwrap();
        let tail = ReferenceTail::new(REFERENCE, span, &spectra).unwrap();
        canceller
            .flush(
                &mut space,
                tail,
                MicFrames {
                    source: &source,
                    channel: 0,
                },
                MicRoom {
                    sink: &mut sink,
                    channel: 0,
                },
            )
            .unwrap();
        assert_eq!(seen, want_seen);
        assert_eq!(bits(&got[0]), bits(&want[0]));
        assert_eq!(state(&canceller), state(&rig.canceller));
    }

    #[test]
    fn a_chosen_history_and_filter_give_the_estimate_worked_by_hand() {
        let (bin, w) = (5, Complex::new(0.3, -0.2));
        let mut canceller = MicCanceller::new(config(2)).unwrap();
        let mut weights = vec![Complex::ZERO; 2 * BINS];
        weights[bin] = w;
        let variance = vec![1e-2; 2 * BINS];
        canceller
            .set(&weights, &variance, &[0.0; BINS], 0, Start::Made)
            .unwrap();
        let mut spectra = vec![Complex::ZERO; 2 * BINS];
        spectra[bin] = Complex::new(1.0, 0.0);
        let mut powers = vec![0.0; 2 * BINS];
        bin_powers(&spectra, &mut powers);
        let span = Span::from_len(1000, BLOCK as u64).unwrap();
        let block = ReferenceBlock::new(REFERENCE, span, true, 0.0, &spectra, &powers).unwrap();
        let zeros = [0.0f32; 2000];
        let mics = [&zeros[..]];
        let mut out = [vec![0.0f32; 2000]];
        let mut views: Vec<&mut [f32]> = out.iter_mut().map(|o| &mut o[..]).collect();
        let mut seen = Vec::new();
        let mut space = Workspace::new(2).unwrap();
        process_into(
            &mut canceller,
            &mut space,
            block,
            &Planar::new(MICS, 0, &mics).unwrap(),
            &mut PlanarMut::new(0, &mut views).unwrap(),
            0,
            &mut seen,
        )
        .unwrap();
        let written = &out[0][1000..1000 + BLOCK];
        for (n, got) in written.iter().enumerate() {
            let theta = 2.0 * std::f64::consts::PI * (bin * (BLOCK + n)) as f64 / M as f64;
            let want =
                -(2.0 / M as f64) * (f64::from(w.re) * theta.cos() - f64::from(w.im) * theta.sin());
            assert!(
                (f64::from(*got) - want).abs() <= 1e-6,
                "frame {n}: {got} against {want}"
            );
        }
        let mut echo = vec![0u32; BINS];
        echo[bin] = w.norm_sqr().to_bits();
        assert_eq!(seen[0].echo_power, echo);
        let mut residual = vec![Complex::ZERO; BINS];
        block_transform(
            &Fft::new(M),
            &mut vec![Complex::ZERO; M],
            written,
            &mut residual,
        );
        assert_eq!(seen[0].residual, complex_bits(&residual));
        assert!(seen[0].held);
        assert_eq!(complex_bits(canceller.weights()), complex_bits(&weights));
        assert_eq!(bits(canceller.variance()), bits(&variance));
        assert_eq!(canceller.blocks(), 1);
    }

    #[test]
    fn a_view_said_held_over_a_loud_reference_holds() {
        let partitions = 4;
        let reference = white(21 * BLOCK, REFERENCE_POWER, 23);
        let mic = convolve(&reference, &room(100.0, 3));
        let mut rig = Rig::stated(partitions);
        let mut outs = vec![vec![0.0; mic.len()]];
        let mut seen = Vec::new();
        rig.run(&reference, &[&mic], 0, 0..20 * BLOCK, &mut outs, &mut seen);
        let before = state(&rig.canceller);

        let refs = [reference.as_slice()];
        let mics = [mic.as_slice()];
        let source = Planar::new(MICS, 0, &mics).unwrap();
        let mut views: Vec<&mut [f32]> = outs.iter_mut().map(|o| &mut o[..]).collect();
        let mut sink = PlanarMut::new(0, &mut views).unwrap();
        let Rig {
            canceller,
            space,
            stage,
        } = &mut rig;
        let span = Span::from_len((20 * BLOCK) as u64, BLOCK as u64).unwrap();
        stage
            .process(
                &Planar::new(REFERENCE, 0, &refs).unwrap(),
                span,
                &mut |view| {
                    assert!(!view.held());
                    let spectra: Vec<Complex> = (0..view.history())
                        .flat_map(|p| view.spectrum(p).iter().copied())
                        .collect();
                    let powers: Vec<f32> = (0..view.history())
                        .flat_map(|p| view.power(p).iter().copied())
                        .collect();
                    let said = ReferenceBlock::new(
                        view.stream(),
                        view.span(),
                        true,
                        view.mean_square(),
                        &spectra,
                        &powers,
                    )
                    .unwrap();
                    process_into(canceller, space, said, &source, &mut sink, 0, &mut seen).unwrap();
                },
            )
            .unwrap();
        let after = state(&rig.canceller);
        assert!(after.0 == before.0 && after.1 == before.1);
        assert_ne!(after.2, before.2);
        assert_eq!(after.3, before.3 + 1);
        assert!(seen.last().unwrap().held);
    }

    #[test]
    fn two_cancellers_sharing_a_workspace_write_what_each_writes_alone() {
        let partitions = 4;
        let len = 30 * BLOCK;
        let reference = white(len, REFERENCE_POWER, 24);
        let mics: Vec<Vec<f32>> = [room(100.0, 3), room(150.0, 5)]
            .iter()
            .enumerate()
            .map(|(m, path)| {
                let echo = convolve(&reference, path);
                sum(&echo, &noise_below(&echo, 20.0, 25 + m as u64))
            })
            .collect();
        let mic_views: Vec<&[f32]> = mics.iter().map(|m| m.as_slice()).collect();

        let mut alone_outs = vec![vec![0.0; len]; 2];
        let mut alone_seen = vec![Vec::new(), Vec::new()];
        for (c, seen) in alone_seen.iter_mut().enumerate() {
            Rig::stated(partitions).run(&reference, &mic_views, c, 0..len, &mut alone_outs, seen);
        }

        let mut stage = ReferenceSpectra::new(partitions).unwrap();
        let mut space = Workspace::new(partitions).unwrap();
        let mut cancellers = [stated(partitions), stated(partitions)];
        let refs = [reference.as_slice()];
        let source = Planar::new(MICS, 0, &mic_views).unwrap();
        let mut outs = vec![vec![0.0; len]; 2];
        let mut views: Vec<&mut [f32]> = outs.iter_mut().map(|o| &mut o[..]).collect();
        let mut sink = PlanarMut::new(0, &mut views).unwrap();
        let mut seen = vec![Vec::new(), Vec::new()];
        let span = Span::from_len(0, len as u64).unwrap();
        stage
            .process(
                &Planar::new(REFERENCE, 0, &refs).unwrap(),
                span,
                &mut |block| {
                    for (c, canceller) in cancellers.iter_mut().enumerate() {
                        process_into(
                            canceller,
                            &mut space,
                            block,
                            &source,
                            &mut sink,
                            c,
                            &mut seen[c],
                        )
                        .unwrap();
                    }
                },
            )
            .unwrap();
        assert_eq!(seen, alone_seen);
        for c in 0..2 {
            assert_eq!(bits(&outs[c]), bits(&alone_outs[c]), "microphone {c}");
        }
    }

    #[test]
    fn flush_cancels_the_tail_with_the_weights_as_they_stand() {
        let partitions = 4;
        let len = 10 * BLOCK + 100;
        let reference = white(len, REFERENCE_POWER, 26);
        let echo = convolve(&reference, &room(100.0, 3));
        let mic = sum(&echo, &noise_below(&echo, 20.0, 27));
        let mut rig = Rig::stated(partitions);
        let mut outs = vec![vec![7.0; len]];
        let mut seen = Vec::new();
        rig.run(&reference, &[&mic], 0, 0..len, &mut outs, &mut seen);
        let before = rig.canceller.clone();

        let mics = [mic.as_slice()];
        let source = Planar::new(MICS, 0, &mics).unwrap();
        let mut views: Vec<&mut [f32]> = outs.iter_mut().map(|o| &mut o[..]).collect();
        let mut sink = PlanarMut::new(0, &mut views).unwrap();
        let mut tail_spectra = Vec::new();
        let Rig {
            canceller,
            space,
            stage,
        } = &mut rig;
        stage.lost(&mut |tail| {
            assert_eq!(
                tail.span(),
                Span::new((10 * BLOCK) as u64, len as u64).unwrap()
            );
            tail_spectra = (0..tail.history())
                .flat_map(|p| tail.spectrum(p).iter().copied())
                .collect();
            canceller
                .flush(
                    space,
                    tail,
                    MicFrames {
                        source: &source,
                        channel: 0,
                    },
                    MicRoom {
                        sink: &mut sink,
                        channel: 0,
                    },
                )
                .unwrap();
        });
        assert_eq!(state(&rig.canceller), state(&before));
        assert_eq!(seen.len(), 10);

        // The block the tail would be with the rest of its reference zero
        // and its microphone zero after the waiting frames, written by the
        // canceller as it stood: its first frames are the flush's.
        let mut padded = mic[10 * BLOCK..].to_vec();
        padded.resize(BLOCK, 0.0);
        let padded_mics = [padded.as_slice()];
        let mut powers = vec![0.0; tail_spectra.len()];
        bin_powers(&tail_spectra, &mut powers);
        let span = Span::from_len((10 * BLOCK) as u64, BLOCK as u64).unwrap();
        let block =
            ReferenceBlock::new(REFERENCE, span, true, 0.0, &tail_spectra, &powers).unwrap();
        let mut whole = [vec![0.0; BLOCK]];
        let mut whole_views: Vec<&mut [f32]> = whole.iter_mut().map(|o| &mut o[..]).collect();
        let mut check = before.clone();
        process_into(
            &mut check,
            &mut Workspace::new(partitions).unwrap(),
            block,
            &Planar::new(MICS, (10 * BLOCK) as u64, &padded_mics).unwrap(),
            &mut PlanarMut::new((10 * BLOCK) as u64, &mut whole_views).unwrap(),
            0,
            &mut Vec::new(),
        )
        .unwrap();
        assert_eq!(bits(&outs[0][10 * BLOCK..]), bits(&whole[0][..100]));

        // After the discontinuity the next block may start lower.
        rig.run(&reference, &[&mic], 0, 0..BLOCK, &mut outs, &mut seen);
        assert_eq!(seen.len(), 11);
        assert_eq!(rig.canceller.blocks(), before.blocks() + 1);
        // And after `lost`, anywhere.
        rig.stage.lost(&mut |_| panic!("no frames wait"));
        rig.canceller.lost();
        rig.run(
            &reference,
            &[&mic],
            0,
            5 * BLOCK..6 * BLOCK,
            &mut outs,
            &mut seen,
        );
        assert_eq!(seen.len(), 12);
    }

    #[test]
    fn refusals_come_in_order_and_change_nothing() {
        let partitions = 2;
        let len = 4 * BLOCK;
        let reference = white(len, REFERENCE_POWER, 28);
        let mic = convolve(&reference, &room(100.0, 3));
        let mut rig = Rig::stated(partitions);
        let mut outs = vec![vec![0.0; len]];
        let mut seen = Vec::new();
        rig.run(&reference, &[&mic], 0, 0..BLOCK, &mut outs, &mut seen);
        let Rig {
            mut canceller,
            space: mut wide,
            ..
        } = rig;
        let bytes = saved(&canceller);
        let mut narrow = Workspace::new(1).unwrap();

        let spectra = vec![Complex::new(0.1, 0.0); partitions * BINS];
        let mut powers = vec![0.0; partitions * BINS];
        bin_powers(&spectra, &mut powers);
        let at = |start: usize, history: usize| {
            ReferenceBlock::new(
                REFERENCE,
                Span::from_len(start as u64, BLOCK as u64).unwrap(),
                false,
                0.01,
                &spectra[..history * BINS],
                &powers[..history * BINS],
            )
            .unwrap()
        };
        let mut bad = mic.clone();
        bad[300] = f32::NAN;
        let two = [mic.as_slice(), mic.as_slice()];
        let two_bad = [mic.as_slice(), bad.as_slice()];
        let late: Vec<&[f32]> = two.iter().map(|m| &m[300..]).collect();

        // Every refusal, then each fault mended in the order refused.
        struct Case<'s> {
            channel: usize,
            out_channel: usize,
            block: ReferenceBlock<'s>,
            narrow: bool,
            source: Planar<'s, f32>,
            out_first: u64,
        }
        let mut case = Case {
            channel: 2,
            out_channel: 3,
            block: at(2 * BLOCK, 1),
            narrow: true,
            source: Planar::new(MICS, 300, &late).unwrap(),
            out_first: 300,
        };
        let mut attempt = |case: &Case<'_>, canceller: &mut MicCanceller| {
            let mut out = [vec![9.0f32; len]];
            let result = {
                let mut views: Vec<&mut [f32]> = out.iter_mut().map(|o| &mut o[..]).collect();
                let mut sink = PlanarMut::new(case.out_first, &mut views).unwrap();
                let space = if case.narrow { &mut narrow } else { &mut wide };
                let events = std::cell::Cell::new(0);
                let result = canceller.process(
                    space,
                    case.block,
                    MicFrames {
                        source: &case.source,
                        channel: case.channel,
                    },
                    MicRoom {
                        sink: &mut sink,
                        channel: case.out_channel,
                    },
                    &mut |_| events.set(events.get() + 1),
                    &mut |_| events.set(events.get() + 1),
                );
                if result.is_err() {
                    assert_eq!(events.get(), 0);
                }
                result
            };
            if result.is_err() {
                assert!(out[0].iter().all(|x| *x == 9.0));
                assert_eq!(saved(canceller), bytes);
            }
            result
        };
        let span = |result: Result<(), MicError>| matches!(result, Err(MicError::Span(_)));
        assert_eq!(
            attempt(&case, &mut canceller),
            Err(MicError::MicChannel {
                channel: 2,
                channels: 2
            })
        );
        case.channel = 1;
        assert_eq!(
            attempt(&case, &mut canceller),
            Err(MicError::OutputChannel {
                channel: 3,
                channels: 1
            })
        );
        case.out_channel = 0;
        assert_eq!(
            attempt(&case, &mut canceller),
            Err(MicError::History {
                history: 1,
                partitions: 2
            })
        );
        case.block = at(2 * BLOCK, 2);
        assert_eq!(
            attempt(&case, &mut canceller),
            Err(MicError::Workspace {
                space: 1,
                partitions: 2
            })
        );
        case.narrow = false;
        assert!(span(attempt(&case, &mut canceller)), "a block that skips");
        case.block = at(BLOCK, 2);
        assert!(span(attempt(&case, &mut canceller)), "a source without it");
        case.source = Planar::new(MICS, 0, &two_bad).unwrap();
        assert!(span(attempt(&case, &mut canceller)), "a sink without room");
        case.out_first = 0;
        assert_eq!(attempt(&case, &mut canceller), Err(MicError::NonFinite));
        case.source = Planar::new(MICS, 0, &two).unwrap();
        assert_eq!(attempt(&case, &mut canceller), Ok(()));
        assert_eq!(canceller.blocks(), 2);
    }

    #[test]
    fn a_filter_set_is_a_start_and_both_refuse_as_stated() {
        let mut path = room(200.0, 2);
        path.resize(TAPS, 0.0);
        let mut rig = Rig::new(PARTITIONS);
        rig.canceller
            .set_filter(&mut rig.space, &path, 1e-4)
            .unwrap();
        assert!(rig.canceller.variance().iter().all(|q| *q == 1e-4));
        let mut read = vec![0.0; TAPS];
        rig.canceller
            .read_filter(&mut rig.space, &mut read)
            .unwrap();
        for (t, (got, want)) in read.iter().zip(&path).enumerate() {
            assert!((got - want).abs() <= 1e-5, "tap {t}: {got} against {want}");
        }

        let (reference, mic, noise) = white_scene(2.0, 30);
        let (started, _) = feed(&mut rig, &reference, &mic);
        let level = over_noise(&started, &noise, 0.0, 0.25, 0);
        assert!(level <= 1.5, "started: {level} dB over the noise");
        let (fresh, _) = feed(&mut Rig::new(PARTITIONS), &reference, &mic);
        let level = over_noise(&fresh, &noise, 0.0, 0.25, 0);
        assert!(level >= 15.0, "fresh: {level} dB over the noise");

        let Rig {
            mut canceller,
            mut space,
            ..
        } = rig;
        let bytes = saved(&canceller);
        let short = MicError::FilterLength {
            expected: TAPS,
            got: TAPS - 1,
        };
        assert_eq!(
            canceller.read_filter(&mut space, &mut read[1..]),
            Err(short)
        );
        assert_eq!(
            canceller.set_filter(&mut space, &path[1..], 1e-3),
            Err(short)
        );
        let mut wrong = path.clone();
        wrong[3] = f32::INFINITY;
        assert_eq!(
            canceller.set_filter(&mut space, &wrong, 1e-3),
            Err(MicError::NonFinite)
        );
        for variance in [0.0, -1e-3, f32::NAN, f32::INFINITY, 1e-40] {
            assert_eq!(
                canceller.set_filter(&mut space, &path, variance),
                Err(MicError::VarianceOutOfRange),
                "variance {variance}"
            );
        }
        assert_eq!(saved(&canceller), bytes);
    }

    /// A rig of four partitions run over the first ten blocks of `reference`
    /// and `mic`.
    fn trained(reference: &[f32], mic: &[f32]) -> Rig {
        let mut rig = Rig::stated(4);
        let mut outs = vec![vec![0.0; mic.len()]];
        rig.run(
            reference,
            &[mic],
            0,
            0..10 * BLOCK,
            &mut outs,
            &mut Vec::new(),
        );
        rig
    }

    /// The rest of `reference` and `mic` from block ten, through `rig`.
    fn rest(rig: &mut Rig, reference: &[f32], mic: &[f32]) -> (Vec<u32>, Vec<Seen>) {
        let mut outs = vec![vec![0.0; mic.len()]];
        let mut seen = Vec::new();
        rig.run(
            reference,
            &[mic],
            0,
            10 * BLOCK..mic.len(),
            &mut outs,
            &mut seen,
        );
        (bits(&outs[0][10 * BLOCK..]), seen)
    }

    #[test]
    fn a_clone_and_a_restored_canceller_continue_as_the_original() {
        let reference = white(20 * BLOCK, REFERENCE_POWER, 31);
        let echo = convolve(&reference, &room(100.0, 3));
        let mic = sum(&echo, &noise_below(&echo, 20.0, 32));
        let mut rig = trained(&reference, &mic);
        let mut copy = rig.clone();
        let bytes = saved(&rig.canceller);
        let mut restored = Rig::new(4);
        restored.stage = rig.stage.clone();
        let mut take = Take::new(&bytes);
        restored.canceller.restore(&mut take).unwrap();
        take.finish().unwrap();
        assert_eq!(saved(&restored.canceller), bytes);

        let want = rest(&mut rig, &reference, &mic);
        assert_eq!(rest(&mut copy, &reference, &mic), want);
        assert_eq!(rest(&mut restored, &reference, &mic), want);

        // Refusals change nothing.
        let mut target = MicCanceller::new(config(4)).unwrap();
        let untouched = saved(&target);
        let refuse = |bytes: &[u8], target: &mut MicCanceller| {
            let refused = target.restore(&mut Take::new(bytes)).unwrap_err();
            assert_eq!(saved(target), untouched);
            refused
        };
        let mut marked = bytes.clone();
        marked[0] ^= 1;
        assert!(matches!(refuse(&marked, &mut target), Refused::Mark { .. }));
        let mut earlier = bytes.clone();
        earlier[..4].copy_from_slice(b"kmc1");
        assert!(matches!(
            refuse(&earlier, &mut target),
            Refused::Mark { .. }
        ));
        assert!(matches!(
            refuse(&bytes[..bytes.len() - 1], &mut target),
            Refused::Short { .. }
        ));
        let end = bytes.len() - 4;
        for (value, what) in [(f32::NAN, "mic values"), (-1.0, "mic values")] {
            let mut wrong = bytes.clone();
            wrong[end..].copy_from_slice(&value.to_le_bytes());
            assert_eq!(refuse(&wrong, &mut target), Refused::Value { what });
        }
        let mut other = MicCanceller::new(config(3)).unwrap();
        assert_eq!(
            other.restore(&mut Take::new(&bytes)),
            Err(Refused::Value {
                what: "mic partitions"
            })
        );
    }

    #[test]
    fn a_cut_taken_while_starting_continues_as_the_original() {
        let reference = white(60 * BLOCK, REFERENCE_POWER, 37);
        let echo = convolve(&reference, &room(100.0, 3));
        let mic = sum(&echo, &noise_below(&echo, 20.0, 38));
        let mut rig = Rig::new(4);
        let mut outs = vec![vec![0.0; mic.len()]];
        rig.run(
            &reference,
            &[&mic],
            0,
            0..10 * BLOCK,
            &mut outs,
            &mut Vec::new(),
        );
        assert!(matches!(
            rig.canceller.start(),
            Start::Measuring { blocks: 10, .. }
        ));
        // Measuring, it has learned: the cut holds weights and a variance.
        assert!(rig.canceller.weights().iter().any(|w| *w != Complex::ZERO));
        assert!(rig.canceller.variance().iter().all(|q| *q > 0.0));
        let mut copy = rig.clone();
        let bytes = saved(&rig.canceller);
        let mut restored = Rig::new(4);
        restored.stage = rig.stage.clone();
        let mut take = Take::new(&bytes);
        restored.canceller.restore(&mut take).unwrap();
        take.finish().unwrap();
        assert_eq!(state(&restored.canceller), state(&rig.canceller));
        assert_eq!(saved(&restored.canceller), bytes);

        let want = rest(&mut rig, &reference, &mic);
        assert!(matches!(rig.canceller.start(), Start::Measured { .. }));
        assert_eq!(rest(&mut copy, &reference, &mic), want);
        assert_eq!(rest(&mut restored, &reference, &mic), want);
        assert_eq!(state(&copy.canceller), state(&rig.canceller));
        assert_eq!(state(&restored.canceller), state(&rig.canceller));

        // A cut taken after the start reads back measured, at its variance.
        let after = saved(&rig.canceller);
        let mut target = MicCanceller::new(config(4)).unwrap();
        target.restore(&mut Take::new(&after)).unwrap();
        assert_eq!(target.start(), rig.canceller.start());
        assert_eq!(state(&target), state(&rig.canceller));

        // A start refused in the bytes: its count is the measuring flag's
        // next four bytes, after the mark, the partitions, the cursor and
        // the count of blocks.
        let mut target = MicCanceller::new(config(4)).unwrap();
        let untouched = saved(&target);
        let mut cursor = Vec::new();
        restored.canceller.cursor.save(&mut Put::new(&mut cursor));
        let at = 4 + 8 + cursor.len() + 8 + 1;
        assert_eq!(bytes[at - 1], 1, "the measuring flag before the count");
        assert_eq!(bytes[at..at + 4], 10u32.to_le_bytes());
        for count in [32u32, u32::MAX] {
            let mut wrong = bytes.clone();
            wrong[at..at + 4].copy_from_slice(&count.to_le_bytes());
            assert_eq!(
                target.restore(&mut Take::new(&wrong)),
                Err(Refused::Value { what: "mic start" })
            );
        }
        let mut wrong = bytes.clone();
        wrong[at + 4..at + 12].copy_from_slice(&(-1.0f64).to_le_bytes());
        assert_eq!(
            target.restore(&mut Take::new(&wrong)),
            Err(Refused::Value { what: "mic start" })
        );
        let mut wrong = bytes.clone();
        wrong[at - 1] = 3;
        assert_eq!(
            target.restore(&mut Take::new(&wrong)),
            Err(Refused::Value { what: "mic start" })
        );
        // The cut's weights and variance under sums that give no starting
        // variance: the microphone's sum set to zero.
        let mut wrong = bytes.clone();
        wrong[at + 4..at + 12].copy_from_slice(&0f64.to_le_bytes());
        assert_eq!(
            target.restore(&mut Take::new(&wrong)),
            Err(Refused::Value { what: "mic start" })
        );
        // A measured start's variance, the four bytes after its tag, refused
        // where it is not normal, above zero and at most 1.
        let Start::Measured { variance } = rig.canceller.start() else {
            unreachable!("a measured start")
        };
        assert_eq!(after[at - 1], 2, "the measured tag before the variance");
        assert_eq!(after[at..at + 4], variance.to_le_bytes());
        for value in [0.0, 1e-40, -0.5, 1.5, f32::NAN] {
            let mut wrong = after.clone();
            wrong[at..at + 4].copy_from_slice(&value.to_le_bytes());
            assert_eq!(
                target.restore(&mut Take::new(&wrong)),
                Err(Refused::Value { what: "mic start" }),
                "{value}"
            );
        }
        assert_eq!(saved(&target), untouched);
    }

    #[test]
    fn a_discontinuity_while_starting_keeps_the_measure() {
        let reference = white(60 * BLOCK, REFERENCE_POWER, 39);
        let echo = convolve(&reference, &room(100.0, 3));
        let mic = sum(&echo, &noise_below(&echo, 20.0, 40));
        let mut outs = vec![vec![0.0; mic.len()]];
        let mut cut = Rig::new(4);
        // A tail flushed after ten blocks and a half, then a `lost` with
        // nothing waiting after twenty blocks more.
        cut.run(
            &reference,
            &[&mic],
            0,
            0..10 * BLOCK + 100,
            &mut outs,
            &mut Vec::new(),
        );
        // Each discontinuity keeps the sums, the count, `W` and `Q`, which
        // measuring with a starting variance has moved from zero.
        let before = state(&cut.canceller);
        cut.lost(&[&mic], 0, &mut outs);
        assert_eq!(state(&cut.canceller), before);
        assert!(matches!(
            cut.canceller.start(),
            Start::Measuring { blocks: 10, .. }
        ));
        assert!(cut.canceller.weights().iter().any(|w| *w != Complex::ZERO));
        assert!(cut.canceller.variance().iter().all(|q| *q > 0.0));
        cut.run(
            &reference,
            &[&mic],
            0,
            11 * BLOCK..31 * BLOCK,
            &mut outs,
            &mut Vec::new(),
        );
        let before = state(&cut.canceller);
        cut.lost(&[&mic], 0, &mut outs);
        assert_eq!(state(&cut.canceller), before);
        assert!(matches!(
            cut.canceller.start(),
            Start::Measuring { blocks: 30, .. }
        ));
        cut.run(
            &reference,
            &[&mic],
            0,
            31 * BLOCK..32 * BLOCK,
            &mut outs,
            &mut Vec::new(),
        );
        assert!(matches!(
            cut.canceller.start(),
            Start::Measuring { blocks: 31, .. }
        ));
        cut.run(
            &reference,
            &[&mic],
            0,
            32 * BLOCK..33 * BLOCK,
            &mut outs,
            &mut Vec::new(),
        );
        // The start is made at the starting variance of the 32 whole blocks
        // measured, the partial one flushed not among them.
        let Start::Measured { variance } = cut.canceller.start() else {
            panic!("{:?}", cut.canceller.start())
        };
        let measured_blocks = (0..10).chain(11..33);
        let (m, r) = measured_blocks.fold((0.0, 0.0), |(m, r), k| {
            let at = k * BLOCK..(k + 1) * BLOCK;
            (
                m + mean_square(&mic[at.clone()]),
                r + mean_square(&reference[at]),
            )
        });
        let want = (0.3 * m / r).min(1.0);
        assert!(
            (f64::from(variance) / want - 1.0).abs() <= 1e-4,
            "{variance} against {want}"
        );
    }

    #[test]
    fn a_state_set_reads_back_and_continues_as_one_reached() {
        let reference = white(20 * BLOCK, REFERENCE_POWER, 33);
        let echo = convolve(&reference, &room(100.0, 3));
        let mic = sum(&echo, &noise_below(&echo, 20.0, 34));
        let mut rig = trained(&reference, &mic);
        let reached = &rig.canceller;
        let mut set = Rig::new(4);
        set.stage = rig.stage.clone();
        set.canceller
            .set(
                reached.weights(),
                reached.variance(),
                reached.error_power(),
                reached.blocks(),
                reached.start(),
            )
            .unwrap();
        assert_eq!(state(&set.canceller), state(reached));
        assert_eq!(
            rest(&mut set, &reference, &mic),
            rest(&mut rig, &reference, &mic)
        );

        let canceller = &mut set.canceller;
        let bytes = saved(canceller);
        let (weights, variance, error_power) = (
            canceller.weights().to_vec(),
            canceller.variance().to_vec(),
            canceller.error_power().to_vec(),
        );
        let n = 4 * BINS;
        let made = Start::Made;
        let length = |expected, got| Err(MicError::Length { expected, got });
        assert_eq!(
            canceller.set(&weights[1..], &variance, &error_power, 0, made),
            length(n, n - 1)
        );
        assert_eq!(
            canceller.set(&weights, &variance[1..], &error_power, 0, made),
            length(n, n - 1)
        );
        assert_eq!(
            canceller.set(&weights, &variance, &error_power[1..], 0, made),
            length(BINS, BINS - 1)
        );
        let mut wrong = weights.clone();
        wrong[7] = Complex::new(0.0, f32::NAN);
        assert_eq!(
            canceller.set(&wrong, &variance, &error_power, 0, made),
            Err(MicError::NonFinite)
        );
        let mut negative = variance.clone();
        negative[3] = -1e-9;
        assert_eq!(
            canceller.set(&weights, &negative, &error_power, 0, made),
            Err(MicError::NegativeVariance)
        );
        let mut negative_power = error_power.clone();
        negative_power[3] = -1e-9;
        assert_eq!(
            canceller.set(&weights, &variance, &negative_power, 0, made),
            Err(MicError::NegativeErrorPower)
        );
        let needed = canceller.start_blocks();
        assert_eq!(needed, 32);
        let measuring = |blocks, mic, reference| Start::Measuring {
            blocks,
            mic,
            reference,
        };
        let measured = |variance| Start::Measured { variance };
        for refused in [
            measuring(needed, 1.0, 1.0),
            measuring(u32::MAX, 1.0, 1.0),
            measuring(3, f64::NAN, 1.0),
            measuring(3, 1.0, f64::INFINITY),
            measuring(3, -1e-9, 1.0),
            measuring(3, 1.0, -1e-9),
            measured(0.0),
            measured(1e-40),
            measured(-0.5),
            measured(1.0 + f32::EPSILON),
            measured(f32::NAN),
            measured(f32::INFINITY),
        ] {
            assert_eq!(
                canceller.set(&weights, &variance, &error_power, 0, refused),
                Err(MicError::Start),
                "{refused:?}"
            );
        }
        // The start is refused after the error power.
        assert_eq!(
            canceller.set(
                &weights,
                &variance,
                &negative_power,
                0,
                measuring(needed, 1.0, 1.0)
            ),
            Err(MicError::NegativeErrorPower)
        );
        // A start being measured whose sums give no starting variance, the
        // microphone's being zero, comes with a filter of zeros and a
        // variance of zero, `-0.0` among them, and nothing else.
        let silent = measuring(needed - 1, 0.0, 2.0);
        let mut zeros = vec![Complex::ZERO; n];
        zeros[5] = Complex::new(-0.0, -0.0);
        let mut none = vec![0.0; n];
        none[5] = -0.0;
        let mut tap = zeros.clone();
        tap[9] = Complex::new(0.0, 1e-30);
        let mut some = none.clone();
        some[9] = 1e-30;
        for (w, q) in [
            (&weights, &variance),
            (&tap, &none),
            (&zeros, &some),
            (&weights, &none),
        ] {
            assert_eq!(
                canceller.set(w, q, &error_power, 0, silent),
                Err(MicError::Start)
            );
        }
        assert_eq!(saved(canceller), bytes);
        canceller
            .set(&weights, &vec![0.0; n], &error_power, 3, made)
            .unwrap();
        assert!(canceller.variance().iter().all(|q| *q == 0.0));
        assert_eq!(canceller.blocks(), 3);
        canceller
            .set(&zeros, &none, &error_power, 3, silent)
            .unwrap();
        assert_eq!(canceller.start(), silent);
        // One whose sums give a starting variance holds weights and a
        // variance; a measured start at most the ceiling is taken.
        let sound = measuring(needed - 1, 0.5, 2.0);
        canceller
            .set(&weights, &variance, &error_power, 3, sound)
            .unwrap();
        assert_eq!(canceller.start(), sound);
        for taken in [measured(0.25), measured(1.0), measured(f32::MIN_POSITIVE)] {
            canceller
                .set(&weights, &variance, &error_power, 3, taken)
                .unwrap();
            assert_eq!(canceller.start(), taken);
        }
    }

    #[test]
    fn a_count_set_at_its_largest_wraps_and_keeps_the_rotation() {
        let reference = white(20 * BLOCK, REFERENCE_POWER, 35);
        let echo = convolve(&reference, &room(100.0, 3));
        let mic = sum(&echo, &noise_below(&echo, 20.0, 36));
        let rig = trained(&reference, &mic);
        assert_eq!(u64::MAX % 4, 3);
        let mut largest = rig.clone();
        let mut small = rig;
        for (rig, blocks) in [(&mut largest, u64::MAX), (&mut small, 3)] {
            let (weights, variance, error_power) = (
                rig.canceller.weights().to_vec(),
                rig.canceller.variance().to_vec(),
                rig.canceller.error_power().to_vec(),
            );
            rig.canceller
                .set(&weights, &variance, &error_power, blocks, Start::Made)
                .unwrap();
        }
        assert_eq!(
            rest(&mut largest, &reference, &mic),
            rest(&mut small, &reference, &mic)
        );
        assert_eq!(small.canceller.blocks(), 13);
        assert_eq!(largest.canceller.blocks(), 9);
    }

    #[test]
    fn construction_and_timing() {
        let canceller = MicCanceller::new(config(PARTITIONS)).unwrap();
        assert_eq!(
            canceller.timing(),
            Timing {
                lag: 0,
                context: TAPS as u64
            }
        );
        assert_eq!(canceller.config(), config(PARTITIONS));
        assert!(canceller.variance().iter().all(|q| *q == 0.0));
        assert!(canceller.weights().iter().all(|w| *w == Complex::ZERO));
        assert_eq!(
            canceller.start(),
            Start::Measuring {
                blocks: 0,
                mic: 0.0,
                reference: 0.0
            }
        );
        assert_eq!(canceller.start_blocks(), 32);
        assert_eq!(MicCanceller::new(config(64)).unwrap().start_blocks(), 128);
        for partitions in [0, 65] {
            let refused = Err(MicError::PartitionsOutOfRange { partitions });
            assert_eq!(MicCanceller::new(config(partitions)).map(|_| ()), refused);
            assert_eq!(Workspace::new(partitions).map(|_| ()), refused);
        }
        for drift in [0.0, 1.0, f32::NAN] {
            let refused = MicCanceller::new(MicConfig {
                partitions: 4,
                drift,
            });
            assert_eq!(refused.map(|_| ()), Err(MicError::DriftOutOfRange));
        }
        assert_eq!(Workspace::new(64).unwrap().partitions(), 64);
    }

    /// The white scene of `seconds` through `room(200, 2)` scaled to `energy`
    /// times unit energy, noise 20 dB under the echo, from seeds `seed` and
    /// `seed + 1`. Returns the reference, the microphone and the noise.
    fn white_scene_at(energy: f64, seconds: f64, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let reference = white(scene_len(seconds), REFERENCE_POWER, seed);
        let path = amplified(&room(200.0, 2), energy.sqrt() as f32);
        let echo = convolve(&reference, &path);
        let noise = noise_below(&echo, 20.0, seed + 1);
        (reference, sum(&echo, &noise), noise)
    }

    /// The output's power over the microphone's on frames `[start, end)`
    /// seconds, dB.
    fn over_mic(out: &[f32], mic: &[f32], start: f64, end: f64) -> f64 {
        power_db(out_span(out, start, end, 0)) - power_db(out_span(mic, start, end, 0))
    }

    /// `min(0.3 m / r, 1)`, the starting variance, `m` and `r` the sums of
    /// the mean squares of `mic`'s and `reference`'s blocks `blocks`.
    fn starting_variance_over(
        reference: &[f32],
        mic: &[f32],
        blocks: std::ops::Range<usize>,
    ) -> f64 {
        let (m, r) = blocks.fold((0.0, 0.0), |(m, r), k| {
            let at = k * BLOCK..(k + 1) * BLOCK;
            (
                m + mean_square(&mic[at.clone()]),
                r + mean_square(&reference[at]),
            )
        });
        (0.3 * m / r).min(1.0)
    }

    /// The variance of a start measured, or a panic.
    fn measured(start: Start) -> f32 {
        match start {
            Start::Measured { variance } => variance,
            other => panic!("not a measured start: {other:?}"),
        }
    }

    #[test]
    fn it_adapts_while_it_measures_and_starts_at_its_level() {
        let (reference, mic, _) = white_scene(3.0, 41);
        let mut rig = Rig::new(PARTITIONS);
        let needed = rig.canceller.start_blocks() as usize;
        let mut outs = vec![vec![0.0; mic.len()]];
        let mut seen = Vec::new();
        rig.run(&reference, &[&mic], 0, 0..BLOCK, &mut outs, &mut seen);
        // The first block's estimate was made with weights of zero; it gave
        // a starting variance, and adapted.
        assert_eq!(bits(&outs[0][..BLOCK]), bits(&mic[..BLOCK]));
        assert!(matches!(
            rig.canceller.start(),
            Start::Measuring { blocks: 1, .. }
        ));
        assert!(rig.canceller.weights().iter().any(|w| *w != Complex::ZERO));
        let first = &seen[0];
        assert!(!first.held && !first.starting);
        assert!(
            first.figures.map(f32::from_bits).iter().all(|f| *f > 0.0),
            "{:?}",
            first.figures
        );
        for k in 1..needed - 1 {
            rig.run(
                &reference,
                &[&mic],
                0,
                k * BLOCK..(k + 1) * BLOCK,
                &mut outs,
                &mut seen,
            );
            assert!(matches!(
                rig.canceller.start(),
                Start::Measuring { blocks, .. } if blocks as usize == k + 1
            ));
        }
        assert_ne!(
            bits(&outs[0][BLOCK..2 * BLOCK]),
            bits(&mic[BLOCK..2 * BLOCK])
        );
        rig.run(
            &reference,
            &[&mic],
            0,
            (needed - 1) * BLOCK..needed * BLOCK,
            &mut outs,
            &mut seen,
        );
        let variance = measured(rig.canceller.start());
        let want = starting_variance_over(&reference, &mic, 0..needed);
        let off = 10.0 * (f64::from(variance) / want).log10();
        assert!(
            off.abs() <= 0.01,
            "started {off} dB off its starting variance"
        );
        assert!(seen.iter().all(|s| !s.held && !s.starting));

        // With the first two seconds of the reference zeroed, the held blocks
        // say they are starting, measure nothing and adapt nothing, and the
        // count starts at the first block not held.
        let (mut reference, mic, _) = white_scene(4.0, 43);
        let first = frames(2.0) / BLOCK;
        reference[..first * BLOCK].fill(0.0);
        let mut rig = Rig::new(PARTITIONS);
        let mut outs = vec![vec![0.0; mic.len()]];
        let mut seen = Vec::new();
        rig.run(
            &reference,
            &[&mic],
            0,
            0..first * BLOCK,
            &mut outs,
            &mut seen,
        );
        assert!(
            seen.iter()
                .all(|s| s.held && s.starting && s.figures == [0; 3])
        );
        assert_eq!(bits(&outs[0][..first * BLOCK]), bits(&mic[..first * BLOCK]));
        assert_eq!(
            rig.canceller.start(),
            Start::Measuring {
                blocks: 0,
                mic: 0.0,
                reference: 0.0
            }
        );
        rig.run(
            &reference,
            &[&mic],
            0,
            first * BLOCK..(first + 1) * BLOCK,
            &mut outs,
            &mut seen,
        );
        assert!(matches!(
            rig.canceller.start(),
            Start::Measuring { blocks: 1, .. }
        ));
        let made = (first + needed) * BLOCK;
        rig.run(
            &reference,
            &[&mic],
            0,
            (first + 1) * BLOCK..made - BLOCK,
            &mut outs,
            &mut seen,
        );
        assert!(matches!(rig.canceller.start(), Start::Measuring { .. }));
        rig.run(
            &reference,
            &[&mic],
            0,
            made - BLOCK..made,
            &mut outs,
            &mut seen,
        );
        let variance = measured(rig.canceller.start());
        let want = starting_variance_over(&reference, &mic, first..first + needed);
        let off = 10.0 * (f64::from(variance) / want).log10();
        assert!(
            off.abs() <= 0.01,
            "started {off} dB off its starting variance"
        );
    }

    #[test]
    fn a_microphone_scaled_is_cancelled_alike() {
        let (reference, mic, noise) = white_scene_at(0.25, 12.0, 45);
        let (quiet, quiet_noise) = (amplified(&mic, 0.25), amplified(&noise, 0.25));
        let (out, seen) = feed(&mut Rig::new(PARTITIONS), &reference, &mic);
        let (quiet_out, quiet_seen) = feed(&mut Rig::new(PARTITIONS), &reference, &quiet);
        for second in 0..12 {
            let (start, end) = (second as f64, second as f64 + 1.0);
            let loud = over_noise(&out, &noise, start, end, 0);
            let soft = over_noise(&quiet_out, &quiet_noise, start, end, 0);
            assert!(
                (loud - soft).abs() <= 0.1,
                "over [{start}, {end}]: {loud} dB against {soft} dB"
            );
            let (loud, soft) = (
                own_account(&seen, start, end),
                own_account(&quiet_seen, start, end),
            );
            assert!(
                (loud.0 - soft.0).abs() <= 0.1 && (loud.1 - soft.1).abs() <= 0.1,
                "over [{start}, {end}]: its own account {loud:?} against {soft:?}"
            );
        }
    }

    /// The figures of the blocks of `seen` whose span starts in `[start,
    /// end)` seconds: their sums, as `f64`, of `output_power`,
    /// `unlearned_power`, `weight_energy` and `weight_variance` over the
    /// blocks that are not starting, and how many there were.
    fn figure_sums(seen: &[Seen], start: f64, end: f64) -> ([f64; 4], usize) {
        let at = frames(start) as u64..frames(end) as u64;
        seen.iter()
            .filter(|s| !s.starting && at.contains(&s.span.start()))
            .fold(([0.0; 4], 0), |(mut sums, n), s| {
                let [u, e, v] = s.figures.map(|b| f64::from(f32::from_bits(b)));
                let o = f64::from(f32::from_bits(s.output_power));
                for (sum, x) in sums.iter_mut().zip([o, u, e, v]) {
                    *sum += x;
                }
                (sums, n + 1)
            })
    }

    /// The canceller's own account over `[start, end)` seconds, dB: the mean
    /// `unlearned_power` over the mean `output_power`, and the mean
    /// `weight_variance` over the mean `weight_energy`, over the blocks that
    /// are not starting.
    fn own_account(seen: &[Seen], start: f64, end: f64) -> (f64, f64) {
        let ([output, unlearned, energy, variance], n) = figure_sums(seen, start, end);
        assert!(n > 0, "no block past the start over [{start}, {end}]");
        (
            10.0 * (unlearned / output).log10(),
            10.0 * (variance / energy).log10(),
        )
    }

    /// `sum_k c_k x_k / (M BLOCK)`, `c_k` 1 for bins 0 and `BLOCK` and 2
    /// between.
    fn parseval(bins: impl Iterator<Item = f64>) -> f64 {
        bins.enumerate()
            .map(|(k, x)| if k == 0 || k == BLOCK { x } else { 2.0 * x })
            .sum::<f64>()
            / (M * BLOCK) as f64
    }

    /// Whether `got` is within `1e-4` of `want`'s value of it.
    fn near(got: f32, want: f64) -> bool {
        (f64::from(got) - want).abs() <= 1e-4 * want.abs()
    }

    /// `sum_p mean_k |W_p|^2` and `sum_p mean_k Q_p`, computed from what
    /// `canceller` hands.
    fn weight_sums(canceller: &MicCanceller) -> (f64, f64) {
        let mean = |sum: f64| sum / BINS as f64;
        (
            mean(
                canceller
                    .weights()
                    .iter()
                    .map(|w| f64::from(w.norm_sqr()))
                    .sum(),
            ),
            mean(canceller.variance().iter().map(|q| f64::from(*q)).sum()),
        )
    }

    #[test]
    fn the_observation_states_what_the_canceller_holds() {
        let (mut reference, mic, _) = white_scene(4.0, 51);
        // A held stretch, a second in.
        reference[frames(1.0)..frames(1.25)].fill(0.0);
        let mut rig = Rig::stated(PARTITIONS);
        let mut outs = [vec![0.0; mic.len()]];
        let mut seen = Vec::new();
        let (mut held, mut adapting) = (0, 0);
        let refs = [&reference[..]];
        let planar = Planar::new(REFERENCE, 0, &refs).unwrap();
        let mics = [&mic[..]];
        let source = Planar::new(MICS, 0, &mics).unwrap();
        let mut out_views: Vec<&mut [f32]> = outs.iter_mut().map(|o| &mut o[..]).collect();
        let mut sink = PlanarMut::new(0, &mut out_views).unwrap();
        let Rig {
            canceller,
            space,
            stage,
        } = &mut rig;
        let span = Span::new(0, mic.len() as u64).unwrap();
        stage
            .process(&planar, span, &mut |block| {
                let before = canceller.variance().to_vec();
                let unlearned = parseval((0..BINS).map(|k| {
                    (0..PARTITIONS)
                        .map(|q| 0.5 * f64::from(before[q * BINS + k] * block.power(q)[k]))
                        .sum()
                }));
                process_into(canceller, space, block, &source, &mut sink, 0, &mut seen).unwrap();
                let s = &seen[seen.len() - 1];
                assert!(!s.starting);
                let [u, e, v] = s.figures.map(f32::from_bits);
                let (energy, variance) = weight_sums(canceller);
                let k = seen.len() - 1;
                assert!(near(u, unlearned), "block {k}: {u} against {unlearned}");
                assert!(near(e, energy), "block {k}: {e} against {energy}");
                assert!(near(v, variance), "block {k}: {v} against {variance}");
                let residual = parseval(s.residual.iter().map(|&(re, im)| {
                    let (re, im) = (f64::from(f32::from_bits(re)), f64::from(f32::from_bits(im)));
                    re * re + im * im
                }));
                let output = f32::from_bits(s.output_power);
                assert!(
                    near(output, residual),
                    "block {k}: {output} against {residual}"
                );
                if s.held {
                    held += 1;
                    let last = &seen[k - 1];
                    assert_eq!(s.figures[1..], last.figures[1..], "block {k}");
                } else {
                    adapting += 1;
                }
            })
            .unwrap();
        assert!(held > 0 && adapting > 0, "{held} held, {adapting} adapting");

        // A filter of zero taps set: the first block, adapting, already holds
        // weights; a held one leaves the filter zeros, known to be all error.
        let s = feed(
            &mut Rig::stated(PARTITIONS),
            &reference[..BLOCK],
            &mic[..BLOCK],
        )
        .1
        .remove(0);
        let [u, e, v] = s.figures.map(f32::from_bits);
        assert!(!s.starting && !s.held && u > 0.0 && e > 0.0 && v > 0.0);

        let (loud, quiet) = (32 * BLOCK, 36 * BLOCK);
        let mut rig = Rig::stated(PARTITIONS);
        let mut outs = vec![vec![0.0; mic.len()]];
        let mut seen = Vec::new();
        rig.run(&reference, &[&mic], 0, 0..loud, &mut outs, &mut seen);
        rig.canceller
            .set_filter(&mut rig.space, &[0.0; TAPS], 1e-2)
            .unwrap();
        let mut quiet_ref = reference.clone();
        quiet_ref[loud..quiet].fill(0.0);
        seen.clear();
        rig.run(
            &quiet_ref,
            &[&mic],
            0,
            loud..loud + BLOCK,
            &mut outs,
            &mut seen,
        );
        let s = &seen[0];
        let [u, e, v] = s.figures.map(f32::from_bits);
        assert!(s.held && !s.starting, "{s:?}");
        assert_eq!(e, 0.0);
        assert!(u > 0.0 && v > 0.0, "{s:?}");

        // A learned state set, and one restored, into a canceller that had
        // adapted elsewhere: a held block first states the weights' pair of
        // the state taken, not of the one it replaced.
        let mut learned = Rig::stated(PARTITIONS);
        learned.run(&reference, &[&mic], 0, 0..loud, &mut outs, &mut seen);
        let mut bytes = Vec::new();
        learned.canceller.save(&mut Put::new(&mut bytes));
        let other: Vec<f32> = mic.iter().map(|x| 0.5 * x).collect();
        for restoring in [false, true] {
            let mut rig = Rig::stated(PARTITIONS);
            rig.run(&reference, &[&other], 0, 0..loud, &mut outs, &mut seen);
            let replaced = weight_sums(&rig.canceller);
            let c = &learned.canceller;
            if restoring {
                rig.canceller.restore(&mut Take::new(&bytes)).unwrap();
            } else {
                rig.canceller
                    .set(
                        c.weights(),
                        c.variance(),
                        c.error_power(),
                        c.blocks(),
                        Start::Made,
                    )
                    .unwrap();
            }
            seen.clear();
            rig.run(
                &quiet_ref,
                &[&mic],
                0,
                loud..loud + BLOCK,
                &mut outs,
                &mut seen,
            );
            let s = &seen[0];
            let [_, e, v] = s.figures.map(f32::from_bits);
            let (energy, variance) = weight_sums(c);
            assert!(s.held && !s.starting, "{s:?}");
            assert!(
                energy > 0.0 && energy != replaced.0,
                "{energy} against {replaced:?}"
            );
            assert!(
                near(e, energy),
                "restoring {restoring}: {e} against {energy}"
            );
            assert!(
                near(v, variance),
                "restoring {restoring}: {v} against {variance}"
            );
        }
    }

    #[test]
    fn its_own_account_falls_as_it_converges() {
        let (reference, mic, _) = white_scene(12.0, 53);
        let mut rig = Rig::new(PARTITIONS);
        let needed = rig.canceller.start_blocks() as usize;
        let (_, seen) = feed(&mut rig, &reference, &mic);
        let made = (needed * BLOCK) as f64 / FS as f64;
        let (_, early) = own_account(&seen, made, made + 1.0);
        let (unlearned, late) = own_account(&seen, 10.0, 12.0);
        assert!(
            late <= early - 10.0,
            "its weights' error {late} dB over [10, 12] against {early} dB after the start"
        );
        let ([output, _, energy, _], n) = figure_sums(&seen, 10.0, 12.0);
        let path: f64 = room(200.0, 2).iter().map(|h| f64::from(*h).powi(2)).sum();
        let off = 10.0 * (energy / n as f64 / path).log10();
        assert!(off.abs() <= 1.0, "weight energy {off} dB off the path's");
        assert!(
            unlearned <= 0.0,
            "unlearned power {unlearned} dB over the output's over [10, 12], mean {}",
            output / n as f64
        );
    }

    /// Depth over `[start, end)` seconds, dB: the mean `mic_power` over the
    /// mean `output_power`, over the blocks that are not starting.
    fn depth_over(seen: &[Seen], start: f64, end: f64) -> f64 {
        let at = frames(start) as u64..frames(end) as u64;
        let (mic, out) = seen
            .iter()
            .filter(|s| !s.starting && at.contains(&s.span.start()))
            .fold((0.0, 0.0), |(m, o), s| {
                (
                    m + f64::from(f32::from_bits(s.mic_power)),
                    o + f64::from(f32::from_bits(s.output_power)),
                )
            });
        10.0 * (mic / out).log10()
    }

    #[test]
    fn a_near_end_raises_the_weights_error_less_than_it_lowers_depth() {
        let len = scene_len(22.0);
        let reference = white(len, REFERENCE_POWER, 5);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 20.0, 6);
        let mut near = white(len, mean_square(&echo), 7);
        near[..frames(14.0)].fill(0.0);
        near[frames(18.0)..].fill(0.0);
        let mic = sum(&sum(&echo, &noise), &near);
        let (_, seen) = feed(&mut Rig::new(PARTITIONS), &reference, &mic);

        let (before, during) = (depth_over(&seen, 12.0, 14.0), depth_over(&seen, 14.0, 18.0));
        let fall = before - during;
        assert!(
            fall >= 2.0,
            "depth {during} dB over [14, 18] against {before} dB over [12, 14]"
        );
        let (unlearned_before, weights_before) = own_account(&seen, 12.0, 14.0);
        let (unlearned_during, weights_during) = own_account(&seen, 14.0, 18.0);
        assert!(
            unlearned_during <= unlearned_before - 2.0,
            "unlearned over output {unlearned_during} dB over [14, 18] against \
             {unlearned_before} dB over [12, 14]"
        );
        let rise = weights_during - weights_before;
        assert!(
            (1.0..=8.0).contains(&rise),
            "the weights' error rose {rise} dB over [14, 18] against [12, 14]"
        );
        assert!(
            rise <= fall / 2.0,
            "the weights' error rose {rise} dB against depth's fall of {fall} dB"
        );
        let (_, weights_after) = own_account(&seen, 20.0, 22.0);
        assert!(
            (weights_after - weights_before).abs() <= 2.0,
            "the weights' error {weights_after} dB over [20, 22] against \
             {weights_before} dB over [12, 14]"
        );
    }

    #[test]
    fn every_level_reaches_its_noise_at_one_pace() {
        for energy in [0.01, 0.25, 1.0, 4.0] {
            let (reference, mic, noise) = white_scene_at(energy, 8.0, 47);
            let (out, _) = feed(&mut Rig::new(PARTITIONS), &reference, &mic);
            let late = over_noise(&out, &noise, 6.0, 8.0, 0);
            assert!(
                late <= 1.5,
                "a path of {energy} of unit energy: {late} dB over the noise over [6, 8]"
            );
        }
    }

    #[test]
    fn a_path_above_the_ceiling_starts_at_it() {
        let (reference, mic, _) = white_scene_at(4.0, 1.0, 49);
        let mut rig = Rig::new(PARTITIONS);
        let needed = rig.canceller.start_blocks() as usize;
        let mut outs = vec![vec![0.0; mic.len()]];
        rig.run(
            &reference,
            &[&mic],
            0,
            0..needed * BLOCK,
            &mut outs,
            &mut Vec::new(),
        );
        assert_eq!(rig.canceller.start(), Start::Measured { variance: 1.0 });
    }

    /// The white scene's reference and noise through `room(200, 2)` scaled
    /// to `energy` times unit energy behind `delay` frames more, the noise
    /// `below` dB under the echo, 12 s. Returns the microphone and the noise.
    fn late_echo(reference: &[f32], energy: f64, delay: usize, below: f64) -> (Vec<f32>, Vec<f32>) {
        let mut path = vec![0.0; delay];
        path.extend(amplified(&room(200.0, 2), energy.sqrt() as f32));
        let echo = convolve(reference, &path);
        let noise = noise_below(&echo, below, 48);
        (sum(&echo, &noise), noise)
    }

    #[test]
    fn a_late_echo_raises_the_start_to_its_level() {
        let reference = white(scene_len(12.0), REFERENCE_POWER, 47);
        let delay = 10 * BLOCK;
        for energy in [0.01, 1.0] {
            let (mic, noise) = late_echo(&reference, energy, delay, 20.0);
            let mut rig = Rig::new(PARTITIONS);
            let needed = rig.canceller.start_blocks() as usize;
            let mut outs = vec![vec![0.0; mic.len()]];
            let mut seen = Vec::new();
            rig.run(
                &reference,
                &[&mic],
                0,
                0..needed * BLOCK,
                &mut outs,
                &mut seen,
            );
            let variance = measured(rig.canceller.start());
            let off = 10.0 * (f64::from(variance) / (0.3 * energy)).log10();
            assert!(
                off.abs() <= 3.0,
                "a path of {energy}: started {off} dB off 0.3 of its energy"
            );
            rig.run(
                &reference,
                &[&mic],
                0,
                needed * BLOCK..mic.len(),
                &mut outs,
                &mut seen,
            );
            let late = over_noise(&outs[0], &noise, 6.0, 8.0, 0);
            assert!(
                late <= 1.5,
                "a path of {energy}: {late} dB over the noise over [6, 8]"
            );
        }
        // A quiet room: the noise 40 dB under the echo, against the same
        // scene with no delay added.
        let over = |delay| {
            let (mic, noise) = late_echo(&reference, 0.01, delay, 40.0);
            let (out, _) = feed(&mut Rig::new(PARTITIONS), &reference, &mic);
            over_noise(&out, &noise, 6.0, 8.0, 0)
        };
        let (late, prompt) = (over(delay), over(0));
        assert!(
            (late - prompt).abs() <= 1.0,
            "over [6, 8] {late} dB over the noise behind the delay, {prompt} dB without it"
        );
    }

    #[test]
    fn a_silent_microphone_goes_on_starting() {
        let mut rig = Rig::new(PARTITIONS);
        let needed = rig.canceller.start_blocks() as usize;
        let silent = needed + 5;
        let (reference, mut mic, mut noise) = white_scene(10.0, 51);
        mic[..silent * BLOCK].fill(0.0);
        noise[..silent * BLOCK].fill(0.0);
        let mut outs = vec![vec![0.0; mic.len()]];
        let mut seen = Vec::new();
        rig.run(
            &reference,
            &[&mic],
            0,
            0..silent * BLOCK,
            &mut outs,
            &mut seen,
        );
        assert!(seen.iter().all(|s| !s.held && s.starting));
        assert!(outs[0][..silent * BLOCK].iter().all(|x| *x == 0.0));
        // The measure over the first `needed` silent blocks found nothing and
        // started again; the five after are counted.
        assert_eq!(
            rig.canceller.start(),
            Start::Measuring {
                blocks: 5,
                mic: 0.0,
                reference: reference_sum(&reference, needed..silent),
            }
        );
        let made = silent + needed - 5;
        rig.run(
            &reference,
            &[&mic],
            0,
            silent * BLOCK..(made - 1) * BLOCK,
            &mut outs,
            &mut seen,
        );
        assert!(matches!(rig.canceller.start(), Start::Measuring { .. }));
        rig.run(
            &reference,
            &[&mic],
            0,
            (made - 1) * BLOCK..made * BLOCK,
            &mut outs,
            &mut seen,
        );
        measured(rig.canceller.start());
        rig.run(
            &reference,
            &[&mic],
            0,
            made * BLOCK..mic.len(),
            &mut outs,
            &mut seen,
        );
        let from = made as f64 * BLOCK as f64 / FS as f64;
        let late = over_noise(&outs[0], &noise, from + 6.0, from + 8.0, 0);
        assert!(
            late <= 1.5,
            "{late} dB over the noise 6 to 8 s after the start"
        );
    }

    #[test]
    fn a_starting_variance_that_underflows_zeroes_the_filter() {
        let mut rig = Rig::new(PARTITIONS);
        let reference = white(3 * BLOCK, REFERENCE_POWER, 57);
        let mic = vec![1e-25f32; reference.len()];
        // Sums whose starting variance is normal, and which one block more of
        // the reference against this microphone takes below the normal.
        let (m, r) = (1e-41, 1e-6);
        let after = r + reference_sum(&reference, 0..1);
        assert!(starting_variance(m, r).is_some());
        assert!(starting_variance(m + 1e-50, after).is_none());
        let n = PARTITIONS * BINS;
        rig.canceller
            .set(
                &vec![Complex::new(1e-3, 0.0); n],
                &vec![1e-2; n],
                &vec![1.0; BINS],
                0,
                Start::Measuring {
                    blocks: 1,
                    mic: m,
                    reference: r,
                },
            )
            .unwrap();
        let mut outs = vec![vec![0.0; mic.len()]];
        let mut seen = Vec::new();
        rig.run(&reference, &[&mic], 0, 0..BLOCK, &mut outs, &mut seen);
        let canceller = &rig.canceller;
        assert!(canceller.weights().iter().all(|w| *w == Complex::ZERO));
        assert!(canceller.variance().iter().all(|q| *q == 0.0));
        assert_eq!(canceller.weight_sums, (0.0, 0.0));
        assert!(matches!(
            canceller.start(),
            Start::Measuring { blocks: 2, .. }
        ));
        assert!(!seen[0].held && seen[0].starting);
        assert_eq!(seen[0].figures, [0; 3]);

        let bytes = saved(canceller);
        let mut restored = MicCanceller::new(config(PARTITIONS)).unwrap();
        let mut take = Take::new(&bytes);
        restored.restore(&mut take).unwrap();
        take.finish().unwrap();
        assert_eq!(state(&restored), state(canceller));

        rig.run(
            &reference,
            &[&mic],
            0,
            BLOCK..2 * BLOCK,
            &mut outs,
            &mut seen,
        );
        assert!(seen[1].starting);
        assert_eq!(seen[1].figures, [0; 3]);
        assert_eq!(outs[0][BLOCK..2 * BLOCK], mic[BLOCK..2 * BLOCK]);
        assert!(matches!(
            rig.canceller.start(),
            Start::Measuring { blocks: 3, .. }
        ));
    }

    /// The sum of the reference's mean squares over `blocks`, as the
    /// reference's stage hands each block's.
    fn reference_sum(reference: &[f32], blocks: std::ops::Range<usize>) -> f64 {
        let mut stage = ReferenceSpectra::new(PARTITIONS).unwrap();
        let refs = [reference];
        let source = Planar::new(REFERENCE, 0, &refs).unwrap();
        let mut total = 0.0;
        let mut k = 0;
        let span = Span::new(0, (blocks.end * BLOCK) as u64).unwrap();
        stage
            .process(&source, span, &mut |block| {
                if blocks.contains(&k) {
                    total += f64::from(block.mean_square());
                }
                k += 1;
            })
            .unwrap();
        total
    }

    /// Runs `a_near_end_through_the_start`'s bars on `reference` through
    /// `room(200, 2)`, noise 20 dB under the echo from `seed`, with `near`
    /// scaled to ten times the echo's power added over the first two
    /// seconds, the late bar over `late`.
    fn near_end_through_the_start(reference: &[f32], near: &[f32], seed: u64, late: (f64, f64)) {
        let echo = convolve(reference, &room(200.0, 2));
        let noise = noise_below(&echo, 20.0, seed);
        let mut near = amplified(
            near,
            (10.0 * mean_square(&echo) / mean_square(near)).sqrt() as f32,
        );
        near[frames(2.0)..].fill(0.0);
        let mic = sum(&sum(&echo, &noise), &near);
        let (out, _) = feed(&mut Rig::new(PARTITIONS), reference, &mic);
        for second in 0..4 {
            let (start, end) = (second as f64, second as f64 + 1.0);
            let over = over_mic(&out, &mic, start, end);
            assert!(
                over <= 3.0,
                "over [{start}, {end}] {over} dB over the microphone"
            );
        }
        let left: Vec<f32> = out_span(&out, 2.0, 3.0, 0)
            .iter()
            .zip(out_span(&near, 2.0, 3.0, 0))
            .map(|(o, n)| o - n)
            .collect();
        let over = power_db(&left) - power_db(out_span(&noise, 2.0, 3.0, 0));
        assert!(over <= 20.0, "over [2, 3] {over} dB over the noise");
        let level = over_noise(&out, &noise, late.0, late.1, 0);
        assert!(level <= 1.5, "over {late:?} {level} dB over the noise");
    }

    #[test]
    fn a_near_end_through_the_start() {
        let len = scene_len(12.0);
        near_end_through_the_start(
            &white(len, REFERENCE_POWER, 53),
            &white(len, 1.0, 54),
            55,
            (10.0, 12.0),
        );
        let len = scene_len(16.0);
        near_end_through_the_start(
            &low_passed(len, REFERENCE_POWER, 56),
            &low_passed(len, 1.0, 57),
            58,
            (13.0, 16.0),
        );
    }

    #[test]
    fn a_start_measured_on_no_echo() {
        let len = scene_len(16.0);
        let rise = frames(2.0);
        let mut reference = white(len, REFERENCE_POWER, 59);
        for x in &mut reference[..rise] {
            *x *= 0.01;
        }
        let echo = convolve(&reference, &amplified(&room(200.0, 2), 0.1));
        let noise = white(len, mean_square(&echo[rise..]) / 100.0, 60);
        let mic = sum(&echo, &noise);
        let mut rig = Rig::new(PARTITIONS);
        let needed = rig.canceller.start_blocks() as usize;
        let mut outs = vec![vec![0.0; len]];
        let mut seen = Vec::new();
        rig.run(
            &reference,
            &[&mic],
            0,
            0..needed * BLOCK,
            &mut outs,
            &mut seen,
        );
        let variance = measured(rig.canceller.start());
        assert!(variance >= 0.25, "started at {variance}");
        rig.run(
            &reference,
            &[&mic],
            0,
            needed * BLOCK..len,
            &mut outs,
            &mut seen,
        );
        let out = &outs[0];
        for (start, end, most) in [(0.0, 1.0, 3.0), (1.0, 2.0, 3.0), (2.0, 3.0, 20.0)] {
            let over = over_mic(out, &mic, start, end);
            assert!(
                over <= most,
                "over [{start}, {end}] {over} dB over the microphone"
            );
        }
        for second in 4..16 {
            let (start, end) = (second as f64, second as f64 + 1.0);
            let over = over_mic(out, &mic, start, end);
            assert!(
                over <= 0.0,
                "over [{start}, {end}] {over} dB over the microphone"
            );
        }
        let late = over_noise(out, &noise, 14.0, 16.0, 0);
        assert!(late <= 1.5, "over [14, 16] {late} dB over the noise");
    }
}
