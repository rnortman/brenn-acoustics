//! Acoustics algorithms for microphone arrays, free of I/O and of any
//! hardware dependency.
//!
//! Every function here takes samples and returns results: nothing reads or
//! writes a file, a device or the network. Samples are plain scalar `f32`.
//!
//! **Clocks.** A frame is one count of a stream's sample clock, in the sense
//! of `brenn_stage`'s documentation. Every length, delay and lag in the crate
//! is in frames of the clock of the stream it is applied to. The crate reads
//! no rate: each figure in hertz or seconds in its documentation is at a
//! nominal 16 kHz. The stages on the protocol state their clock assumptions
//! in their own documentation. The slice modules, [`echo`], [`filter`] and
//! [`delay`], take signals with no key and no index: two slices handed to one
//! call are taken as one clock, one epoch, index for index.
//!
//! - [`activity`]: whether one channel of a stream holds signal, block by
//!   block: each block's mean square and whether it is above a floor
//!   ([`activity::Activity`]), a stage on the stage protocol.
//! - [`delay`]: the delay between two channels, to a fraction of a frame
//!   ([`delay::gcc_phat`]), and where the echo of a reference sits in a
//!   microphone, in whole frames ([`delay::reference_delay`]).
//! - [`echo`]: a per-microphone echo canceller, fed in blocks
//!   ([`echo::Canceller`]).
//! - [`kalman_echo`]: an echo canceller for several microphones against one
//!   reference, with one gain shared by all of them, that reports each block
//!   ([`kalman_echo::KalmanCanceller`]). It is a stage on the stage protocol,
//!   the `brenn_stage` crate: it reads and writes frames through
//!   `brenn_stage::FrameSource` and `brenn_stage::FrameSink` and reports
//!   through messages.
//! - [`filter`]: a high-pass to put ahead of either ([`filter::HighPass`]).
//! - [`level`]: a channel's mean square over a span of a frame source
//!   ([`level::mean_square`]), a stage without state on the stage protocol.
//!
// TODO(stages-not-on-protocol-echo-filter-delay): move these onto the
// stage protocol and remove the sentence below.
//! [`echo`], [`filter`] and [`delay`] take and return plain slices.
//!
//! [`delay`], [`echo`] and [`filter`] compose as follows; [`kalman_echo`]
//! composes as its own documentation says. High-pass the reference and each
//! microphone, one [`filter::HighPass`] each. Find the delay once, with
//! [`delay::reference_delay`] over a span in which the reference sounds.
//! Pass its `frames`, or 0 when it is negative, as the `echo_delay` of one
//! [`echo::Canceller`] per microphone; an echo leading its reference by no
//! more than the canceller's `lead` is covered by the lead taps. Lay each
//! output over its microphone by [`echo::Canceller::output_lag`].
//!
//! For a line of microphones:
//!
//! - [`array`]: the line's geometry ([`array::LineArray`]) and the
//!   conventions every multi-microphone stage on it shares: the microphones
//!   as the channels of one frame source, and how a direction is measured.
//! - [`beam`]: three stages on the stage protocol. Delay-and-sum beams whose
//!   angles can be set at any time ([`beam::FixedBeams`]); a decision, from
//!   direction readings, of which beam of a fixed set the dominant source is
//!   on ([`beam::Selector`]); and one channel on one beam of a fixed set,
//!   moved with a fade when it is told ([`beam::SelectedBeam`]).
//! - [`doa`]: the direction of the dominant source, read at a fixed
//!   interval and reported as messages stamped with the frames each reading
//!   describes ([`doa::Direction`]), a stage on the stage protocol.

pub mod activity;
pub mod array;
pub mod beam;
pub mod delay;
pub mod doa;
pub mod echo;
mod fft;
pub mod filter;
pub mod kalman_echo;
pub mod level;
mod stage_io;
#[cfg(test)]
mod test_signals;
