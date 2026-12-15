//! The stage protocol: the vocabulary a stage of an audio pipeline is written
//! in, and the conventions a stage follows, so that any glue can call any
//! stage.
//!
//! A *stage* is a library function over audio: an echo canceller, a beam, a
//! detector. It does no I/O. A *stream* is a run of frames, a frame being one
//! instant across the stream's channels; a frame's index is the count of its
//! stream's clock in one epoch (see **Clocks**). *Glue* is the thin code that
//! makes a pipeline out of stages.
//!
//! The crate holds:
//!
//! - [`Span`]: a half-open run of frame indices; [`StreamKey`]: which stream.
//! - [`ClockId`], [`EpochId`], [`ClockSpec`] and [`Address`]: which clock,
//!   which epoch, a clock's description and the full address of a span;
//!   [`Addressed`], a message's body under its full address; and
//!   [`StreamClocks`], the table in which glue holds which clock each stream
//!   is on. These are glue's; no stage takes them.
//! - [`FrameSource`] and [`FrameSink`]: read and write access to a stream's
//!   frames, in pieces, whatever holds them: a ring, a window of blocks, plain
//!   slices. [`chunks`], [`write`] and [`write_with`] walk the pieces.
//! - [`Planar`] and [`PlanarMut`]: the source and the sink over slices the
//!   caller already holds. [`Pieces`]: a source or sink handed out in short
//!   pieces, as a ring would.
//! - [`Cursor`], [`check_held`], [`check_room`] and [`SpanError`]: the
//!   checks every stage makes of a span before it changes anything.
//! - [`Message`]: what a stage says, stamped with the stream and span it is
//!   about, and [`MessageSink`], where a stage says it.
//! - [`Timing`]: a stage's delay and look-back, in frames.
//! - [`saved`]: the rules by which a state is saved to bytes and restored,
//!   and [`saved::Put`] and [`saved::Take`], which write and read them.
//!
//! There is no stage trait, no registry, no scheduler, no transport and no
//! sample type: the crate is a vocabulary, and nothing in it calls a stage.
//!
//! # Clocks
//!
//! - **Clock.** Something that counts: a sample clock counts frames, a
//!   host's monotonic clock counts microseconds. It has an identity
//!   ([`ClockId`]), stable across reboots of the device or host the clock is
//!   on and across restarts of the process that reads it, and a nominal rate
//!   in counts per second ([`ClockSpec`]). Two clocks on different
//!   oscillators drift against each other; two clocks may share an
//!   oscillator and still be two clocks, when they start at different
//!   moments.
//! - **Epoch.** One start of whatever began the count. A clock restarts its
//!   count in each epoch. An epoch has an identity ([`EpochId`]), 64 random
//!   bits minted where counting starts, needing no storage, no host and no
//!   wall clock. Whoever first sees an epoch's identity records its own wall
//!   time beside it.
//! - **Stream.** A run of frames on one clock. Many streams may be on one
//!   clock. A stream's key ([`StreamKey`]) is stable across reboots, and so
//!   across restarts of the process that assigns it: the assignment is the
//!   same afterwards. A frame's index is the count of its stream's clock in
//!   one epoch, and **a frame's full address is (stream, epoch, index)**.
//! - **Break.** A point on a clock where an unknown number of counts went
//!   missing. The epoch does not change, the index carries on and every index
//!   stays unique; across a break the index no longer measures elapsed time,
//!   so an offset to any other clock has to be found again, and the rate is
//!   not affected. A loss of known length is not a break: the index skips by
//!   that length and still tracks time, and the indices skipped are of no
//!   frame. A break is of a clock, so of every stream on it; a loss of known
//!   length may be of one stream alone (a writer that dropped frames it had
//!   been given).
//!
//! Where each part of an address is held: a stage is handed stream keys and
//! spans and never an epoch or a clock. Glue holds, in a [`StreamClocks`],
//! which clock each stream is on, and beside it, in a [`ClockEpochs`], the
//! identity of the epoch of each clock whose frames it holds. Glue gives a span its full address, an
//! [`Address`], and a message its full address as an [`Addressed`], when it
//! leaves the memory the indices mean something in: a record, a wire.
//!
//! # Conventions
//!
//! 1. Bulk data is a stream's frames: what a [`Span`] indexes. Frames reach a
//!    stage through [`FrameSource`] and leave through [`FrameSink`]; the
//!    transform of a block of frames crosses as convention 10 says; and bulk
//!    data crosses by no other route. A stage reads only the span it is
//!    called with. A stage's parameters and priors are not bulk data,
//!    whatever their size: they are set and read through operations on its
//!    state, which may take and fill slices.
//! 2. A stage's output stream is on its input's clock, in its input's epoch,
//!    and keeps its indices: output frame `n` describes input frame `n`. A
//!    stage that crosses clocks is the one exception and is a different kind
//!    of stage (convention 9).
//! 3. A stage's state is a value its caller owns: created fresh, passed in on
//!    every call, `Clone`, and a clone is a snapshot that continues exactly as
//!    the original would. A resource such as a model session is passed
//!    separately and is not state. A state may also be saved to bytes and
//!    restored from them into a state built from the same configuration,
//!    which then continues exactly as the saved one would: an option a state
//!    type implements where it makes sense, by the rules of [`saved`].
//! 4. Everything that is not bulk data is a [`Message`], stamped with the
//!    stream and span it describes. A message never carries bulk data; it
//!    names a stream and a span. A stage that must run without allocating
//!    gives its messages plain `Copy` bodies and states the most messages a
//!    call can emit; that is such a stage's property and not a rule for
//!    messages.
//! 5. A stage reads no clock. A span's indices count frames of its stream's
//!    clock in one epoch. Every stream handed to one call with one span is on
//!    one clock, in one epoch: that is glue's to hold, and a stage does not
//!    check it. Glue has the clock from its [`StreamClocks`]; it has the epoch
//!    by handing one call only sources that hold frames of the current epoch
//!    of that clock (a source holds frames of one epoch only). A stage reads
//!    no rate: a length it states is in frames, and a figure in hertz in its
//!    documentation is at a stated nominal rate.
//! 6. A stage consumes spans in order. The first span after it is created, or
//!    after its caller states a discontinuity, anchors it; a span that does
//!    not start where the last ended is refused; each stage names the
//!    operation by which a caller states a discontinuity. A refusal changes
//!    nothing. That refusal catches an unstated loss of known length and
//!    never a break: the index does not advance across a break, so the span
//!    after one starts where the last ended, and only glue can tell the stage
//!    of it. The span a stage is called with is a run of frames that are
//!    all there, in order: no break lies inside it, and no index in it is of
//!    a frame that was lost. A break, or a loss of known length, falls
//!    between two spans. The discontinuity operation is for any frames the
//!    stage will not be given: a loss of known length, a break, the start of
//!    a new epoch, or frames glue chooses not to hand it. Whether a loss was
//!    of known length matters to clocks (an offset to another clock survives
//!    the one and not the other) and not to the stage, which is told the same
//!    thing in each case. A stage with several inputs is handed one span for
//!    all of them and so has one discontinuity operation: a span in which any
//!    one input's frames are missing cannot be handed to it. What glue does
//!    about such a span (states the discontinuity, or supplies the missing
//!    input as a stream of its own making) is glue's and is not fixed by the
//!    conventions. The operation takes no index; what it writes or emits
//!    belongs to the side before it. What a source holds, as distinct from
//!    the span of a call, may lie either side of a break, since indices stay
//!    unique across one; glue is what knows where the break is.
//! 7. A stage states its [`Timing`].
//! 8. A stage knows no other stage and no pipeline.
//! 9. A stage that crosses clocks takes a span per input and has a
//!    discontinuity operation per input. Its output is one stream on one
//!    clock, the target's, and does not keep any input's indices; it says
//!    which clock its output is on. The relation between the clocks that it
//!    applied at each span is its output's provenance, and a record of its
//!    output holds it. A stage of this kind is how a stream on one clock
//!    reaches a stage whose other inputs are on another; no argument of a
//!    single-clock stage does it. None exists yet.
//! 10. A stage may hand out, or take, the transform of a block of a stream's
//!     frames. It is bulk data of a second kind, and is not a message. It is
//!     stamped with the stream and the span of the frames it was computed
//!     from, on that stream's clock, in that stream's epoch; it names no
//!     epoch, as a message names none. It is lent for the length of one call:
//!     a taker keeps only what it copies. A producer hands each block it
//!     completes once, in order, to a function its caller passes; it states
//!     where a block is handed relative to the block's frames and messages,
//!     and that it hands nothing for frames its discontinuity operation
//!     flushes or drops. A producer that must run without allocating owns
//!     the memory it lends from its creation and states the most blocks a
//!     call hands; that is such a producer's property and not a rule for
//!     transforms. A quantity per bin that describes the same block, a power
//!     for one, may be handed beside the transform under the same lending. A
//!     taker consumes blocks in order as convention 6 says of spans: a block
//!     that does not start where the last ended is refused, a refusal changes
//!     nothing, and the taker has a discontinuity operation. The type that
//!     carries a transform is the algorithm crate's, since this crate has no
//!     sample type.
//!
//! A stage checks its sources' [`FrameSource::channels`] and
//! [`FrameSource::held`], and its sink's [`FrameSink::room`], before it
//! changes anything, and refuses with its own error; reading and writing in
//! pieces then cannot fail part-way.
//!
//! A stage keeps its place in its input with a [`Cursor`], checks a span with
//! [`Cursor::check`], [`check_held`] and [`check_room`], and wraps the
//! [`SpanError`] they return in one variant of its own error, whose text is
//! the span error's.
//!
//! Glue owns the frames a pipeline retains, holds the stages' states, calls
//! the stages in a fixed order and routes their messages. It holds no
//! decision: a decision is a stage's.

// TODO(clock-crossing-resampler-stage): convention 9 describes a stage that
// crosses clocks, and none exists.

mod clock;
mod cursor;
mod frames;
mod pieces;
mod planar;
pub mod saved;
#[cfg(test)]
mod tests;

pub use clock::{
    Address, Addressed, ClockEpochs, ClockError, ClockId, ClockSpec, EpochId, StreamClocks,
};
pub use cursor::{Cursor, SpanError, check_held, check_room};
pub use frames::{FrameSink, FrameSource, chunks, write, write_with};
pub use pieces::Pieces;
pub use planar::{Planar, PlanarError, PlanarMut};

use core::fmt;

/// A half-open run of frame indices, `[start, end)`.
///
/// Its fields are private, so a span whose end is before its start cannot be
/// built.
///
/// A span is bare indices: frames of a stream's clock, in one epoch, of
/// whichever stream it is used with. It names no stream and no epoch: glue
/// holds the stream's clock in its [`StreamClocks`] and the clock's epoch
/// beside it, and [`Address`] is the full form. The type cannot tell whether
/// a break or a loss lies inside it: the rule is on its use, and the span of
/// a stage's call holds neither (convention 6). Its operations are index
/// arithmetic and do nothing at a break.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    start: u64,
    end: u64,
}

impl Span {
    /// The span `[start, end)`; `None` when `end` is before `start`. The
    /// indices are taken as given, of one stream's clock in one epoch.
    pub fn new(start: u64, end: u64) -> Option<Span> {
        (start <= end).then_some(Span { start, end })
    }

    /// The `len` indices from `start`; `None` when they would end past
    /// `u64::MAX`.
    pub fn from_len(start: u64, len: u64) -> Option<Span> {
        let end = start.checked_add(len)?;
        Some(Span { start, end })
    }

    /// The first index in the span, or where an empty span sits.
    pub fn start(&self) -> u64 {
        self.start
    }

    /// The index after the last one in the span.
    pub fn end(&self) -> u64 {
        self.end
    }

    /// Indices in the span: a count of frames where no loss of known length
    /// lies inside, and a duration only at the clock's rate and only where no
    /// break lies inside.
    pub fn len(&self) -> u64 {
        self.end - self.start
    }

    /// Whether the span holds no index.
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }

    /// Whether every index of `other` is in this span and `other` lies within
    /// it: an empty `other` is contained when it sits from this span's start
    /// to its end, both included. It compares indices only, and assumes both
    /// spans are of one stream in one epoch.
    pub fn contains(&self, other: &Span) -> bool {
        self.start <= other.start && other.end <= self.end
    }
}

impl fmt::Display for Span {
    /// `[start, end)`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}, {})", self.start, self.end)
    }
}

/// Which stream frames or a message are of, and through glue's
/// [`StreamClocks`] which clock.
///
/// Opaque to a stage: glue assigns the numbers, and a stage compares no two
/// keys. A key is stable across reboots, and across restarts of the process
/// that assigns it: the assignment is the same afterwards. It names no epoch,
/// and a break or a new epoch does not change it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamKey(pub u32);

/// Something a stage says that is not bulk data, stamped with the stream and
/// the span of it the body describes.
///
/// The span is of frames of the stream's clock, in one epoch. The envelope
/// names no epoch: glue holds it beside its [`StreamClocks`], and a message
/// that leaves the memory its indices mean something in becomes an
/// [`Addressed`] by [`Message::addressed`]. A message a stage emits covers no
/// break: the stage is told of each one, and what it emits there belongs to
/// the side before. The envelope itself does not check that, and does nothing
/// at a break. A message is about a stream; one about no stream has no
/// envelope here.
// TODO(clock-relation-and-event-bodies): a relation between two clocks, and
// the events it is computed from, some of which are about no stream, have no
// message body and may not fit this envelope.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Message<B> {
    /// The stream the body is about.
    pub stream: StreamKey,
    /// The frames of that stream the body is about: indices of its clock in
    /// one epoch.
    pub span: Span,
    /// What is said: what its type says. The envelope assumes nothing of it.
    pub body: B,
}

impl<B> Message<B> {
    /// The message under its full address: its stream, `epoch` and its span,
    /// with its body.
    ///
    /// `epoch` is the epoch of the message's stream's clock when the message
    /// was emitted, which glue holds beside its [`StreamClocks`]; it is not
    /// checked. No index changes.
    pub fn addressed(self, epoch: EpochId) -> Addressed<B> {
        Addressed {
            address: Address {
                stream: self.stream,
                epoch,
                span: self.span,
            },
            body: self.body,
        }
    }
}

/// Where a stage puts its messages.
///
/// `emit` cannot fail: a sink that drops a message accounts for it itself.
/// Glue passes a closure; a framework implements the trait for its publisher.
///
/// A sink carries no index, key or rate of its own and assumes nothing of
/// clocks: messages of several streams and clocks may pass through one sink.
pub trait MessageSink<M> {
    /// Take one message.
    fn emit(&mut self, message: M);
}

impl<M, F: FnMut(M)> MessageSink<M> for F {
    fn emit(&mut self, message: M) {
        self(message)
    }
}

/// A stage's delay and look-back, in frames.
///
/// Both figures are counts of frames of the clock of the stage's input
/// stream, in one epoch; a duration only at that clock's rate, which the
/// stage does not read. After a break the figures hold again from the next
/// anchor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timing {
    /// Once a stage has consumed input through frame `b`, everything it puts
    /// out, frames and messages, covers through at least `b - lag`: index
    /// arithmetic on the input's clock.
    pub lag: u64,
    /// The frames before a span that a stage must have consumed, since it was
    /// created or last told of a discontinuity, for its output on that span to
    /// be what an earlier start would have given. A stage whose output never
    /// becomes independent of its start says in its own documentation which
    /// state the figure is for.
    pub context: u64,
}
