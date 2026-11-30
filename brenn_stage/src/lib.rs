//! The stage protocol: the vocabulary a stage of an audio pipeline is written
//! in, and the conventions a stage follows, so that any glue can call any
//! stage.
//!
//! A *stage* is a library function over audio: an echo canceller, a beam, a
//! detector. It does no I/O. A *stream* is a run of frames, a frame being one
//! instant across the stream's channels; a frame's index in its stream is its
//! position, counted from wherever the stream's owner starts counting. *Glue*
//! is the thin code that makes a pipeline out of stages.
//!
//! The crate holds:
//!
//! - [`Span`]: a half-open run of frame indices; [`StreamKey`]: which stream.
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
//!
//! There is no stage trait, no registry, no scheduler, no transport and no
//! sample type: the crate is a vocabulary, and nothing in it calls a stage.
//!
//! # Conventions
//!
//! 1. Bulk data is a stream's frames: what a [`Span`] indexes. It reaches a
//!    stage through [`FrameSource`] and leaves through [`FrameSink`], and by
//!    no other route. A stage reads only the span it is called with. A
//!    stage's parameters and priors are not bulk data, whatever their size:
//!    they are set and read through operations on its state, which may take
//!    and fill slices.
//! 2. A stream derived from another keeps its indices: output frame `n`
//!    describes input frame `n`.
//! 3. A stage's state is a value its caller owns: created fresh, passed in on
//!    every call, `Clone`, and a clone is a snapshot that continues exactly as
//!    the original would. A resource such as a model session is passed
//!    separately and is not state.
//! 4. Everything that is not bulk data is a [`Message`], stamped with the
//!    stream and span it describes. A message never carries bulk data; it
//!    names a stream and a span. A stage that must run without allocating
//!    gives its messages plain `Copy` bodies and states the most messages a
//!    call can emit; that is such a stage's property and not a rule for
//!    messages.
//! 5. A stage reads no clock. Within a stream the frame index is the clock.
//! 6. A stage consumes spans in order. The first span after it is created, or
//!    after its caller states a discontinuity, anchors it; a span that does
//!    not start where the last ended is refused; each stage names the
//!    operation by which a caller states a discontinuity. A refusal changes
//!    nothing.
//! 7. A stage states its [`Timing`].
//! 8. A stage knows no other stage and no pipeline.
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

// TODO(stage-state-serialisation): convention 3 makes a stage's state a
// value that can be cloned, but no state can be written to bytes or
// restored from them.

mod cursor;
mod frames;
mod pieces;
mod planar;
#[cfg(test)]
mod tests;

pub use cursor::{Cursor, SpanError, check_held, check_room};
pub use frames::{FrameSink, FrameSource, chunks, write, write_with};
pub use pieces::Pieces;
pub use planar::{Planar, PlanarError, PlanarMut};

use core::fmt;

/// A half-open run of frame indices, `[start, end)`.
///
/// Its fields are private, so a span whose end is before its start cannot be
/// built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    start: u64,
    end: u64,
}

impl Span {
    /// The span `[start, end)`; `None` when `end` is before `start`.
    pub fn new(start: u64, end: u64) -> Option<Span> {
        (start <= end).then_some(Span { start, end })
    }

    /// The `len` frames from `start`; `None` when they would end past
    /// `u64::MAX`.
    pub fn from_len(start: u64, len: u64) -> Option<Span> {
        let end = start.checked_add(len)?;
        Some(Span { start, end })
    }

    /// The first frame in the span, or where an empty span sits.
    pub fn start(&self) -> u64 {
        self.start
    }

    /// The frame after the last one in the span.
    pub fn end(&self) -> u64 {
        self.end
    }

    /// Frames in the span.
    pub fn len(&self) -> u64 {
        self.end - self.start
    }

    /// Whether the span holds no frame.
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }

    /// Whether every frame of `other` is in this span and `other` lies within
    /// it: an empty `other` is contained when it sits from this span's start
    /// to its end, both included.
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

/// Which stream frames or a message are of. Opaque to a stage: glue assigns
/// the numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamKey(pub u32);

/// Something a stage says that is not bulk data, stamped with the stream and
/// the span of it the body describes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Message<B> {
    /// The stream the body is about.
    pub stream: StreamKey,
    /// The frames of that stream the body is about.
    pub span: Span,
    /// What is said.
    pub body: B,
}

/// Where a stage puts its messages.
///
/// `emit` cannot fail: a sink that drops a message accounts for it itself.
/// Glue passes a closure; a framework implements the trait for its publisher.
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timing {
    /// Once a stage has consumed input through frame `b`, everything it puts
    /// out, frames and messages, covers through at least `b - lag`.
    pub lag: u64,
    /// The frames before a span that a stage must have consumed, since it was
    /// created or last told of a discontinuity, for its output on that span to
    /// be what an earlier start would have given. A stage whose output never
    /// becomes independent of its start says in its own documentation which
    /// state the figure is for.
    pub context: u64,
}
