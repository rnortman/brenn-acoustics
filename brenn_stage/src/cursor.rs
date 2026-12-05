//! A stage's place in its input, and the refusals every stage makes of a span
//! before it changes anything.

use crate::saved::{Put, Refused, Take};
use crate::{FrameSink, FrameSource, Span};
use core::fmt;

/// Why a span was refused: it does not continue, it is not held, or there is
/// no room to write what it completes.
///
/// Every index and span in it is of frames of the clock of the stream the
/// refused call was about, in one epoch; it names no stream and no epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanError {
    /// A span does not start where the last one consumed ended. It is what a
    /// stage answers to a span after a loss of known length its caller has
    /// not stated. A break is not seen here: the index does not advance
    /// across one, so the first span after it starts where the last ended
    /// and passes. Telling a stage of a break is its caller's alone.
    NotContinuous { expected: u64, got: u64 },
    /// A source does not hold the span asked for.
    NotHeld { asked: Span, held: Span },
    /// A sink has no room for the frames to be written.
    NoRoom { asked: Span, room: Span },
}

impl fmt::Display for SpanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SpanError::NotContinuous { expected, got } => {
                write!(f, "a span from frame {got} where frame {expected} is next")
            }
            SpanError::NotHeld { asked, held } => {
                write!(f, "frames {asked} asked for where {held} are held")
            }
            SpanError::NoRoom { asked, room } => {
                write!(f, "frames {asked} to write where there is room for {room}")
            }
        }
    }
}

impl std::error::Error for SpanError {}

/// Where a stage is in its input: convention 6 as a value.
///
/// A new cursor is unanchored, with [`Cursor::end`] at 0. Unanchored, any
/// span is accepted; anchored, only one that starts at [`Cursor::end`].
///
/// A place in one stream: its indices count frames of that stream's clock in
/// one epoch. It assumes every span it is given is of that one stream in one
/// epoch; it holds no stream key and compares none. Its owner calls
/// [`Cursor::lost`] for any frames it will not be given, a loss of known
/// length, a break or a new epoch of the same stream alike: the end is kept,
/// and the next span may start anywhere, earlier indices included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cursor {
    end: u64,
    anchored: bool,
}

impl Default for Cursor {
    fn default() -> Cursor {
        Cursor::new()
    }
}

impl Cursor {
    /// An unanchored cursor at frame 0.
    pub const fn new() -> Cursor {
        Cursor {
            end: 0,
            anchored: false,
        }
    }

    /// Refuses `span` with [`SpanError::NotContinuous`] when the cursor is
    /// anchored and `span` does not start at [`Cursor::end`].
    pub fn check(&self, span: Span) -> Result<(), SpanError> {
        if self.anchored && span.start() != self.end {
            return Err(SpanError::NotContinuous {
                expected: self.end,
                got: span.start(),
            });
        }
        Ok(())
    }

    /// Records `span` as consumed: anchors the cursor and moves its end to
    /// the span's.
    pub fn advance(&mut self, span: Span) {
        self.anchored = true;
        self.end = span.end();
    }

    /// States a discontinuity: un-anchors the cursor and keeps its end, the
    /// frame after the last one consumed. For any frames the cursor's owner
    /// will not be given: a loss of known length, a break or a new epoch. It
    /// takes no index.
    pub fn lost(&mut self) {
        self.anchored = false;
    }

    /// Whether a span has been consumed since the cursor was made or last
    /// told of a discontinuity.
    pub fn anchored(&self) -> bool {
        self.anchored
    }

    /// The frame after the last one consumed; 0 before anything is.
    pub fn end(&self) -> u64 {
        self.end
    }

    /// Saves the cursor after its mark: its end and whether it is anchored,
    /// as [`saved`](crate::saved) states.
    ///
    /// The end is an index of the stream the cursor was fed, in the epoch it
    /// was counting in; the bytes name neither.
    pub fn save(&self, put: &mut Put<'_>) {
        put.mark(CURSOR_MARK);
        put.u64(self.end);
        put.bool(self.anchored);
    }

    /// Restores a cursor [`Cursor::save`] saved. Refuses another mark, bytes
    /// that end early and an anchor byte other than 0 or 1, changing nothing.
    ///
    /// Restored anchored, the cursor accepts next only a span from its end:
    /// its owner hands it the same stream in the same epoch from there, or
    /// calls [`Cursor::lost`] first.
    pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused> {
        let mut ahead = take.clone();
        ahead.mark(CURSOR_MARK)?;
        let end = ahead.u64()?;
        let anchored = ahead.bool("anchor")?;
        *take = ahead;
        *self = Cursor { end, anchored };
        Ok(())
    }
}

/// [`Cursor`]'s mark in saved bytes.
const CURSOR_MARK: u32 = u32::from_le_bytes(*b"cur1");

/// Refuses `span` with [`SpanError::NotHeld`] when `source` does not hold it.
///
/// It compares `span` with what one source holds, in that stream's indices.
/// It does not compare two streams and cannot see whether two sources share
/// a clock. It sees indices only: a span that crosses a break passes it, and
/// keeping such a span from a stage is glue's.
pub fn check_held<T, S: FrameSource<T> + ?Sized>(source: &S, span: Span) -> Result<(), SpanError> {
    let held = source.held();
    if !held.contains(&span) {
        return Err(SpanError::NotHeld { asked: span, held });
    }
    Ok(())
}

/// Refuses `span` with [`SpanError::NoRoom`] when `sink` has no room for it.
/// An empty span is accepted whatever the room.
///
/// It compares `span` with the room of one sink, in the indices of the
/// stage's output stream. It does not compare two streams and cannot see
/// whether a sink and a source share a clock. It sees indices only: a span
/// that crosses a break passes it, and keeping such a span from a stage is
/// glue's.
pub fn check_room<T, S: FrameSink<T> + ?Sized>(sink: &S, span: Span) -> Result<(), SpanError> {
    let room = sink.room();
    if !span.is_empty() && !room.contains(&span) {
        return Err(SpanError::NoRoom { asked: span, room });
    }
    Ok(())
}
