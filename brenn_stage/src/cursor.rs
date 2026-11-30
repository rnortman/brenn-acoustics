//! A stage's place in its input, and the refusals every stage makes of a span
//! before it changes anything.

use crate::{FrameSink, FrameSource, Span};
use core::fmt;

/// Why a span was refused: it does not continue, it is not held, or there is
/// no room to write what it completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanError {
    /// A span does not start where the last one consumed ended.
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
    /// frame after the last one consumed.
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
}

/// Refuses `span` with [`SpanError::NotHeld`] when `source` does not hold it.
pub fn check_held<T, S: FrameSource<T> + ?Sized>(source: &S, span: Span) -> Result<(), SpanError> {
    let held = source.held();
    if !held.contains(&span) {
        return Err(SpanError::NotHeld { asked: span, held });
    }
    Ok(())
}

/// Refuses `span` with [`SpanError::NoRoom`] when `sink` has no room for it.
/// An empty span is accepted whatever the room.
pub fn check_room<T, S: FrameSink<T> + ?Sized>(sink: &S, span: Span) -> Result<(), SpanError> {
    let room = sink.room();
    if !span.is_empty() && !room.contains(&span) {
        return Err(SpanError::NoRoom { asked: span, room });
    }
    Ok(())
}
