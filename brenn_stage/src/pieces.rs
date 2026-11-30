//! A source or sink that hands out the frames of another in short pieces.

use crate::{FrameSink, FrameSource, Span, StreamKey};

/// A source or sink that hands out pieces of at most `most` frames of the one
/// it wraps, breaking at multiples of `most` in the stream's indices, as a
/// ring wraps.
///
/// It serves to drive a stage through the pieces a ring would hand it, and
/// to adapt a source or sink to a stage that must be fed in short pieces.
/// With `most` at `u64::MAX` it cuts nothing. It allocates nothing.
///
/// It keeps the wrapped stream's key, clock and epoch, and `most` is a count
/// of frames. Its cuts are not breaks, and it does nothing at one: it holds
/// what the wrapped source or sink holds.
#[derive(Clone, Debug)]
pub struct Pieces<S> {
    inner: S,
    most: u64,
}

impl<S> Pieces<S> {
    /// `inner` in pieces of at most `most` frames.
    ///
    /// # Panics
    ///
    /// On a `most` of 0.
    pub fn new(inner: S, most: u64) -> Pieces<S> {
        assert!(most > 0, "pieces of no frames");
        Pieces { inner, most }
    }

    /// The first piece of `span`: up to the next multiple of `most`.
    fn cut(&self, span: Span) -> Span {
        let to_break = self.most - span.start() % self.most;
        let end = span.end().min(span.start().saturating_add(to_break));
        Span::new(span.start(), end).expect("a piece ends within its span")
    }
}

impl<T, S: FrameSource<T>> FrameSource<T> for Pieces<S> {
    fn stream(&self) -> StreamKey {
        self.inner.stream()
    }
    fn channels(&self) -> usize {
        self.inner.channels()
    }
    fn held(&self) -> Span {
        self.inner.held()
    }
    fn chunk(&self, channel: usize, span: Span) -> &[T] {
        self.inner.chunk(channel, self.cut(span))
    }
}

impl<T, S: FrameSink<T>> FrameSink<T> for Pieces<S> {
    fn channels(&self) -> usize {
        self.inner.channels()
    }
    fn room(&self) -> Span {
        self.inner.room()
    }
    fn chunk_mut(&mut self, channel: usize, span: Span) -> &mut [T] {
        let span = self.cut(span);
        self.inner.chunk_mut(channel, span)
    }
}
