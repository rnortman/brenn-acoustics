//! Read and write access to a stream's frames, and the loops over their
//! pieces.

use crate::{Span, StreamKey};

/// Read access to frames of one stream, of element type `T`.
///
/// Channels are planar: a channel's frames are read as a slice of `T`. A
/// source whose storage is interleaved, or of another sample type, converts
/// where it retains.
///
/// Reading is in pieces: [`FrameSource::chunk`] returns a prefix of the span
/// asked for, so a ring can return up to its wrap. [`chunks`] loops over the
/// pieces. Nothing is allocated or copied by the trait.
///
/// One stream: [`FrameSource::held`] and every span given to
/// [`FrameSource::chunk`] are indices of frames of the clock of
/// [`FrameSource::stream`], in one epoch. Every channel of a frame is one
/// instant of that clock. A source holds a stream key and names no epoch:
/// glue holds the stream's clock in its [`crate::StreamClocks`] and the
/// clock's epoch beside it, and [`crate::Address`] is the full form. A source
/// holds frames of one epoch only.
pub trait FrameSource<T> {
    /// The stream these frames are of.
    fn stream(&self) -> StreamKey;
    /// Channels in a frame. Nothing of clocks.
    fn channels(&self) -> usize;
    /// The frames held now. One span, so it covers no loss of known length:
    /// every index in it is of a frame the source has. It may lie either side
    /// of a break, which the source does not mark; glue knows where the break
    /// is and hands no stage a span that crosses it.
    fn held(&self) -> Span;
    /// Frames of `channel` from `span.start()` on, in one piece: at least one
    /// frame and no more than the span, for a span that is not empty.
    ///
    /// # Panics
    ///
    /// On a channel not below `channels()` or a span not within `held()`.
    fn chunk(&self, channel: usize, span: Span) -> &[T];
}

/// Write access to frames of one stream, of element type `T`.
///
/// A stage that writes returns the [`Span`] it wrote: every channel of every
/// frame in it, and nothing outside it. Advancing a ring's head over that
/// span is its owner's.
///
/// A sink names no stream. Its indices are the indices of the stage's output
/// stream: the input's clock and epoch (convention 2), or the target clock's
/// for a stage that crosses clocks. A sink is not told of a break and does
/// nothing at one. What a stage writes when told of a discontinuity goes to
/// the sink at the indices of the frames before it.
pub trait FrameSink<T> {
    /// Channels in a frame. Nothing of clocks.
    fn channels(&self) -> usize;
    /// The frames that can be written now, in the output stream's indices.
    /// It is where frames may be written and not a claim about frames.
    fn room(&self) -> Span;
    /// Room for frames of `channel` from `span.start()` on, in one piece: at
    /// least one frame and no more than the span, for a span that is not
    /// empty.
    ///
    /// # Panics
    ///
    /// On a channel not below `channels()` or a span not within `room()`.
    fn chunk_mut(&mut self, channel: usize, span: Span) -> &mut [T];
}

/// The pieces of `span` of `channel` in `source`, in order; together they are
/// the span's frames.
///
/// Index arithmetic within one source, in its stream's indices; it compares
/// nothing across streams and does nothing at a break.
///
/// # Panics
///
/// As [`FrameSource::chunk`]; and, while iterating, when the source returns
/// a piece of no frames, or of more frames than remain, for frames that
/// remain, so a broken source cannot hang a stage.
pub fn chunks<'s, T: 's, S: FrameSource<T> + ?Sized>(
    source: &'s S,
    channel: usize,
    span: Span,
) -> impl Iterator<Item = &'s [T]> {
    Chunks {
        source,
        channel,
        rest: span,
        _element: core::marker::PhantomData,
    }
}

/// The iterator [`chunks`] returns.
struct Chunks<'s, T, S: ?Sized> {
    source: &'s S,
    channel: usize,
    rest: Span,
    _element: core::marker::PhantomData<fn() -> T>,
}

impl<'s, T: 's, S: FrameSource<T> + ?Sized> Iterator for Chunks<'s, T, S> {
    type Item = &'s [T];

    fn next(&mut self) -> Option<&'s [T]> {
        if self.rest.is_empty() {
            return None;
        }
        let piece = self.source.chunk(self.channel, self.rest);
        let taken = checked_piece(piece.len(), self.rest);
        self.rest = Span {
            start: self.rest.start + taken,
            end: self.rest.end,
        };
        Some(piece)
    }
}

/// Copy `frames` into `channel` of `sink`, at `start` on, across the sink's
/// pieces.
///
/// `start` is a frame index of the sink's stream, in one epoch. Index
/// arithmetic within one sink; it compares nothing across streams and does
/// nothing at a break.
///
/// # Panics
///
/// As [`FrameSink::chunk_mut`] for the span `frames` covers; when that span
/// would end past `u64::MAX`; and when the sink returns a piece of no frames,
/// or of more frames than remain, for frames that remain.
pub fn write<T: Copy, S: FrameSink<T> + ?Sized>(
    sink: &mut S,
    channel: usize,
    start: u64,
    frames: &[T],
) {
    let end = u64::try_from(frames.len())
        .ok()
        .and_then(|len| start.checked_add(len))
        .expect("the frames written end past u64::MAX");
    let mut from = frames;
    fill_pieces(sink, channel, Span { start, end }, |piece| {
        let (now, later) = from.split_at(piece.len());
        piece.copy_from_slice(now);
        from = later;
    });
}

/// Write `value(i)` to frame `span.start() + i` of `channel` of `sink`, for
/// every frame of `span` in order, across the sink's pieces: for a stage that
/// computes its output frame by frame.
///
/// Index arithmetic within one sink, in its stream's indices; it compares
/// nothing across streams and does nothing at a break.
///
/// # Panics
///
/// As [`FrameSink::chunk_mut`] for `span`; and when the sink returns a piece
/// of no frames, or of more frames than remain, for frames that remain.
pub fn write_with<T, S: FrameSink<T> + ?Sized>(
    sink: &mut S,
    channel: usize,
    span: Span,
    mut value: impl FnMut(usize) -> T,
) {
    let mut i = 0;
    fill_pieces(sink, channel, span, |piece| {
        for y in piece {
            *y = value(i);
            i += 1;
        }
    });
}

/// Hands `fill` each piece of `span` of `channel` in `sink`, in order.
fn fill_pieces<T, S: FrameSink<T> + ?Sized>(
    sink: &mut S,
    channel: usize,
    span: Span,
    mut fill: impl FnMut(&mut [T]),
) {
    let mut rest = span;
    while !rest.is_empty() {
        let piece = sink.chunk_mut(channel, rest);
        let taken = checked_piece(piece.len(), rest);
        fill(piece);
        rest = Span {
            start: rest.start + taken,
            end: rest.end,
        };
    }
}

/// The frames a piece of `len` covers of the span `rest`, which is not empty;
/// panics on a piece the contract does not allow.
fn checked_piece(len: usize, rest: Span) -> u64 {
    let taken = len as u64;
    assert!(taken > 0, "a piece of no frames for {rest:?}");
    assert!(
        taken <= rest.len(),
        "a piece of {taken} frames for {rest:?}"
    );
    taken
}
