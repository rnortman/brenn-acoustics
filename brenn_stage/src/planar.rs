//! The source and the sink over slices the caller already holds.

use crate::{FrameSink, FrameSource, Span, StreamKey};

/// Why [`Planar::new`] or [`PlanarMut::new`] refused its slices.
///
/// `Overflow::first` is a frame index of the stream's clock in one epoch;
/// `len` and the lengths are counts of frames. Nothing else of clocks: a
/// refusal is of a construction and has nothing to do at a break.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanarError {
    /// The channels are not all of one length.
    ChannelLengths {
        /// The first channel's length.
        first: usize,
        /// The channel whose length differs.
        channel: usize,
        /// Its length.
        len: usize,
    },
    /// The frames would end past `u64::MAX`.
    Overflow {
        /// The first frame's index.
        first: u64,
        /// Frames in each channel.
        len: usize,
    },
}

impl core::fmt::Display for PlanarError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            PlanarError::ChannelLengths {
                first,
                channel,
                len,
            } => write!(
                f,
                "channel {channel} holds {len} frames where channel 0 holds {first}"
            ),
            PlanarError::Overflow { first, len } => {
                write!(f, "{len} frames from frame {first} end past u64::MAX")
            }
        }
    }
}

impl std::error::Error for PlanarError {}

/// The span `len` frames from `first` cover, refusing channels of different
/// lengths and a span past `u64::MAX`. No channel at all covers no frame.
fn covered(first: u64, lens: impl Iterator<Item = usize>) -> Result<Span, PlanarError> {
    let mut lens = lens.enumerate();
    let len = match lens.next() {
        None => 0,
        Some((_, len)) => {
            if let Some((channel, other)) = lens.find(|&(_, other)| other != len) {
                return Err(PlanarError::ChannelLengths {
                    first: len,
                    channel,
                    len: other,
                });
            }
            len
        }
    };
    let end = u64::try_from(len)
        .ok()
        .and_then(|n| first.checked_add(n))
        .ok_or(PlanarError::Overflow { first, len })?;
    Ok(Span { start: first, end })
}

/// The range of a channel's slice that `span`, within `whole`, covers.
fn range(whole: Span, span: Span) -> core::ops::Range<usize> {
    assert!(
        whole.contains(&span),
        "{span:?} is not within the frames held, {whole:?}"
    );
    let from = (span.start - whole.start) as usize;
    from..from + span.len() as usize
}

/// A [`FrameSource`] over one slice per channel, all of one length, the first
/// frame of each at index `first` of the stream `stream`. Every span is read
/// in one piece.
///
/// Its indices are frames of `stream`'s clock in one epoch; it names no
/// epoch, which glue holds beside its [`crate::StreamClocks`]. The caller
/// vouches that the slices are those frames, one after another with none
/// lost between; as with any source, it does not mark a break and its caller
/// knows where one is.
#[derive(Clone, Copy, Debug)]
pub struct Planar<'a, T> {
    stream: StreamKey,
    held: Span,
    channels: &'a [&'a [T]],
}

impl<'a, T> Planar<'a, T> {
    /// The frames of `channels`, from frame `first` of `stream` on.
    pub fn new(
        stream: StreamKey,
        first: u64,
        channels: &'a [&'a [T]],
    ) -> Result<Self, PlanarError> {
        let held = covered(first, channels.iter().map(|c| c.len()))?;
        Ok(Planar {
            stream,
            held,
            channels,
        })
    }
}

impl<T> FrameSource<T> for Planar<'_, T> {
    fn stream(&self) -> StreamKey {
        self.stream
    }

    fn channels(&self) -> usize {
        self.channels.len()
    }

    fn held(&self) -> Span {
        self.held
    }

    fn chunk(&self, channel: usize, span: Span) -> &[T] {
        &self.channels[channel][range(self.held, span)]
    }
}

/// A [`FrameSink`] over one slice per channel, all of one length, the first
/// frame of each at index `first`. Every span is written in one piece.
///
/// It borrows the list of channels for `'a` and the channels themselves for
/// `'b`, so one list can serve a new sink for every call.
///
/// Built from a first index and no stream: as any [`FrameSink`], its indices
/// are the stage's output stream's, and it is not told of a break and does
/// nothing at one.
#[derive(Debug)]
pub struct PlanarMut<'a, 'b, T> {
    room: Span,
    channels: &'a mut [&'b mut [T]],
}

impl<'a, 'b, T> PlanarMut<'a, 'b, T> {
    /// Room for frames in `channels`, from frame `first` on.
    pub fn new(first: u64, channels: &'a mut [&'b mut [T]]) -> Result<Self, PlanarError> {
        let room = covered(first, channels.iter().map(|c| c.len()))?;
        Ok(PlanarMut { room, channels })
    }
}

impl<T> FrameSink<T> for PlanarMut<'_, '_, T> {
    fn channels(&self) -> usize {
        self.channels.len()
    }

    fn room(&self) -> Span {
        self.room
    }

    fn chunk_mut(&mut self, channel: usize, span: Span) -> &mut [T] {
        let range = range(self.room, span);
        &mut self.channels[channel][range]
    }
}
