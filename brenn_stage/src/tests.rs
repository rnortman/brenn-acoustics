use crate::{
    FrameSink, FrameSource, Message, MessageSink, Planar, PlanarError, PlanarMut, Span, StreamKey,
    chunks, write,
};

fn span(start: u64, end: u64) -> Span {
    Span::new(start, end).expect("a span in order")
}

// TODO(reuse-pieces-test-source-copied-four-times): the stages' tests each
// define an adapter like `Pieces` and `PiecesMut` instead of sharing one.

/// A source that hands out at most `piece` frames at a time, and pieces that
/// break at multiples of `piece` in the stream's indices, as a ring wraps.
struct Pieces<'a> {
    inner: Planar<'a, i32>,
    piece: u64,
}

impl FrameSource<i32> for Pieces<'_> {
    fn stream(&self) -> StreamKey {
        self.inner.stream()
    }
    fn channels(&self) -> usize {
        self.inner.channels()
    }
    fn held(&self) -> Span {
        self.inner.held()
    }
    fn chunk(&self, channel: usize, asked: Span) -> &[i32] {
        let whole = self.inner.chunk(channel, asked);
        let to_break = self.piece - asked.start() % self.piece;
        &whole[..whole.len().min(to_break as usize)]
    }
}

/// A sink that hands out at most `piece` frames at a time, likewise.
struct PiecesMut<'a> {
    inner: PlanarMut<'a, 'a, i32>,
    piece: u64,
}

impl FrameSink<i32> for PiecesMut<'_> {
    fn channels(&self) -> usize {
        self.inner.channels()
    }
    fn room(&self) -> Span {
        self.inner.room()
    }
    fn chunk_mut(&mut self, channel: usize, asked: Span) -> &mut [i32] {
        let to_break = self.piece - asked.start() % self.piece;
        let whole = self.inner.chunk_mut(channel, asked);
        let len = whole.len().min(to_break as usize);
        &mut whole[..len]
    }
}

/// A source that breaks its contract: no frames for a span that is not empty.
struct Empty;

impl FrameSource<i32> for Empty {
    fn stream(&self) -> StreamKey {
        StreamKey(0)
    }
    fn channels(&self) -> usize {
        1
    }
    fn held(&self) -> Span {
        span(0, 100)
    }
    fn chunk(&self, _: usize, _: Span) -> &[i32] {
        &[]
    }
}

/// A sink that breaks its contract: more frames than asked for.
struct Overlong([i32; 8]);

impl FrameSink<i32> for Overlong {
    fn channels(&self) -> usize {
        1
    }
    fn room(&self) -> Span {
        span(0, 8)
    }
    fn chunk_mut(&mut self, _: usize, _: Span) -> &mut [i32] {
        &mut self.0
    }
}

#[test]
fn a_span_holds_its_ends() {
    let s = span(3, 10);
    assert_eq!(
        (s.start(), s.end(), s.len(), s.is_empty()),
        (3, 10, 7, false)
    );
    let e = span(5, 5);
    assert_eq!((e.len(), e.is_empty()), (0, true));
    assert_eq!(Span::new(u64::MAX, u64::MAX).map(|s| s.len()), Some(0));
}

#[test]
fn an_inverted_span_is_refused() {
    assert_eq!(Span::new(4, 3), None);
    assert_eq!(Span::new(u64::MAX, 0), None);
}

#[test]
fn a_span_contains_spans_within_it() {
    let s = span(10, 20);
    assert!(s.contains(&span(10, 20)));
    assert!(s.contains(&span(12, 15)));
    assert!(!s.contains(&span(9, 15)));
    assert!(!s.contains(&span(15, 21)));
    assert!(!s.contains(&span(0, 30)));
    // An empty span sits at an index: within from the start to the end.
    assert!(s.contains(&span(10, 10)));
    assert!(s.contains(&span(20, 20)));
    assert!(!s.contains(&span(21, 21)));
    assert!(!s.contains(&span(9, 9)));
    // An empty span contains only empty spans at its index.
    assert!(span(5, 5).contains(&span(5, 5)));
    assert!(!span(5, 5).contains(&span(5, 6)));
}

#[test]
fn planar_holds_its_channels_from_its_first_frame() {
    let a = [1, 2, 3, 4];
    let b = [5, 6, 7, 8];
    let channels = [&a[..], &b[..]];
    let source = Planar::new(StreamKey(7), 100, &channels).unwrap();
    assert_eq!(source.stream(), StreamKey(7));
    assert_eq!(source.channels(), 2);
    assert_eq!(source.held(), span(100, 104));
    assert_eq!(source.chunk(0, span(100, 104)), &[1, 2, 3, 4]);
    assert_eq!(source.chunk(1, span(101, 103)), &[6, 7]);
    assert_eq!(source.chunk(1, span(104, 104)), &[] as &[i32]);
}

#[test]
fn planar_with_no_channel_holds_no_frame() {
    let source = Planar::<f32>::new(StreamKey(0), 42, &[]).unwrap();
    assert_eq!((source.channels(), source.held()), (0, span(42, 42)));
    let sink = PlanarMut::<f32>::new(42, &mut []).unwrap();
    assert_eq!((sink.channels(), sink.room()), (0, span(42, 42)));
}

#[test]
fn planar_refuses_channels_of_different_lengths() {
    let a = [0; 4];
    let b = [0; 4];
    let c = [0; 3];
    let channels = [&a[..], &b[..], &c[..]];
    assert_eq!(
        Planar::new(StreamKey(0), 0, &channels).unwrap_err(),
        PlanarError::ChannelLengths {
            first: 4,
            channel: 2,
            len: 3
        }
    );
    let mut x = [0; 2];
    let mut y = [0; 5];
    let mut channels = [&mut x[..], &mut y[..]];
    assert_eq!(
        PlanarMut::new(0, &mut channels).unwrap_err(),
        PlanarError::ChannelLengths {
            first: 2,
            channel: 1,
            len: 5
        }
    );
}

#[test]
fn planar_refuses_frames_past_the_last_index() {
    let a = [0; 4];
    let channels = [&a[..]];
    assert_eq!(
        Planar::new(StreamKey(0), u64::MAX - 3, &channels).unwrap_err(),
        PlanarError::Overflow {
            first: u64::MAX - 3,
            len: 4
        }
    );
    assert_eq!(
        Planar::new(StreamKey(0), u64::MAX - 4, &channels)
            .unwrap()
            .held(),
        span(u64::MAX - 4, u64::MAX)
    );
    let mut x = [0; 4];
    let mut channels = [&mut x[..]];
    assert_eq!(
        PlanarMut::new(u64::MAX, &mut channels).unwrap_err(),
        PlanarError::Overflow {
            first: u64::MAX,
            len: 4
        }
    );
}

#[test]
fn planar_mut_writes_where_it_is_asked() {
    let mut a = [0; 4];
    let mut b = [0; 4];
    {
        let mut channels = [&mut a[..], &mut b[..]];
        let mut sink = PlanarMut::new(10, &mut channels).unwrap();
        assert_eq!((sink.channels(), sink.room()), (2, span(10, 14)));
        sink.chunk_mut(1, span(11, 13)).copy_from_slice(&[8, 9]);
        sink.chunk_mut(0, span(13, 14))[0] = 5;
    }
    assert_eq!((a, b), ([0, 0, 0, 5], [0, 8, 9, 0]));
}

#[test]
fn one_list_of_channels_serves_a_sink_after_another() {
    let mut a = [0; 4];
    let mut b = [0; 4];
    let mut channels = [&mut a[..], &mut b[..]];
    for (first, value) in [(10, 1), (20, 2)] {
        let mut sink = PlanarMut::new(first, &mut channels).unwrap();
        assert_eq!(sink.room(), span(first, first + 4));
        sink.chunk_mut(0, span(first, first + 1))[0] = value;
        sink.chunk_mut(1, span(first + 3, first + 4))[0] = value;
    }
    channels[0][1] = 3;
    assert_eq!((a, b), ([2, 3, 0, 0], [0, 0, 0, 2]));
}

#[test]
#[should_panic(expected = "not within the frames held")]
fn planar_panics_on_a_span_it_does_not_hold() {
    let a = [0; 4];
    let channels = [&a[..]];
    let source = Planar::new(StreamKey(0), 10, &channels).unwrap();
    source.chunk(0, span(9, 12));
}

#[test]
#[should_panic(expected = "not within the frames held")]
fn planar_panics_on_a_span_past_its_end() {
    let a = [0; 4];
    let channels = [&a[..]];
    let source = Planar::new(StreamKey(0), 10, &channels).unwrap();
    source.chunk(0, span(12, 15));
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn planar_panics_on_a_channel_it_does_not_have() {
    let a = [0; 4];
    let channels = [&a[..]];
    let source = Planar::new(StreamKey(0), 10, &channels).unwrap();
    source.chunk(1, span(10, 12));
}

#[test]
#[should_panic(expected = "not within the frames held")]
fn planar_mut_panics_on_a_span_without_room() {
    let mut a = [0; 4];
    let mut channels = [&mut a[..]];
    let mut sink = PlanarMut::new(10, &mut channels).unwrap();
    sink.chunk_mut(0, span(13, 15));
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn planar_mut_panics_on_a_channel_it_does_not_have() {
    let mut a = [0; 4];
    let mut channels = [&mut a[..]];
    let mut sink = PlanarMut::new(10, &mut channels).unwrap();
    sink.chunk_mut(2, span(10, 11));
}

#[test]
fn chunks_in_pieces_are_the_frames_in_one() {
    let a: Vec<i32> = (0..50).collect();
    let b: Vec<i32> = (100..150).collect();
    let channels = [&a[..], &b[..]];
    let whole = Planar::new(StreamKey(3), 1000, &channels).unwrap();
    let pieces = Pieces {
        inner: whole,
        piece: 3,
    };
    for (start, end) in [(1000, 1050), (1001, 1049), (1004, 1005), (1020, 1020)] {
        for channel in 0..2 {
            let one: Vec<i32> = chunks(&whole, channel, span(start, end))
                .flatten()
                .copied()
                .collect();
            let many: Vec<&[i32]> = chunks(&pieces, channel, span(start, end)).collect();
            assert!(many.iter().all(|p| !p.is_empty() && p.len() <= 3));
            let joined: Vec<i32> = many.concat();
            assert_eq!(joined, one);
            assert_eq!(
                one.len() as u64,
                end - start,
                "{start}..{end} of channel {channel}"
            );
        }
    }
    assert_eq!(chunks(&pieces, 0, span(1020, 1020)).count(), 0);
    assert_eq!(chunks(&whole, 0, span(1001, 1049)).count(), 1);
}

#[test]
fn write_in_pieces_is_the_frames_written_in_one() {
    let frames: Vec<i32> = (1..=23).collect();
    let mut one = [[0; 40]; 2];
    let mut many = [[0; 40]; 2];
    {
        let [a, b] = &mut one;
        let mut channels = [&mut a[..], &mut b[..]];
        let mut sink = PlanarMut::new(500, &mut channels).unwrap();
        write(&mut sink, 1, 507, &frames);
        write(&mut sink, 0, 540, &[]);
    }
    {
        let [a, b] = &mut many;
        let mut channels = [&mut a[..], &mut b[..]];
        let mut sink = PiecesMut {
            inner: PlanarMut::new(500, &mut channels).unwrap(),
            piece: 4,
        };
        write(&mut sink, 1, 507, &frames);
        write(&mut sink, 0, 540, &[]);
    }
    assert_eq!(one, many);
    assert_eq!(&one[1][7..30], &frames[..]);
    assert!(one[1][..7].iter().chain(&one[1][30..]).all(|&x| x == 0));
    assert!(one[0].iter().all(|&x| x == 0));
}

#[test]
#[should_panic(expected = "a piece of no frames")]
fn chunks_panics_on_an_empty_piece() {
    let _ = chunks(&Empty, 0, span(0, 4)).count();
}

#[test]
#[should_panic(expected = "a piece of 8 frames")]
fn write_panics_on_a_piece_longer_than_asked() {
    write(&mut Overlong([0; 8]), 0, 0, &[1, 2, 3]);
}

#[test]
#[should_panic(expected = "not within the frames held")]
fn write_panics_past_the_room() {
    let mut a = [0; 4];
    let mut channels = [&mut a[..]];
    let mut sink = PlanarMut::new(0, &mut channels).unwrap();
    write(&mut sink, 0, 2, &[1, 2, 3]);
}

#[test]
#[should_panic(expected = "end past u64::MAX")]
fn write_panics_on_frames_past_the_last_index() {
    let mut a = [0; 4];
    let mut channels = [&mut a[..]];
    let mut sink = PlanarMut::new(0, &mut channels).unwrap();
    write(&mut sink, 0, u64::MAX, &[1, 2]);
}

/// Emits through any sink, as a stage does.
fn say(sink: &mut impl MessageSink<Message<u8>>, n: u8) {
    for i in 0..n {
        sink.emit(Message {
            stream: StreamKey(9),
            span: span(u64::from(i), u64::from(i) + 1),
            body: i,
        });
    }
}

#[test]
fn a_closure_is_a_message_sink() {
    let mut seen = Vec::new();
    say(&mut |m: Message<u8>| seen.push(m), 3);
    assert_eq!(
        seen,
        [0, 1, 2].map(|i| Message {
            stream: StreamKey(9),
            span: span(i, i + 1),
            body: i as u8,
        })
    );
    let mut count = 0;
    say(&mut |_| count += 1, 5);
    assert_eq!(count, 5);
}
