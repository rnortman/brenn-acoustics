use crate::{
    Address, Addressed, ClockEpochs, ClockError, ClockId, ClockSpec, Cursor, EpochId, FrameSink,
    FrameSource, Message, MessageSink, Pieces, Planar, PlanarError, PlanarMut, Span, SpanError,
    StreamClocks, StreamKey, check_held, check_room, chunks, write, write_with,
};
use core::num::NonZeroU32;

fn span(start: u64, end: u64) -> Span {
    Span::new(start, end).expect("a span in order")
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
fn a_span_from_its_length() {
    assert_eq!(Span::from_len(3, 7), Some(span(3, 10)));
    assert_eq!(Span::from_len(9, 0), Some(span(9, 9)));
    assert_eq!(
        Span::from_len(u64::MAX - 2, 2),
        Some(span(u64::MAX - 2, u64::MAX))
    );
    assert_eq!(Span::from_len(u64::MAX - 2, 3), None);
    assert_eq!(Span::from_len(u64::MAX, u64::MAX), None);
}

#[test]
fn a_span_displays_half_open() {
    assert_eq!(span(3, 10).to_string(), "[3, 10)");
    assert_eq!(span(5, 5).to_string(), "[5, 5)");
}

#[test]
fn a_cursor_anchors_refuses_and_advances() {
    let mut cursor = Cursor::new();
    assert_eq!(cursor, Cursor::default());
    assert_eq!((cursor.anchored(), cursor.end()), (false, 0));
    assert_eq!(cursor.check(span(40, 50)), Ok(()));
    cursor.advance(span(40, 50));
    assert_eq!((cursor.anchored(), cursor.end()), (true, 50));
    assert_eq!(cursor.check(span(50, 60)), Ok(()));
    assert_eq!(cursor.check(span(50, 50)), Ok(()));
    for got in [0, 49, 51] {
        assert_eq!(
            cursor.check(span(got, got + 3)),
            Err(SpanError::NotContinuous { expected: 50, got })
        );
    }
    cursor.advance(span(50, 64));
    assert_eq!(cursor.end(), 64);
}

#[test]
fn a_lost_cursor_keeps_its_end_and_accepts_any_span() {
    let mut cursor = Cursor::new();
    cursor.advance(span(0, 30));
    cursor.lost();
    assert_eq!((cursor.anchored(), cursor.end()), (false, 30));
    assert_eq!(cursor.check(span(7, 9)), Ok(()));
    cursor.lost();
    assert_eq!((cursor.anchored(), cursor.end()), (false, 30));
    cursor.advance(span(7, 9));
    assert_eq!((cursor.anchored(), cursor.end()), (true, 9));
}

#[test]
fn check_held_refuses_a_span_the_source_does_not_hold() {
    let a = [0; 4];
    let channels = [&a[..]];
    let source = Planar::new(StreamKey(0), 10, &channels).unwrap();
    assert_eq!(check_held(&source, span(10, 14)), Ok(()));
    assert_eq!(check_held(&source, span(14, 14)), Ok(()));
    for asked in [span(9, 12), span(12, 15), span(15, 15)] {
        assert_eq!(
            check_held(&source, asked),
            Err(SpanError::NotHeld {
                asked,
                held: span(10, 14)
            })
        );
    }
}

#[test]
fn check_room_refuses_a_span_without_room_and_accepts_an_empty_one() {
    let mut a = [0; 4];
    let mut channels = [&mut a[..]];
    let sink = PlanarMut::new(10, &mut channels).unwrap();
    assert_eq!(check_room(&sink, span(11, 14)), Ok(()));
    assert_eq!(check_room(&sink, span(0, 0)), Ok(()));
    assert_eq!(check_room(&sink, span(99, 99)), Ok(()));
    assert_eq!(
        check_room(&sink, span(12, 15)),
        Err(SpanError::NoRoom {
            asked: span(12, 15),
            room: span(10, 14)
        })
    );
}

#[test]
fn span_errors_say_what_was_refused() {
    assert_eq!(
        SpanError::NotContinuous {
            expected: 5,
            got: 7
        }
        .to_string(),
        "a span from frame 7 where frame 5 is next"
    );
    assert_eq!(
        SpanError::NotHeld {
            asked: span(1, 4),
            held: span(2, 9)
        }
        .to_string(),
        "frames [1, 4) asked for where [2, 9) are held"
    );
    assert_eq!(
        SpanError::NoRoom {
            asked: span(1, 4),
            room: span(0, 2)
        }
        .to_string(),
        "frames [1, 4) to write where there is room for [0, 2)"
    );
}

#[test]
fn pieces_break_at_multiples_of_most() {
    let a: Vec<i32> = (0..20).collect();
    let channels = [&a[..]];
    let pieces = Pieces::new(Planar::new(StreamKey(0), 100, &channels).unwrap(), 4);
    let lens: Vec<usize> = chunks(&pieces, 0, span(101, 113))
        .map(|p| p.len())
        .collect();
    assert_eq!(lens, [3, 4, 4, 1]);
    assert_eq!(pieces.chunk(0, span(104, 106)), &[4, 5]);
    assert_eq!(
        (pieces.stream(), pieces.channels(), pieces.held()),
        (StreamKey(0), 1, span(100, 120))
    );
}

#[test]
fn pieces_of_the_most_frames_cut_nothing() {
    let a: Vec<i32> = (0..20).collect();
    let channels = [&a[..]];
    let pieces = Pieces::new(Planar::new(StreamKey(0), 100, &channels).unwrap(), u64::MAX);
    assert_eq!(chunks(&pieces, 0, span(100, 120)).count(), 1);
    let mut b = [0; 4];
    let mut channels = [&mut b[..]];
    let mut sink = Pieces::new(
        PlanarMut::new(u64::MAX - 4, &mut channels).unwrap(),
        u64::MAX,
    );
    assert_eq!(sink.room(), span(u64::MAX - 4, u64::MAX));
    assert_eq!(sink.chunk_mut(0, span(u64::MAX - 4, u64::MAX)).len(), 4);
}

#[test]
#[should_panic(expected = "pieces of no frames")]
fn pieces_of_no_frames_panic() {
    let a = [0; 4];
    let channels = [&a[..]];
    Pieces::new(Planar::new(StreamKey(0), 0, &channels).unwrap(), 0);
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
    let pieces = Pieces::new(whole, 3);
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
        let mut sink = Pieces::new(PlanarMut::new(500, &mut channels).unwrap(), 4);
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
fn write_with_in_pieces_is_write_of_the_values() {
    let frames: Vec<i32> = (0..23).map(|i| 3 * i + 1).collect();
    let mut by_write = [[0; 40]; 2];
    let mut by_value = [[0; 40]; 2];
    {
        let [a, b] = &mut by_write;
        let mut channels = [&mut a[..], &mut b[..]];
        let mut sink = PlanarMut::new(500, &mut channels).unwrap();
        write(&mut sink, 1, 507, &frames);
    }
    {
        let [a, b] = &mut by_value;
        let mut channels = [&mut a[..], &mut b[..]];
        let mut sink = Pieces::new(PlanarMut::new(500, &mut channels).unwrap(), 4);
        let mut asked = Vec::new();
        write_with(&mut sink, 1, span(507, 530), |i| {
            asked.push(i);
            3 * i as i32 + 1
        });
        write_with(&mut sink, 0, span(540, 540), |_| -> i32 {
            unreachable!("no frames to write")
        });
        assert_eq!(asked, (0..23).collect::<Vec<usize>>());
    }
    assert_eq!(by_write, by_value);
}

#[test]
#[should_panic(expected = "a piece of 8 frames")]
fn write_with_panics_on_a_piece_longer_than_asked() {
    write_with(&mut Overlong([0; 8]), 0, span(0, 3), |_| 1);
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

#[test]
fn an_addressed_message_keeps_stream_span_and_body_and_takes_the_epoch() {
    let message = Message {
        stream: StreamKey(4),
        span: span(256, 512),
        body: 7u8,
    };
    assert_eq!(
        message.addressed(EpochId(0xfeed_beef)),
        Addressed {
            address: Address {
                stream: StreamKey(4),
                epoch: EpochId(0xfeed_beef),
                span: span(256, 512),
            },
            body: 7u8,
        }
    );
}

fn clock(id: u32, hz: u32) -> ClockSpec {
    ClockSpec {
        id: ClockId(id),
        nominal_hz: NonZeroU32::new(hz).expect("a rate above zero"),
    }
}

/// Mics and reference on clock 1 at 16 kHz, a remote stream on clock 2.
fn wired() -> StreamClocks<4> {
    let mut table = StreamClocks::new();
    table.register(StreamKey(10), clock(1, 16_000)).unwrap();
    table.register(StreamKey(11), clock(1, 16_000)).unwrap();
    table.register(StreamKey(20), clock(2, 16_000)).unwrap();
    table
}

#[test]
fn streams_on_one_clock_share_it() {
    let table = wired();
    assert_eq!(
        table.shared(&[StreamKey(10), StreamKey(11)]),
        Ok(clock(1, 16_000))
    );
    assert_eq!(table.shared(&[StreamKey(20)]), Ok(clock(2, 16_000)));
}

#[test]
fn streams_on_two_clocks_are_refused_naming_both() {
    let table = wired();
    assert_eq!(
        table.shared(&[StreamKey(10), StreamKey(11), StreamKey(20)]),
        Err(ClockError::ClocksDiffer {
            stream: StreamKey(10),
            clock: ClockId(1),
            other: StreamKey(20),
            other_clock: ClockId(2),
        })
    );
}

#[test]
fn an_unknown_stream_is_refused() {
    let table = wired();
    assert_eq!(
        table.shared(&[StreamKey(10), StreamKey(20), StreamKey(30)]),
        Err(ClockError::UnknownStream {
            stream: StreamKey(30)
        })
    );
    assert_eq!(
        StreamClocks::<2>::new().shared(&[StreamKey(10)]),
        Err(ClockError::UnknownStream {
            stream: StreamKey(10)
        })
    );
}

#[test]
fn no_streams_share_no_clock() {
    assert_eq!(wired().shared(&[]), Err(ClockError::NoStreams));
}

#[test]
fn a_stream_is_registered_once() {
    let mut table = wired();
    let before = table.clone();
    for on in [clock(1, 16_000), clock(3, 48_000)] {
        assert_eq!(
            table.register(StreamKey(11), on),
            Err(ClockError::StreamRegistered {
                stream: StreamKey(11)
            })
        );
    }
    assert_eq!(table, before);
}

#[test]
fn a_clock_has_one_nominal_rate_in_a_table() {
    let mut table = wired();
    let before = table.clone();
    let rate = |hz| NonZeroU32::new(hz).unwrap();
    assert_eq!(
        table.register(StreamKey(12), clock(1, 48_000)),
        Err(ClockError::NominalRateDiffers {
            clock: ClockId(1),
            registered: rate(16_000),
            got: rate(48_000),
        })
    );
    assert_eq!(table, before);
    table.register(StreamKey(12), clock(1, 16_000)).unwrap();
    assert_eq!(
        table.shared(&[StreamKey(10), StreamKey(12)]),
        Ok(clock(1, 16_000))
    );
}

#[test]
fn a_full_table_is_refused() {
    let mut table = wired();
    table.register(StreamKey(21), clock(2, 16_000)).unwrap();
    let before = table.clone();
    assert_eq!(
        table.register(StreamKey(22), clock(2, 16_000)),
        Err(ClockError::Full { capacity: 4 })
    );
    assert_eq!(table, before);
    let mut none = StreamClocks::<0>::default();
    assert_eq!(
        none.register(StreamKey(0), clock(0, 1)),
        Err(ClockError::Full { capacity: 0 })
    );
}

#[test]
fn clock_errors_say_what_was_refused() {
    let rate = |hz| NonZeroU32::new(hz).unwrap();
    let texts = [
        ClockError::Full { capacity: 4 },
        ClockError::StreamRegistered {
            stream: StreamKey(11),
        },
        ClockError::NominalRateDiffers {
            clock: ClockId(1),
            registered: rate(16_000),
            got: rate(48_000),
        },
        ClockError::NoStreams,
        ClockError::UnknownStream {
            stream: StreamKey(30),
        },
        ClockError::ClocksDiffer {
            stream: StreamKey(10),
            clock: ClockId(1),
            other: StreamKey(20),
            other_clock: ClockId(2),
        },
    ]
    .map(|e| e.to_string());
    assert_eq!(
        texts,
        [
            "the table holds 4 entries and has no room",
            "stream 11 is registered already",
            "clock 1 is registered at 16000 Hz and was offered at 48000 Hz",
            "no stream was named",
            "stream 30 is not registered",
            "stream 10 is on clock 1 and stream 20 on clock 2",
        ]
    );
}

#[test]
fn a_first_epoch_and_the_same_identity_again_end_nothing() {
    let mut epochs = ClockEpochs::<2>::new();
    assert_eq!(epochs.of(ClockId(1)), None);
    assert_eq!(epochs.began(ClockId(1), EpochId(7)), Ok(None));
    assert_eq!(epochs.of(ClockId(1)), Some(EpochId(7)));
    assert_eq!(epochs.began(ClockId(1), EpochId(7)), Ok(None));
    assert_eq!(epochs.of(ClockId(1)), Some(EpochId(7)));
}

#[test]
fn another_identity_returns_the_epoch_it_ends() {
    let mut epochs = ClockEpochs::<2>::default();
    epochs.began(ClockId(1), EpochId(7)).unwrap();
    assert_eq!(epochs.began(ClockId(1), EpochId(3)), Ok(Some(EpochId(7))));
    assert_eq!(epochs.of(ClockId(1)), Some(EpochId(3)));
    assert_eq!(epochs.began(ClockId(1), EpochId(7)), Ok(Some(EpochId(3))));
    assert_eq!(epochs.of(ClockId(1)), Some(EpochId(7)));
}

#[test]
fn two_clocks_hold_two_epochs() {
    let mut epochs = ClockEpochs::<2>::new();
    epochs.began(ClockId(1), EpochId(7)).unwrap();
    epochs.began(ClockId(2), EpochId(7)).unwrap();
    assert_eq!(epochs.began(ClockId(2), EpochId(9)), Ok(Some(EpochId(7))));
    assert_eq!(epochs.of(ClockId(1)), Some(EpochId(7)));
    assert_eq!(epochs.of(ClockId(2)), Some(EpochId(9)));
    assert_eq!(epochs.of(ClockId(3)), None);
}

#[test]
fn a_clock_beyond_the_capacity_is_refused_and_changes_nothing() {
    let mut epochs = ClockEpochs::<2>::new();
    epochs.began(ClockId(1), EpochId(7)).unwrap();
    epochs.began(ClockId(2), EpochId(8)).unwrap();
    let before = epochs.clone();
    assert_eq!(
        epochs.began(ClockId(3), EpochId(9)),
        Err(ClockError::Full { capacity: 2 })
    );
    assert_eq!(epochs, before);
    assert_eq!(epochs.of(ClockId(3)), None);
    assert_eq!(epochs.began(ClockId(2), EpochId(9)), Ok(Some(EpochId(8))));
}

#[test]
fn a_capacity_of_zero_refuses_every_clock() {
    let mut epochs = ClockEpochs::<0>::default();
    assert_eq!(
        epochs.began(ClockId(0), EpochId(0)),
        Err(ClockError::Full { capacity: 0 })
    );
    assert_eq!(epochs.of(ClockId(0)), None);
}
