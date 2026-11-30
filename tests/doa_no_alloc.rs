//! The direction estimate allocates nothing per call: after set-up, `process`
//! over spans that are not multiples of the hop, through a source that hands
//! out pieces of a few frames, with many readings emitted, then `lost` and
//! more spans, are counted by a global allocator that counts this thread's
//! allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::array::LineArray;
use brenn_acoustics::doa::{Direction, DirectionConfig, Reading};
use brenn_stage::{Message, Pieces, Planar, Span, StreamKey};
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const MICS: usize = 4;
const WINDOW: usize = 256;
const HOP: usize = 64;
const LEN: usize = 6000;
/// Frames per call, not a multiple of the hop.
const SPAN: usize = 333;
/// Where the stream is lost and taken up again.
const LOST_AT: usize = 3000;
/// The most frames in a piece the source hands out.
const PIECE: u64 = 5;

#[test]
fn processing_and_lost_allocate_nothing() {
    let mut direction = Direction::new(
        LineArray::new(MICS, 1.54).unwrap(),
        DirectionConfig {
            window: WINDOW,
            hop: HOP,
            min_peak: 0.2,
        },
    )
    .unwrap();
    let source_noise = noise(LEN + MICS, 0.1, 1);
    let mics: Vec<Vec<f32>> = (0..MICS)
        .map(|m| {
            let near = noise(LEN, 0.01, 2 + m as u64);
            // One source, a frame later on each microphone.
            (0..LEN)
                .map(|n| near[n] + source_noise[n + MICS - m])
                .collect()
        })
        .collect();
    let views: Vec<&[f32]> = mics.iter().map(|m| m.as_slice()).collect();
    let source = Pieces::new(Planar::new(StreamKey(1), 0, &views).unwrap(), PIECE);
    let mut readings = 0usize;
    let mut angles = 0usize;

    let ((), allocations) = counting_alloc::allocations(|| {
        let mut count = |message: Message<Reading>| {
            readings += 1;
            angles += usize::from(message.body.angle.is_some());
        };
        for (from, to) in [(0, LOST_AT), (LOST_AT, LEN)] {
            let mut start = from;
            while start < to {
                let end = (start + SPAN).min(to);
                let span = Span::new(start as u64, end as u64).unwrap();
                direction.process(&source, span, &mut count).unwrap();
                start = end;
            }
            direction.lost();
        }
    });

    assert_eq!(allocations, 0);
    let per_stretch = |len: usize| (len - WINDOW) / HOP + 1;
    assert_eq!(readings, per_stretch(LOST_AT) + per_stretch(LEN - LOST_AT));
    assert!(angles > 0);
}
