//! The activity stage allocates nothing per call: after set-up, `process`
//! over spans that are not multiples of the block, through a source that
//! hands out pieces of a few frames, with many blocks emitted, then `lost`
//! with a block filling and more spans, and a save into a vector with room
//! and a restore from it, are counted by a global allocator that counts this
//! thread's allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::activity::{Activity, ActivityConfig, Block};
use brenn_stage::saved::{Put, Take};
use brenn_stage::{Message, Pieces, Planar, Span, StreamKey};
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const CHANNELS: usize = 2;
const BLOCK: usize = 256;
const LEN: usize = 6000;
/// Frames per call, not a multiple of the block.
const SPAN: usize = 333;
/// Where the stream is lost and taken up again, inside a block.
const LOST_AT: usize = 3000;
/// The most frames in a piece the source hands out.
const PIECE: u64 = 5;

#[test]
fn processing_and_lost_allocate_nothing() {
    let mut activity = Activity::new(ActivityConfig {
        channel: 1,
        block: BLOCK,
        floor: 1e-4,
    })
    .unwrap();
    let x: Vec<Vec<f32>> = (0..CHANNELS)
        .map(|c| noise(LEN, 0.1, 1 + c as u64))
        .collect();
    let views: Vec<&[f32]> = x.iter().map(|c| c.as_slice()).collect();
    let source = Pieces::new(Planar::new(StreamKey(1), 0, &views).unwrap(), PIECE);
    let mut blocks = 0usize;
    let mut active = 0usize;
    let mut saved = Vec::with_capacity(1024);

    let ((), allocations) = counting_alloc::allocations(|| {
        let mut count = |message: Message<Block>| {
            blocks += 1;
            active += usize::from(message.body.active);
        };
        for (from, to) in [(0, LOST_AT), (LOST_AT, LEN)] {
            let mut start = from;
            while start < to {
                let end = (start + SPAN).min(to);
                let span = Span::new(start as u64, end as u64).unwrap();
                activity.process(&source, span, &mut count).unwrap();
                start = end;
            }
            // Saved with a block filling, and restored over itself.
            saved.clear();
            activity.save(&mut Put::new(&mut saved));
            activity.restore(&mut Take::new(&saved)).unwrap();
            activity.lost(&mut count);
        }
    });

    assert_eq!(allocations, 0);
    // Two grids, each cut short by `lost`.
    assert_eq!(blocks, LOST_AT / BLOCK + (LEN - LOST_AT) / BLOCK + 2);
    assert!(active > 0);
}
