//! The level allocates nothing per call: `mean_square` over many spans of
//! several channels, through a source that hands out pieces of a few frames,
//! and `band_level` over every channel of many blocks' spectra, are counted
//! by a global allocator that counts this thread's allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::level::{band_level, mean_square};
use brenn_acoustics::spectrum::{BlockTransform, BlockTransformConfig};
use brenn_stage::{Pieces, Planar, Span, StreamKey};
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const CHANNELS: usize = 3;
const LEN: usize = 6000;
/// Frames per call.
const SPAN: u64 = 333;
/// The most frames in a piece the source hands out.
const PIECE: u64 = 7;

#[test]
fn mean_square_allocates_nothing() {
    let x: Vec<Vec<f32>> = (0..CHANNELS)
        .map(|c| noise(LEN, 0.1, 1 + c as u64))
        .collect();
    let views: Vec<&[f32]> = x.iter().map(|c| c.as_slice()).collect();
    let source = Pieces::new(Planar::new(StreamKey(1), 0, &views).unwrap(), PIECE);
    let mut total = 0.0f32;
    let mut calls = 0usize;

    let ((), allocations) = counting_alloc::allocations(|| {
        let mut start = 0;
        while start + SPAN <= LEN as u64 {
            let span = Span::new(start, start + SPAN).unwrap();
            for channel in 0..CHANNELS {
                total += mean_square(&source, channel, span).unwrap();
                calls += 1;
            }
            start += SPAN / 2;
        }
    });

    assert_eq!(allocations, 0);
    assert!(calls > 0);
    assert!(total > 0.0);
}

#[test]
fn band_level_allocates_nothing() {
    let x: Vec<Vec<f32>> = (0..CHANNELS)
        .map(|c| noise(LEN, 0.1, 11 + c as u64))
        .collect();
    let views: Vec<&[f32]> = x.iter().map(|c| c.as_slice()).collect();
    let source = Planar::new(StreamKey(1), 0, &views).unwrap();
    let mut transform = BlockTransform::new(BlockTransformConfig {
        channels: CHANNELS,
        block: 256,
    })
    .unwrap();
    let mut total = 0.0f32;
    let mut calls = 0usize;

    let ((), allocations) = counting_alloc::allocations(|| {
        transform
            .process(&source, Span::new(0, LEN as u64).unwrap(), &mut |spectra| {
                for channel in 0..CHANNELS {
                    total += band_level(&spectra, channel, 10, 128).unwrap();
                    calls += 1;
                }
            })
            .unwrap();
    });

    assert_eq!(allocations, 0);
    assert!(calls > 0);
    assert!(total > 0.0);
}
