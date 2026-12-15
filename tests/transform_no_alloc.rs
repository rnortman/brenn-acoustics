//! The block transform allocates nothing per call: after set-up, `process`
//! over spans of uneven length of four channels, read through a source in
//! short pieces, with a `lost` and spans taken up at another index, is
//! counted by a global allocator that counts this thread's allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::spectrum::{BlockTransform, BlockTransformConfig, Spectra};
use brenn_stage::{Pieces, Planar, Span, StreamKey};
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const CHANNELS: usize = 4;
const BLOCK: usize = 256;
const FRAMES: usize = 100 * BLOCK;
/// The frame after which the stream is lost and taken up elsewhere.
const LOST_AT: u64 = 50 * BLOCK as u64 + 100;
/// Where the stream is taken up.
const TAKEN_UP: u64 = 60 * BLOCK as u64 + 17;

#[test]
fn processing_and_lost_allocate_nothing() {
    let mut stage = BlockTransform::new(BlockTransformConfig {
        channels: CHANNELS,
        block: BLOCK,
    })
    .unwrap();
    let mics: Vec<Vec<f32>> = (0..CHANNELS)
        .map(|c| noise(FRAMES, 0.5, 7 + c as u64))
        .collect();
    let views: Vec<&[f32]> = mics.iter().map(Vec::as_slice).collect();
    let source = Pieces::new(Planar::new(StreamKey(2), 0, &views).unwrap(), 37);
    let cuts = [1u64, 255, 256, 700, 3, 1000, 513];
    let mut blocks = 0usize;
    let mut energy = 0.0f32;

    let ((), allocations) = counting_alloc::allocations(|| {
        let mut take = |spectra: Spectra<'_>| {
            blocks += 1;
            let value = spectra.channel(CHANNELS - 1)[BLOCK / 2];
            energy += value.re * value.re + value.im * value.im;
        };
        let mut at = 0u64;
        let mut cut = 0;
        while at < FRAMES as u64 {
            if (LOST_AT..TAKEN_UP).contains(&at) {
                stage.lost();
                at = TAKEN_UP;
            }
            let end = (at + cuts[cut % cuts.len()]).min(FRAMES as u64);
            let end = if at < LOST_AT { end.min(LOST_AT) } else { end };
            stage
                .process(&source, Span::new(at, end).unwrap(), &mut take)
                .unwrap();
            at = end;
            cut += 1;
        }
    });

    assert_eq!(allocations, 0);
    let before = LOST_AT as usize / BLOCK;
    let after = (FRAMES - TAKEN_UP as usize) / BLOCK;
    assert_eq!(blocks, before + after);
    assert!(energy > 0.0);
}
