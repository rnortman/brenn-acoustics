//! The stacked noise statistics allocate nothing per call: after set-up,
//! several hundred blocks from a block transform into `process` with two
//! targets and words of each kind, a `set_target` to a new place and one to
//! `None` mid-stream, a `set_calibration` at 129 points with a
//! `forget_scores`, a `refuse_waiting`,
//! a refused block, a `lost`, and the statistics read, are counted by a
//! global allocator that counts this thread's allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::array::LineArray;
use brenn_acoustics::calibration::Calibration;
use brenn_acoustics::region::Region;
use brenn_acoustics::sidelobe_noise::{
    Decision, SidelobeNoise, SidelobeNoiseConfig, SidelobeNoiseError, Word,
};
use brenn_acoustics::spectrum::{BlockTransform, BlockTransformConfig};
use brenn_stage::{Message, Planar, Span, StreamKey};
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const MICS: usize = 4;
const BLOCK: usize = 256;
const BLOCKS: usize = 400;
/// The block after which the stream is lost and taken up elsewhere.
const LOST_AT: usize = 250;

#[test]
fn processing_setting_refusing_and_reading_allocate_nothing() {
    let line = LineArray::new(MICS, 1.54).unwrap();
    let layout = line.layout(16000.0 / 343.0).unwrap();
    let at = |degrees: f32| {
        line.cone(degrees.to_radians(), 0.0)
            .map(Region::from)
            .unwrap()
    };
    // A calibration at 129 points, read between them at every bin, and the
    // one the stage is built with, of that shape.
    const POINTS: usize = 129;
    let gains: Vec<f32> = (0..MICS * POINTS)
        .map(|i| 1.0 + 0.1 * (i % 7) as f32)
        .collect();
    let phases: Vec<f32> = (0..MICS * POINTS)
        .map(|i| -0.01 * (i % POINTS) as f32 * (i / POINTS) as f32)
        .collect();
    let stated = Calibration::new(MICS, POINTS, &gains, &phases).unwrap();
    let mut stage = SidelobeNoise::new(
        &layout,
        &Calibration::identity(MICS, POINTS).unwrap(),
        SidelobeNoiseConfig {
            block: BLOCK,
            first_bin: 10,
            last_bin: 128,
            targets: 2,
            taps: 5,
            stretch: 16,
            ring: 62,
            warm: 8,
            share: 0.5,
            memory: 4,
            delay: 5,
            min_white_noise_gain: 0.1,
        },
    )
    .unwrap();
    stage.set_target(0, Some(&at(98.0))).unwrap();
    stage.set_target(1, Some(&at(30.0))).unwrap();
    let new_place = at(140.0);
    let mut transform = BlockTransform::new(BlockTransformConfig {
        channels: MICS,
        block: BLOCK,
    })
    .unwrap();
    // One source, common to every microphone, louder in every other stretch
    // of 32 blocks, over noise of each microphone's own.
    let common = noise(BLOCKS * BLOCK, 1.0, 5);
    let mics: Vec<Vec<f32>> = (0..MICS)
        .map(|m| {
            noise(BLOCKS * BLOCK, 0.05, 11 + m as u64)
                .iter()
                .zip(&common)
                .enumerate()
                .map(|(t, (n, s))| n + s * ((t / (32 * BLOCK)) % 2) as f32)
                .collect()
        })
        .collect();
    let views: Vec<&[f32]> = mics.iter().map(Vec::as_slice).collect();
    let source = Planar::new(StreamKey(3), 0, &views).unwrap();
    let words = [[Word::Learn, Word::Gate], [Word::Hold, Word::Learn]];
    let mut decisions = 0usize;
    let mut refused = None;
    let mut folded = 0u64;

    let ((), allocations) = counting_alloc::allocations(|| {
        let mut count = |_: Message<Decision>| decisions += 1;
        for l in 0..BLOCKS {
            if l == LOST_AT {
                transform.lost();
                stage.lost();
            }
            if l == 120 {
                stage.refuse_waiting(0).unwrap();
                stage.set_calibration(&stated).unwrap();
                stage.forget_scores();
            }
            if l == 150 {
                stage.set_target(1, Some(&new_place)).unwrap();
            }
            if l == 330 {
                stage.set_target(1, None).unwrap();
            }
            let span = Span::from_len((l * BLOCK) as u64, BLOCK as u64).unwrap();
            let words = &words[(l / 40) % 2];
            transform
                .process(&source, span, &mut |spectra| {
                    if l == 50 {
                        refused = stage.process(spectra, &words[..1], &mut count).err();
                    }
                    stage.process(spectra, words, &mut count).unwrap();
                })
                .unwrap();
            if (l + 1) % 32 == 0 {
                let learned = stage.learned(0).unwrap();
                folded += u64::from(learned.stretches());
                std::hint::black_box(learned.covariance(64));
            }
        }
    });

    assert_eq!(allocations, 0);
    assert_eq!(
        refused,
        Some(SidelobeNoiseError::WordsLength {
            expected: 2,
            got: 1
        })
    );
    assert!(decisions > BLOCKS / 16);
    assert!(folded > 0);
}
