//! The noise statistics allocate nothing per call: after set-up, blocks from
//! a block transform through a detector into `process` with two targets, a
//! `set_target` to a new place, a `set_calibration` and a `set_target` to
//! `None` mid-stream, a refused block,
//! a `lost`, and the statistics read, are counted by a global allocator that
//! counts this thread's allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::array::LineArray;
use brenn_acoustics::calibration::Calibration;
use brenn_acoustics::noise::{Learning, NoiseConfig, NoiseStatistics};
use brenn_acoustics::region::Region;
use brenn_acoustics::spectrum::{BlockTransform, BlockTransformConfig};
use brenn_acoustics::vad::{Reading, Vad, VadConfig};
use brenn_stage::{Message, Planar, Span, StreamKey};
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const MICS: usize = 4;
const BLOCK: usize = 256;
const BLOCKS: usize = 300;
/// The block after which the stream is lost and taken up elsewhere.
const LOST_AT: usize = 150;

#[test]
fn processing_setting_and_reading_allocate_nothing() {
    let line = LineArray::new(MICS, 1.54).unwrap();
    let layout = line.layout(16000.0 / 343.0).unwrap();
    let watched: Vec<Region> = (0..13)
        .map(|i| {
            line.cone((i as f32 * 15.0).to_radians(), 0.0)
                .map(Region::from)
                .unwrap()
        })
        .collect();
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
    let mut stage = NoiseStatistics::new(
        &layout,
        &Calibration::identity(MICS, POINTS).unwrap(),
        &watched,
        NoiseConfig {
            block: BLOCK,
            first_bin: 10,
            last_bin: 128,
            targets: 2,
            apart: 0.5,
            min_response: 0.6,
            min_votes: 3,
            hold: 16,
            memory: 125,
        },
    )
    .unwrap();
    stage.set_target(0, Some(&watched[6])).unwrap();
    stage.set_target(1, Some(&watched[2])).unwrap();
    let mut transform = BlockTransform::new(BlockTransformConfig {
        channels: MICS,
        block: BLOCK,
    })
    .unwrap();
    let mut vad = Vad::new(VadConfig {
        block: BLOCK,
        first_bin: 10,
        last_bin: 128,
        smoothing: 0.922,
        window: 94,
        bias: 2.0,
        threshold: 4.0,
        min_floor: 1e-9,
        known_gain: 0.01,
        min_marked: 6,
    })
    .unwrap();
    // One source, common to every microphone, louder in every fourth stretch
    // of 32 blocks, over noise of each microphone's own.
    let common = noise(BLOCKS * BLOCK, 1.0, 5);
    let mics: Vec<Vec<f32>> = (0..MICS)
        .map(|m| {
            noise(BLOCKS * BLOCK, 0.05, 11 + m as u64)
                .iter()
                .zip(&common)
                .enumerate()
                .map(|(t, (n, s))| {
                    n + s * if (t / (32 * BLOCK)) % 4 == 3 {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    let views: Vec<&[f32]> = mics.iter().map(Vec::as_slice).collect();
    let source = Planar::new(StreamKey(3), 0, &views).unwrap();
    let short = [true; BLOCK];
    let mut learnings = 0usize;
    let mut refused = 0usize;
    let mut settled = 0u64;

    let ((), allocations) = counting_alloc::allocations(|| {
        let mut count = |_: Message<Learning>| learnings += 1;
        let mut ignore = |_: Message<Reading>| {};
        for l in 0..BLOCKS {
            if l == LOST_AT {
                transform.lost();
                vad.lost();
                stage.lost();
            }
            if l == 100 {
                stage.set_target(1, Some(&watched[10])).unwrap();
            }
            if l == 120 {
                stage.set_calibration(&stated).unwrap();
            }
            if l == 200 {
                stage.set_target(1, None).unwrap();
            }
            let span = Span::from_len((l * BLOCK) as u64, BLOCK as u64).unwrap();
            transform
                .process(&source, span, &mut |spectra| {
                    vad.process(spectra, None, &mut ignore).unwrap();
                    let speech = vad.marks().iter().filter(|&&m| m).count() >= 6;
                    if l == 50
                        && stage
                            .process(spectra, &short, &[true; 2], &mut count)
                            .is_err()
                    {
                        refused += 1;
                    }
                    stage
                        .process(spectra, vad.marks(), &[speech; 2], &mut count)
                        .unwrap();
                })
                .unwrap();
            if (l + 1) % 32 == 0 {
                let learned = stage.learned(0).unwrap();
                settled += u64::from(learned.updates(64));
                std::hint::black_box(learned.covariance(64));
            }
        }
    });

    assert_eq!(allocations, 0);
    assert_eq!(refused, 1);
    assert!(learnings > BLOCKS);
    assert!(settled > 0);
}
