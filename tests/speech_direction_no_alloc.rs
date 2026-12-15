//! The direction assembly allocates nothing per call: after set-up, on a
//! line and on a square, blocks from a block transform through a detector
//! into `process` under two labels with the detector's noise flag, a reading
//! of each label every sixteen groups with and without priors, a
//! `set_calibration`, a `save` into a vector with room and a `restore`, and a
//! `lost`, are counted by a global allocator that counts this thread's
//! allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::array::{Layout, LineArray};
use brenn_acoustics::calibration::Calibration;
use brenn_acoustics::region::{Cone, Kind, Observer, Region};
use brenn_acoustics::spectrum::{BlockTransform, BlockTransformConfig};
use brenn_acoustics::speech_direction::{Label, Report, SpeechDirection, SpeechDirectionConfig};
use brenn_acoustics::vad::{Reading, Vad, VadConfig};
use brenn_stage::saved::{Put, Take};
use brenn_stage::{Message, Planar, Span, StreamKey};
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const MICS: usize = 4;
const BLOCK: usize = 256;
const BLOCKS: usize = 300;
const SCALE: f32 = 16000.0 / 343.0;
/// The block after which the stream is lost and taken up elsewhere.
const LOST_AT: usize = 150;
const ALL: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

fn config(points: usize) -> SpeechDirectionConfig {
    SpeechDirectionConfig {
        block: BLOCK,
        first_bin: 10,
        last_bin: 128,
        group: 2,
        min_marked: 3,
        noise_memory: 187.0,
        min_noise_blocks: 20,
        points,
        apart: 15f32.to_radians(),
        sources: 2,
        window: 64,
        min_voters: 3,
        observer: Observer(1),
    }
}

/// Runs `stage` over a source common to every microphone, louder in every
/// fourth stretch of 32 blocks, over noise of each microphone's own, and
/// returns the messages it reported, the allocations counted around it.
fn run(stage: &mut SpeechDirection, stated: &Calibration, look: &[Region]) -> (usize, u64) {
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
    let mut saved = Vec::with_capacity(1 << 20);
    let mut reports = 0usize;

    let ((), allocations) = counting_alloc::allocations(|| {
        let mut count = |_: Message<Report>| reports += 1;
        for l in 0..BLOCKS {
            if l == LOST_AT {
                transform.lost();
                vad.lost();
                stage.lost();
            }
            if l == 120 {
                stage.set_calibration(stated).unwrap();
            }
            if l == 130 {
                saved.clear();
                stage.save(&mut Put::new(&mut saved));
                stage.restore(&mut Take::new(&saved)).unwrap();
            }
            let span = Span::from_len((l * BLOCK) as u64, BLOCK as u64).unwrap();
            transform
                .process(&source, span, &mut |spectra| {
                    let mut speech = false;
                    vad.process(spectra, None, &mut |m: Message<Reading>| {
                        speech = m.body.speech;
                    })
                    .unwrap();
                    let label = usize::from(!speech);
                    stage
                        .process(spectra, vad.marks(), Some(label), !speech)
                        .unwrap();
                })
                .unwrap();
            if (l + 1) % 32 == 0 {
                for label in 0..2 {
                    stage.read(label, 31, &[], &[], &mut count).unwrap();
                    stage.read(label, 31, look, look, &mut count).unwrap();
                }
            }
        }
    });
    (reports, allocations)
}

fn labels() -> [Label; 2] {
    [
        Label {
            kind: Kind::Talker,
            subtract: true,
        },
        Label {
            kind: Kind::NotTalker,
            subtract: false,
        },
    ]
}

/// A calibration at 129 points, read between them at every bin.
fn stated() -> Calibration {
    const POINTS: usize = 129;
    let gains: Vec<f32> = (0..MICS * POINTS)
        .map(|i| 1.0 + 0.1 * (i % 7) as f32)
        .collect();
    let phases: Vec<f32> = (0..MICS * POINTS)
        .map(|i| -0.01 * (i % POINTS) as f32 * (i / POINTS) as f32)
        .collect();
    Calibration::new(MICS, POINTS, &gains, &phases).unwrap()
}

#[test]
fn on_a_line_processing_reading_and_setting_allocate_nothing() {
    let line = LineArray::new(MICS, 1.54).unwrap();
    let layout = line.layout(SCALE).unwrap();
    let mut stage = SpeechDirection::new(
        &layout,
        &Calibration::identity(MICS, 129).unwrap(),
        &ALL,
        &[1.0; 6],
        &labels(),
        config(401),
    )
    .unwrap();
    let look = [line
        .cone(60f32.to_radians(), 20f32.to_radians())
        .unwrap()
        .into()];
    let (reports, allocations) = run(&mut stage, &stated(), &look);
    assert_eq!(allocations, 0);
    assert!(reports > 0);
}

#[test]
fn on_a_square_processing_reading_and_setting_allocate_nothing() {
    let h = 0.025;
    let square = Layout::new(
        &[[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]],
        SCALE,
    )
    .unwrap();
    let mut stage = SpeechDirection::new(
        &square,
        &Calibration::identity(MICS, 129).unwrap(),
        &ALL,
        &[1.0; 6],
        &labels(),
        config(800),
    )
    .unwrap();
    let look = [
        Cone::new([0.0; 3], [1.0, 0.0, 0.0], 0.0, 40f32.to_radians())
            .unwrap()
            .into(),
    ];
    let (reports, allocations) = run(&mut stage, &stated(), &look);
    assert_eq!(allocations, 0);
    assert!(reports > 0);
}
