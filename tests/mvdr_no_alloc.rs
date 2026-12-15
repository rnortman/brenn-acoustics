//! The beams that suppress learned noise allocate nothing per call: after
//! set-up, spans through `process`, a `set_calibration`, a `set_beam` with
//! statistics and known places and one with nothing learned and none
//! mid-stream, a refused `set_beam`, and a `lost`, are counted by a global
//! allocator that counts this thread's allocations.

mod counting_alloc;
mod signals;
mod spans;

use brenn_acoustics::array::LineArray;
use brenn_acoustics::calibration::Calibration;
use brenn_acoustics::mvdr::{MvdrBeams, MvdrConfig, MvdrError};
use brenn_acoustics::noise::Learned;
use brenn_acoustics::region::Region;
use brenn_acoustics::spectrum::Complex;
use brenn_stage::{Pieces, Planar, PlanarMut, StreamKey};
use signals::noise;
use spans::in_spans;
use std::f32::consts::PI;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const MICS: usize = 4;
const BLOCK: usize = 256;
const LEN: usize = 3000;
/// Where the beams are designed again, and the stream lost and taken up.
const SET_AT: usize = 1000;
const LOST_AT: usize = 2000;
/// The most frames in a piece the source and the sink hand out.
const PIECE: u64 = 5;

#[test]
fn the_mvdr_beams_allocate_nothing() {
    let line = LineArray::new(MICS, 1.54).unwrap();
    let layout = line.layout(16000.0 / 343.0).unwrap();
    let regions = [0.5, 1.5, 2.5].map(|angle| line.cone(angle, 0.0).map(Region::from).unwrap());
    let known = [0.3, 2.9].map(|angle| line.cone(angle, 0.0).map(Region::from).unwrap());
    let config = MvdrConfig {
        block: BLOCK,
        half_width: 64,
        min_white_noise_gain: 0.1,
        loading: 0.01,
        settled: 32,
        known_places: 4,
        known_power: 1.0,
    };
    let identity = Calibration::identity(MICS, 2).unwrap();
    let mut beams = MvdrBeams::new(&layout, &identity, &regions, config).unwrap();
    // Gains and delays that differ by microphone, at two points.
    let stated = Calibration::new(
        MICS,
        2,
        &[1.0, 1.0, 0.8, 0.8, 1.25, 1.25, 0.9, 0.9],
        &[0.0, 0.0, 0.0, -PI, 0.0, 0.0, 0.0, -2.0 * PI],
    )
    .unwrap();
    // Statistics of noise independent in each microphone, every bin settled.
    let mut covariances = vec![Complex { re: 0.0, im: 0.0 }; (BLOCK + 1) * MICS * MICS];
    for bin in covariances.as_chunks_mut::<{ MICS * MICS }>().0 {
        for m in 0..MICS {
            bin[m * MICS + m] = Complex { re: 1.0, im: 0.0 };
        }
    }
    let updates = vec![40u32; BLOCK + 1];
    let learned = Learned::new(BLOCK, MICS, &covariances, &updates).unwrap();
    let too_many = [known[0]; 5];
    let mics: Vec<Vec<f32>> = (0..MICS).map(|m| noise(LEN, 0.1, 1 + m as u64)).collect();
    let views: Vec<&[f32]> = mics.iter().map(Vec::as_slice).collect();
    let source = Pieces::new(Planar::new(StreamKey(1), 0, &views).unwrap(), PIECE);
    let mut out = vec![vec![0.0f32; LEN]; regions.len()];
    let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
    let mut sink = Pieces::new(PlanarMut::new(0, &mut slices).unwrap(), PIECE);
    let mut written = 0u64;
    let mut refused = None;

    let ((), allocations) = counting_alloc::allocations(|| {
        in_spans(0, SET_AT, |span| {
            written += beams.process(&source, span, &mut sink).unwrap().len();
        });
        beams.set_calibration(&stated).unwrap();
        beams
            .set_beam(1, &regions[1], Some(learned), &known)
            .unwrap();
        beams.set_beam(2, &regions[0], None, &[]).unwrap();
        refused = beams
            .set_beam(0, &regions[0], Some(learned), &too_many)
            .err();
        in_spans(SET_AT, LOST_AT, |span| {
            written += beams.process(&source, span, &mut sink).unwrap().len();
        });
        written += beams.lost(&mut sink).unwrap().len();
        in_spans(LOST_AT, LEN, |span| {
            written += beams.process(&source, span, &mut sink).unwrap().len();
        });
        written += beams.lost(&mut sink).unwrap().len();
    });

    assert_eq!(allocations, 0);
    assert_eq!(refused, Some(MvdrError::TooManyKnown { given: 5, most: 4 }));
    assert_eq!(written, LEN as u64);
}
