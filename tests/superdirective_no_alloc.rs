//! The superdirective beams allocate nothing per call: after set-up, beams
//! over spans of uneven length through a source and a sink that hand out
//! pieces of a few frames, a region set mid-stream, a calibration set
//! mid-stream, and `lost`, are counted by a global allocator that counts this
//! thread's allocations.

mod counting_alloc;
mod signals;
mod spans;

use brenn_acoustics::array::LineArray;
use brenn_acoustics::calibration::Calibration;
use brenn_acoustics::region::Region;
use brenn_acoustics::superdirective::{SuperdirectiveBeams, SuperdirectiveConfig};
use brenn_stage::{Pieces, Planar, PlanarMut, StreamKey};
use signals::noise;
use spans::in_spans;
use std::f32::consts::PI;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const MICS: usize = 4;
const LEN: usize = 3000;
/// Where the stream is lost and taken up again.
const LOST_AT: usize = 1500;
/// The most frames in a piece the source and the sink hand out.
const PIECE: u64 = 5;
/// Frames per metre at a nominal 16 kHz and 343 m/s.
const SCALE: f32 = 16000.0 / 343.0;

fn line() -> LineArray {
    LineArray::new(MICS, 1.54).unwrap()
}

fn mics() -> Vec<Vec<f32>> {
    (0..MICS).map(|m| noise(LEN, 0.1, 1 + m as u64)).collect()
}

#[test]
fn the_superdirective_beams_allocate_nothing() {
    let layout = line().layout(SCALE).unwrap();
    let regions = [0.5, 1.5, 2.5].map(|angle| line().cone(angle, 0.0).map(Region::from).unwrap());
    let config = SuperdirectiveConfig {
        half_width: 64,
        min_white_noise_gain: 0.1,
    };
    let identity = Calibration::identity(MICS, 2).unwrap();
    let mut beams = SuperdirectiveBeams::new(&layout, &identity, &regions, config).unwrap();
    // Gains and delays that differ by microphone, at two points.
    let stated = Calibration::new(
        MICS,
        2,
        &[1.0, 1.0, 0.8, 0.8, 1.25, 1.25, 0.9, 0.9],
        &[0.0, 0.0, 0.0, -PI, 0.0, 0.0, 0.0, -2.0 * PI],
    )
    .unwrap();
    let moved = line().cone(2.0, 0.0).map(Region::from).unwrap();
    let mics = mics();
    let views: Vec<&[f32]> = mics.iter().map(Vec::as_slice).collect();
    let source = Pieces::new(Planar::new(StreamKey(1), 0, &views).unwrap(), PIECE);
    let mut out = vec![vec![0.0f32; LEN]; regions.len()];
    let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
    let mut sink = Pieces::new(PlanarMut::new(0, &mut slices).unwrap(), PIECE);
    let mut written = 0u64;

    let ((), allocations) = counting_alloc::allocations(|| {
        in_spans(0, LOST_AT, |span| {
            written += beams.process(&source, span, &mut sink).unwrap().len();
        });
        beams.set_region(1, &moved).unwrap();
        beams.set_calibration(&stated).unwrap();
        written += beams.lost(&mut sink).unwrap().len();
        in_spans(LOST_AT, LEN, |span| {
            written += beams.process(&source, span, &mut sink).unwrap().len();
        });
        written += beams.lost(&mut sink).unwrap().len();
    });

    assert_eq!(allocations, 0);
    assert_eq!(written, LEN as u64);
}
