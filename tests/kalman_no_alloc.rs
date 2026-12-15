//! The Kalman canceller allocates nothing per call: after set-up, `process`
//! over more than two hundred blocks of a four-microphone, sixteen-partition
//! canceller, in spans that are not multiples of a block, through sources and
//! a sink that hand out pieces of a few frames, every block's view read into
//! buffers made beforehand, then a save into a vector
//! with room and a restore from it, `lost`, `set_filter` and `read_filter`,
//! are counted by a global allocator that counts this thread's
//! allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::kalman_echo::{
    BLOCK, CancelledBlock, KalmanCanceller, KalmanConfig, Observation,
};
use brenn_acoustics::spectrum::Complex;
use brenn_stage::saved::{Put, Take};
use brenn_stage::{Message, Pieces, Planar, PlanarMut, Span, StreamKey};
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const MICS: usize = 4;
const PARTITIONS: usize = 16;
const BLOCKS: usize = 210;
/// Frames in all: the last block left partial, for `lost` to write.
const LEN: usize = BLOCKS * BLOCK + 100;
/// Frames per call, not a multiple of a block.
const SPAN: usize = 777;
/// The most frames in a piece a source or the sink hands out.
const PIECE: u64 = 5;

#[test]
fn processing_and_every_other_call_allocate_nothing() {
    let mut canceller = KalmanCanceller::new(KalmanConfig {
        mics: MICS,
        partitions: PARTITIONS,
        drift: 0.99999,
    })
    .unwrap();
    let reference = noise(LEN, 0.1, 1);
    let mics: Vec<Vec<f32>> = (0..MICS)
        .map(|m| {
            let near = noise(LEN, 0.01, 2 + m as u64);
            // An echo of the reference, one frame later per microphone.
            (0..LEN)
                .map(|n| near[n] + 0.5 * if n > m { reference[n - m - 1] } else { 0.0 })
                .collect()
        })
        .collect();
    let mut outs = vec![vec![0.0f32; LEN]; MICS];
    let filters = vec![noise(PARTITIONS * BLOCK, 1e-3, 9); MICS];
    let mut read = vec![0.0f32; PARTITIONS * BLOCK];

    let reference_view = [reference.as_slice()];
    let mic_views: Vec<&[f32]> = mics.iter().map(|m| m.as_slice()).collect();
    let filter_views: Vec<&[f32]> = filters.iter().map(|f| f.as_slice()).collect();
    let mut out_views: Vec<&mut [f32]> = outs.iter_mut().map(|o| o.as_mut_slice()).collect();
    let reference_source = Pieces::new(
        Planar::new(StreamKey(0), 0, &reference_view).unwrap(),
        PIECE,
    );
    let mic_source = Pieces::new(Planar::new(StreamKey(1), 0, &mic_views).unwrap(), PIECE);
    let mut sink = Pieces::new(PlanarMut::new(0, &mut out_views).unwrap(), PIECE);
    let mut messages = 0usize;
    let mut views = 0usize;
    let mut residual = vec![Complex::default(); MICS * (BLOCK + 1)];
    let mut echo_power = vec![0.0f32; MICS * (BLOCK + 1)];
    let mut written = 0u64;
    let mut saved = Vec::with_capacity(256 * 1024);

    let (lost, allocations) = counting_alloc::allocations(|| {
        let mut start = 0;
        while start < LEN {
            let end = (start + SPAN).min(LEN);
            let span = Span::new(start as u64, end as u64).unwrap();
            written += canceller
                .process(
                    &reference_source,
                    &mic_source,
                    span,
                    &mut sink,
                    &mut |_: Message<Observation>| messages += 1,
                    &mut |view: CancelledBlock<'_>| {
                        let spectra = view.residual();
                        for c in 0..spectra.channels() {
                            let bins = spectra.bins();
                            residual[c * bins..(c + 1) * bins].copy_from_slice(spectra.channel(c));
                        }
                        echo_power.copy_from_slice(view.echo_power());
                        views += 1;
                    },
                )
                .unwrap()
                .len();
            start = end;
        }
        // Saved with a partial block held, and restored over itself.
        canceller.save(&mut Put::new(&mut saved));
        canceller.restore(&mut Take::new(&saved)).unwrap();
        let lost = canceller.lost(&mut sink).unwrap();
        canceller.set_filter(&filter_views, 1e-3).unwrap();
        canceller.read_filter(MICS - 1, &mut read).unwrap();
        lost
    });

    assert_eq!(allocations, 0);
    assert_eq!(messages, BLOCKS * MICS);
    assert_eq!(views, BLOCKS);
    assert!(residual.iter().any(|v| *v != Complex::default()));
    assert!(echo_power.iter().any(|p| *p > 0.0));
    assert_eq!(written, (BLOCKS * BLOCK) as u64);
    assert_eq!(
        lost,
        Span::new((BLOCKS * BLOCK) as u64, LEN as u64).unwrap()
    );
    assert!(read.iter().all(|t| t.is_finite()));
}
