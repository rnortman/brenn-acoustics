//! The canceller for one microphone allocates nothing per call: after
//! set-up, a reference stage driving two sixteen-partition cancellers on two
//! channels of one source, sharing one working space, over more than two
//! hundred blocks in spans that are not multiples of a block, through
//! sources and a sink that hand out pieces of a few frames, every view read
//! into buffers made beforehand; a block from a view built from parts;
//! `flush` of a tail, `lost`, `set`, `set_filter`, `read_filter`, and a save
//! into a vector with room and a restore from it, are counted by a global
//! allocator that counts this thread's allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::kalman_mic::{
    MicBlock, MicCanceller, MicConfig, MicFrames, MicObservation, MicRoom, Workspace,
};
use brenn_acoustics::reference_spectra::{BLOCK, ReferenceBlock, ReferenceSpectra, bin_powers};
use brenn_acoustics::spectrum::Complex;
use brenn_stage::saved::{Put, Take};
use brenn_stage::{Message, Pieces, Planar, PlanarMut, Span, StreamKey};
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const MICS: usize = 2;
const PARTITIONS: usize = 16;
const BINS: usize = BLOCK + 1;
const BLOCKS: usize = 210;
/// Frames in all: the last block left partial, for the tail.
const LEN: usize = BLOCKS * BLOCK + 100;
/// Frames per call, not a multiple of a block.
const SPAN: usize = 777;
/// The most frames in a piece a source or the sink hands out.
const PIECE: u64 = 5;

#[test]
fn processing_and_every_other_call_allocate_nothing() {
    let config = MicConfig {
        partitions: PARTITIONS,
        drift: 0.99999,
    };
    let mut cancellers = [
        MicCanceller::new(config).unwrap(),
        MicCanceller::new(config).unwrap(),
    ];
    let mut space = Workspace::new(PARTITIONS).unwrap();
    let mut stage = ReferenceSpectra::new(PARTITIONS).unwrap();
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
    let filter = noise(PARTITIONS * BLOCK, 1e-3, 9);
    let mut read = vec![0.0f32; PARTITIONS * BLOCK];

    let reference_view = [reference.as_slice()];
    let mic_views: Vec<&[f32]> = mics.iter().map(|m| m.as_slice()).collect();
    let mut out_views: Vec<&mut [f32]> = outs.iter_mut().map(|o| o.as_mut_slice()).collect();
    let reference_source = Pieces::new(
        Planar::new(StreamKey(0), 0, &reference_view).unwrap(),
        PIECE,
    );
    let mic_source = Pieces::new(Planar::new(StreamKey(1), 0, &mic_views).unwrap(), PIECE);
    let mut sink = Pieces::new(PlanarMut::new(0, &mut out_views).unwrap(), PIECE);
    let mut messages = 0usize;
    let mut views = 0usize;
    let mut residual = vec![Complex::default(); MICS * BINS];
    let mut echo_power = vec![0.0f32; MICS * BINS];
    let mut spectra = vec![Complex::default(); PARTITIONS * BINS];
    let mut powers = vec![0.0f32; PARTITIONS * BINS];
    let mut weights = vec![Complex::default(); PARTITIONS * BINS];
    let mut variance = vec![0.0f32; PARTITIONS * BINS];
    let mut error_power = vec![0.0f32; BINS];
    let mut last = Span::new(0, 0).unwrap();
    let mut tails = 0usize;
    let mut saved = Vec::with_capacity(64 * 1024);

    let ((), allocations) = counting_alloc::allocations(|| {
        let mut start = 0;
        while start < LEN {
            let end = (start + SPAN).min(LEN);
            let span = Span::new(start as u64, end as u64).unwrap();
            stage
                .process(&reference_source, span, &mut |block| {
                    for (c, canceller) in cancellers.iter_mut().enumerate() {
                        canceller
                            .process(
                                &mut space,
                                block,
                                MicFrames {
                                    source: &mic_source,
                                    channel: c,
                                },
                                MicRoom {
                                    sink: &mut sink,
                                    channel: c,
                                },
                                &mut |_: Message<MicObservation>| messages += 1,
                                &mut |view: MicBlock<'_>| {
                                    residual[c * BINS..(c + 1) * BINS]
                                        .copy_from_slice(view.residual().channel(0));
                                    echo_power[c * BINS..(c + 1) * BINS]
                                        .copy_from_slice(view.echo_power());
                                    views += 1;
                                },
                            )
                            .unwrap();
                    }
                    for p in 0..PARTITIONS {
                        spectra[p * BINS..(p + 1) * BINS].copy_from_slice(block.spectrum(p));
                    }
                    last = block.span();
                })
                .unwrap();
            start = end;
        }

        // The last block again, after a discontinuity, from a view built
        // from parts.
        bin_powers(&spectra, &mut powers);
        let built =
            ReferenceBlock::new(StreamKey(0), last, false, 0.01, &spectra, &powers).unwrap();
        cancellers[1].lost();
        cancellers[1]
            .process(
                &mut space,
                built,
                MicFrames {
                    source: &mic_source,
                    channel: 1,
                },
                MicRoom {
                    sink: &mut sink,
                    channel: 1,
                },
                &mut |_: Message<MicObservation>| messages += 1,
                &mut |_| views += 1,
            )
            .unwrap();

        // Saved and restored over itself.
        cancellers[0].save(&mut Put::new(&mut saved));
        cancellers[0].restore(&mut Take::new(&saved)).unwrap();
        stage.lost(&mut |tail| {
            tails += 1;
            for (c, canceller) in cancellers.iter_mut().enumerate() {
                canceller
                    .flush(
                        &mut space,
                        tail,
                        MicFrames {
                            source: &mic_source,
                            channel: c,
                        },
                        MicRoom {
                            sink: &mut sink,
                            channel: c,
                        },
                    )
                    .unwrap();
            }
        });
        cancellers[1].lost();
        weights.copy_from_slice(cancellers[1].weights());
        variance.copy_from_slice(cancellers[1].variance());
        error_power.copy_from_slice(cancellers[1].error_power());
        let (blocks, start) = (cancellers[1].blocks(), cancellers[1].start());
        cancellers[0]
            .set(&weights, &variance, &error_power, blocks, start)
            .unwrap();
        cancellers[1].set_filter(&mut space, &filter, 1e-3).unwrap();
        cancellers[1].read_filter(&mut space, &mut read).unwrap();
    });

    assert_eq!(allocations, 0);
    assert_eq!(messages, BLOCKS * MICS + 1);
    assert_eq!(views, BLOCKS * MICS + 1);
    assert_eq!(tails, 1);
    assert!(residual.iter().any(|v| *v != Complex::default()));
    assert!(echo_power.iter().any(|p| *p > 0.0));
    assert!(read.iter().all(|t| t.is_finite()));
}
