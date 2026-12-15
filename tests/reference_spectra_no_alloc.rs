//! The reference's pre-processing allocates nothing per call: after set-up,
//! `process` over more than a hundred blocks in spans that are not multiples
//! of a block, through a source that hands out pieces of a few frames, every
//! block's view read into buffers made beforehand and rebuilt from them by
//! the views' constructors, `bin_powers`, a save into a vector with room and
//! a restore from it, `lost` with a tail, and `set`, are counted by a global
//! allocator that counts this thread's allocations.

mod counting_alloc;
mod signals;
mod spans;

use brenn_acoustics::reference_spectra::{
    BLOCK, ReferenceBlock, ReferenceSpectra, ReferenceTail, bin_powers,
};
use brenn_acoustics::spectrum::Complex;
use brenn_stage::saved::{Put, Take};
use brenn_stage::{Pieces, Planar, Span, StreamKey};
use signals::noise;
use spans::in_spans;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const HISTORY: usize = 16;
const BINS: usize = BLOCK + 1;
const BLOCKS: usize = 130;
/// Frames in all: the last block left partial, for `lost` to hand.
const LEN: usize = BLOCKS * BLOCK + 100;
/// The most frames in a piece the source hands out.
const PIECE: u64 = 5;

#[test]
fn processing_and_every_other_call_allocate_nothing() {
    let mut stage = ReferenceSpectra::new(HISTORY).unwrap();
    let reference = noise(LEN, 0.1, 1);
    let channels = [reference.as_slice()];
    let source = Pieces::new(Planar::new(StreamKey(0), 0, &channels).unwrap(), PIECE);
    let mut spectra = vec![Complex::default(); HISTORY * BINS];
    let mut powers = vec![0.0f32; HISTORY * BINS];
    let mut recomputed = vec![0.0f32; BINS];
    let previous = noise(BLOCK, 0.1, 2);
    let mut saved = Vec::with_capacity(64 * 1024);
    let mut blocks = 0usize;
    let mut rebuilt = 0usize;
    let mut tails = 0usize;

    let ((), allocations) = counting_alloc::allocations(|| {
        in_spans(0, LEN, |span: Span| {
            stage
                .process(&source, span, &mut |view: ReferenceBlock<'_>| {
                    for p in 0..HISTORY {
                        spectra[p * BINS..(p + 1) * BINS].copy_from_slice(view.spectrum(p));
                        powers[p * BINS..(p + 1) * BINS].copy_from_slice(view.power(p));
                    }
                    bin_powers(view.spectrum(0), &mut recomputed);
                    let built = ReferenceBlock::new(
                        view.stream(),
                        view.span(),
                        view.held(),
                        view.mean_square(),
                        &spectra,
                        &powers,
                    )
                    .unwrap();
                    rebuilt += usize::from(built.power(0) == recomputed.as_slice());
                    blocks += 1;
                })
                .unwrap();
        });
        // Saved with a partial block waiting, and restored over itself.
        stage.save(&mut Put::new(&mut saved));
        stage.restore(&mut Take::new(&saved)).unwrap();
        stage.lost(&mut |tail: ReferenceTail<'_>| {
            for p in 0..HISTORY {
                spectra[p * BINS..(p + 1) * BINS].copy_from_slice(tail.spectrum(p));
            }
            ReferenceTail::new(tail.stream(), tail.span(), &spectra).unwrap();
            tails += 1;
        });
        stage.set(&previous, &spectra).unwrap();
    });

    assert_eq!(allocations, 0);
    assert_eq!(blocks, BLOCKS);
    assert_eq!(rebuilt, BLOCKS);
    assert_eq!(tails, 1);
    assert!(stage.spectrum(0).iter().any(|v| *v != Complex::default()));
}
