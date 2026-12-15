//! The evidence blocks allocate nothing per call: after set-up, blocks of
//! four channels added to a sum against the noise and without it, the noise
//! learned, sums added, cleared and set, the noise set and forgotten, and
//! each saved into a vector with room and restored from it, are counted by a
//! global allocator that counts this thread's allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::pair_spectra::{NoiseCross, PairBand, PairSums};
use brenn_acoustics::spectrum::{Complex, Spectra};
use brenn_stage::saved::{Put, Take};
use brenn_stage::{Span, StreamKey};
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const CHANNELS: usize = 4;
const BLOCK: usize = 256;
const BINS: usize = BLOCK + 1;
const BLOCKS: usize = 200;

#[test]
fn adding_learning_and_saving_allocate_nothing() {
    let band = PairBand::all(CHANNELS, BLOCK, 10, 128).unwrap();
    let mut group = PairSums::new(&band);
    let mut reading = PairSums::new(&band);
    let mut plain = PairSums::new(&band);
    let mut noise_cross = NoiseCross::new(&band, 187.0).unwrap();
    let values: Vec<Complex> = noise(2 * BLOCKS * CHANNELS * BINS, 1.0, 5)
        .chunks(2)
        .map(|pair| Complex {
            re: pair[0],
            im: pair[1],
        })
        .collect();
    let marks: Vec<bool> = (0..BINS).map(|k| k % 3 != 0).collect();
    let contents = vec![Complex { re: 0.5, im: -0.5 }; band.len()];
    let mut saved = Vec::with_capacity(64 * 1024);
    let mut used = 0usize;

    let ((), allocations) = counting_alloc::allocations(|| {
        for l in 0..BLOCKS {
            let span = Span::from_len((l * BLOCK) as u64, BLOCK as u64).unwrap();
            let block = &values[l * CHANNELS * BINS..(l + 1) * CHANNELS * BINS];
            let spectra = Spectra::new(StreamKey(3), span, CHANNELS, block).unwrap();
            if l.is_multiple_of(4) {
                noise_cross.learn(spectra).unwrap();
            } else {
                used += group
                    .add_block(spectra, &marks, Some(noise_cross.mean()))
                    .unwrap();
                plain.add_block(spectra, &marks, None).unwrap();
            }
            if l % 8 == 7 {
                reading.add(&group).unwrap();
                group.clear();
            }
            if l == BLOCKS / 2 {
                saved.clear();
                reading.save(&mut Put::new(&mut saved));
                noise_cross.save(&mut Put::new(&mut saved));
                let mut take = Take::new(&saved);
                reading.restore(&mut take).unwrap();
                noise_cross.restore(&mut take).unwrap();
                take.finish().unwrap();
                plain.set(&contents, 7).unwrap();
                noise_cross.set(&contents, 1).unwrap();
            }
        }
        noise_cross.forget();
    });

    assert_eq!(allocations, 0);
    assert!(used > 0 && reading.used() > 0 && plain.used() > 7);
    assert_eq!(noise_cross.seen(), 0);
}
