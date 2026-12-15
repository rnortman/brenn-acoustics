//! The detector allocates nothing per call: after set-up, `process` over a
//! few hundred blocks of four channels, with and without known power, a
//! `lost` and spans taken up at another index, and a save into a vector
//! with room and a restore from it, are counted by a global allocator that
//! counts this thread's allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::spectrum::{Complex, Spectra};
use brenn_acoustics::vad::{Reading, Vad, VadConfig};
use brenn_stage::saved::{Put, Take};
use brenn_stage::{Message, Span, StreamKey};
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const CHANNELS: usize = 4;
const BLOCK: usize = 256;
const BINS: usize = BLOCK + 1;
const BLOCKS: usize = 300;
/// The block after which the stream is lost and taken up elsewhere.
const LOST_AT: usize = 150;

#[test]
fn processing_and_lost_allocate_nothing() {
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
    // Spectra of random values, louder in every fourth block.
    let values: Vec<Complex> = noise(2 * BLOCKS * CHANNELS * BINS, 1.0, 3)
        .chunks(2)
        .enumerate()
        .map(|(i, pair)| {
            let gain = if (i / (CHANNELS * BINS)).is_multiple_of(4) {
                8.0
            } else {
                1.0
            };
            Complex {
                re: pair[0] * gain,
                im: pair[1] * gain,
            }
        })
        .collect();
    let known: Vec<f32> = noise(CHANNELS * BINS, 1.0, 4)
        .iter()
        .map(|x| x.abs())
        .collect();
    let mut readings = 0usize;
    let mut speech = 0usize;
    let mut saved = Vec::with_capacity(64 * 1024);

    let ((), allocations) = counting_alloc::allocations(|| {
        let mut count = |message: Message<Reading>| {
            readings += 1;
            speech += usize::from(message.body.speech);
        };
        for l in 0..BLOCKS {
            let first = if l < LOST_AT { l } else { l + 1000 };
            let span = Span::from_len((first * BLOCK) as u64, BLOCK as u64).unwrap();
            let block = &values[l * CHANNELS * BINS..(l + 1) * CHANNELS * BINS];
            let spectra = Spectra::new(StreamKey(2), span, CHANNELS, block).unwrap();
            let known = l.is_multiple_of(2).then_some(known.as_slice());
            vad.process(spectra, known, &mut count).unwrap();
            if l + 1 == LOST_AT {
                saved.clear();
                vad.save(&mut Put::new(&mut saved));
                vad.restore(&mut Take::new(&saved)).unwrap();
                vad.lost();
            }
        }
    });

    assert_eq!(allocations, 0);
    assert_eq!(readings, BLOCKS);
    assert!(speech > 0 && vad.marks().len() == BINS);
}
