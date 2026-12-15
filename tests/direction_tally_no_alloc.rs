//! The tally allocates nothing per call: after set-up, groups of four
//! channels' evidence pushed past the window, some voting and some not, some
//! with an own place, readings over every count of groups, the groups handed
//! out, a discontinuity, and the tally saved into a vector with room and
//! restored from it, are counted by a global allocator that counts this
//! thread's allocations.

mod counting_alloc;
mod signals;

use brenn_acoustics::direction_tally::{Tally, TallyConfig};
use brenn_acoustics::pair_spectra::{PairBand, PairSums};
use brenn_acoustics::region::{Cone, Region};
use brenn_acoustics::spectrum::Complex;
use brenn_stage::Span;
use brenn_stage::saved::{Put, Take};
use signals::noise;

#[global_allocator]
static GLOBAL: counting_alloc::Counting = counting_alloc::Counting;

const CHANNELS: usize = 4;
const BLOCK: usize = 256;
const GROUP: u64 = 2 * BLOCK as u64;
const WINDOW: usize = 64;
const GROUPS: usize = 3 * WINDOW;

#[test]
fn pushing_reading_and_saving_allocate_nothing() {
    let band = PairBand::all(CHANNELS, BLOCK, 10, 128).unwrap();
    let config = TallyConfig {
        window: WINDOW,
        min_marked: 3,
        min_voters: 3,
    };
    let mut tally = Tally::new(&band, config).unwrap();
    let mut restored = Tally::new(&band, config).unwrap();
    let values: Vec<Complex> = noise(2 * band.len(), 1.0, 7)
        .chunks(2)
        .map(|pair| Complex {
            re: pair[0],
            im: pair[1],
        })
        .collect();
    let mut sums = PairSums::new(&band);
    let mut into = PairSums::new(&band);
    let place: Region = Cone::new([0.0; 3], [1.0, 0.0, 0.0], 1.0, 0.0)
        .unwrap()
        .into();
    let mut saved = Vec::with_capacity(1 << 20);
    let (mut voted, mut summed, mut owned) = (0, 0, 0);

    let ((), allocations) = counting_alloc::allocations(|| {
        for g in 0..GROUPS {
            let used = if g % 5 == 0 { 2 } else { 3 + g as u64 };
            sums.set(&values, used).unwrap();
            let span = Span::from_len(g as u64 * GROUP, GROUP).unwrap();
            let own = (g % 2 == 0).then_some(place);
            voted += usize::from(tally.push(span, &sums, own).unwrap());
            for n in [1, 31, WINDOW] {
                let reading = tally.read(n, &mut into).unwrap().unwrap();
                summed += usize::from(reading.summed);
            }
            owned += tally.groups(31).filter(|group| group.own.is_some()).count();
            if g == GROUPS / 2 {
                saved.clear();
                tally.save(&mut Put::new(&mut saved));
                let mut take = Take::new(&saved);
                restored.restore(&mut take).unwrap();
                take.finish().unwrap();
            }
        }
        tally.lost();
    });

    assert_eq!(allocations, 0);
    assert!(voted > 0 && summed > 0 && owned > 0);
    assert_eq!(tally.held(), 0);
    assert_eq!(restored.held(), WINDOW);
}
