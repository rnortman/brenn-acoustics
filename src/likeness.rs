//! The steering towards a region over a band, [`steering`], and the phases
//! of one bin of every microphone, [`phases`], that the stages scoring
//! watched regions share.
//!
//! The steering takes a region's advances, which its caller reads from the
//! region's centre through [`Layout::arrivals`](crate::array::Layout::arrivals),
//! never its width, and each microphone's phase from a [`Calibration`].

use crate::calibration::Calibration;
use crate::delay::unit_phasor;
use crate::spectrum::{Complex, Spectra};
use std::f64::consts::PI;

/// Writes the steering towards a region of advances `advances`, one per
/// microphone in frames, over bins `first_bin..=last_bin` of a block of
/// `block` frames into `out`, with each microphone's phase as `calibration`
/// states it: `exp(-i (omega_k a_m + φ_m(k / (2 block))))` in `f32`, with
/// `omega_k = pi k / block`, at `(k - first_bin) * M + m` for `M`
/// microphones. The conjugate of the phase the model puts on microphone `m`,
/// so that a source at the region sums in phase. The calibration's gains are
/// not read. The phase is subtracted from `-omega_k a_m`, so a calibration
/// that states no phase leaves every entry as it is without one, to the bit.
/// Costs `K M` sine and cosine pairs and `K M` interpolations for `K` bins
/// and allocates nothing. Panics where `calibration` is of fewer microphones
/// than `advances` or a bin is above `block`: its callers refuse both first.
pub(crate) fn steering(
    advances: &[f64],
    calibration: &Calibration,
    block: usize,
    first_bin: usize,
    last_bin: usize,
    out: &mut [Complex],
) {
    let mics = advances.len();
    for k in first_bin..=last_bin {
        let v = k as f64 / (2 * block) as f64;
        for (m, &advance) in advances.iter().enumerate() {
            let phase = calibration
                .at(m, v)
                .expect("a microphone and a bin its caller checked")
                .phase;
            let turn = -PI * k as f64 / block as f64 * advance - phase;
            out[(k - first_bin) * mics + m] = Complex::new(turn.cos() as f32, turn.sin() as f32);
        }
    }
}

/// Writes bin `k`'s phase of channels `0..units.len()` of `spectra` into
/// `units`; false, with `units` partly written, where a value is zero.
pub(crate) fn phases(spectra: &Spectra<'_>, k: usize, units: &mut [Complex]) -> bool {
    for (c, unit) in units.iter_mut().enumerate() {
        match unit_phasor(spectra.channel(c)[k]) {
            Some(u) => *unit = u,
            None => return false,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::{gain_and_delay, identity, shaped};

    const BLOCK: usize = 256;
    const FIRST: usize = 10;
    const LAST: usize = 128;

    /// Four microphones' advances, in frames, none of them on a grid.
    const ADVANCES: [f64; 4] = [-1.7, -0.45, 0.6, 1.55];

    fn table(calibration: &Calibration) -> Vec<Complex> {
        let mut out = vec![Complex::ZERO; (LAST - FIRST + 1) * ADVANCES.len()];
        steering(&ADVANCES, calibration, BLOCK, FIRST, LAST, &mut out);
        out
    }

    fn bits(table: &[Complex]) -> Vec<(u32, u32)> {
        table
            .iter()
            .map(|x| (x.re.to_bits(), x.im.to_bits()))
            .collect()
    }

    /// Checks every entry of `table` against `exp(-i (omega_k a_m + φ_m))`,
    /// `φ_m` read from `calibration` at the entry's own frequency.
    fn holds_the_stated_phase(table: &[Complex], calibration: &Calibration) {
        let mics = ADVANCES.len();
        for k in FIRST..=LAST {
            for (m, &a) in ADVANCES.iter().enumerate() {
                let phase = calibration.at(m, k as f64 / (2 * BLOCK) as f64).unwrap();
                let turn = -(PI * k as f64 / BLOCK as f64 * a + phase.phase);
                let got = table[(k - FIRST) * mics + m];
                let error = (f64::from(got.re) - turn.cos()).hypot(f64::from(got.im) - turn.sin());
                assert!(error < 1e-6, "bin {k}, microphone {m}: {got:?}");
            }
        }
    }

    #[test]
    fn with_no_stated_difference_the_steering_is_the_geometry_s_to_the_bit() {
        let mics = ADVANCES.len();
        let want: Vec<Complex> = (FIRST..=LAST)
            .flat_map(|k| {
                ADVANCES.iter().map(move |&a| {
                    let turn = -PI * k as f64 / BLOCK as f64 * a;
                    Complex::new(turn.cos() as f32, turn.sin() as f32)
                })
            })
            .collect();
        assert_eq!(bits(&table(&identity(mics))), bits(&want));
        let fine = Calibration::identity(mics, BLOCK + 1).unwrap();
        assert_eq!(bits(&table(&fine)), bits(&want));
    }

    #[test]
    fn a_stated_phase_is_taken_off_and_a_stated_gain_is_not_read() {
        let delays = [0.0, 1.0, -0.5, 2.25];
        let calibration = gain_and_delay(&[1.0; 4], &delays);
        holds_the_stated_phase(&table(&calibration), &calibration);
        let louder = gain_and_delay(&[1.0, 0.5, 2.0, 0.8], &delays);
        assert_eq!(bits(&table(&louder)), bits(&table(&calibration)));
    }

    #[test]
    fn a_shaped_response_is_read_at_each_bin_s_own_frequency() {
        // 24 points over the band of 257 bins: bin 15 lies between grid
        // points 1 and 2, and the response read there is neither's.
        let calibration = shaped(ADVANCES.len(), 24);
        let step = 1.0 / (2 * 23) as f64;
        let v = 15.0 / (2 * BLOCK) as f64;
        assert!(step < v && v < 2.0 * step);
        for m in 1..ADVANCES.len() {
            let between = calibration.at(m, v).unwrap();
            for point in [step, 2.0 * step] {
                let at = calibration.at(m, point).unwrap();
                assert!((between.phase - at.phase).abs() > 1e-3, "{m}");
                assert!((between.gain - at.gain).abs() > 1e-4, "{m}");
            }
        }
        holds_the_stated_phase(&table(&calibration), &calibration);
    }
}
