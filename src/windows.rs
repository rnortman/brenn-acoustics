//! Windows of two blocks under a taper, made from the blocks' spectra, and
//! the order in which a stack of them and its covariance are kept: the one
//! definition [`crate::sidelobe_noise`]'s statistics and
//! [`crate::sidelobe`]'s beams, applied to the same windows, must agree on
//! to the bit.
//!
//! **The window.** `S_t[k]`, `k = 0..=B`, is block `t`'s block transform as
//! [`crate::spectrum`] defines it. Window `t` is blocks `t - 1` and `t` under
//! the Hann taper `h[n] = 1/2 - 1/2 cos(pi n / B)`, `n = 0..2B`, and its
//! transform, bins `0..=B` of `2B` points, is had with no transform:
//!
//! ```text
//! R[k] = S_t[k] + (-1)^k S_{t-1}[k]                  the transform of [block t-1 ; block t]
//! X[k] = R[k] / 2 - R[k-1] / 4 - R[k+1] / 4          the same under the taper
//!        with R[-1] = conj(R[1]) and R[B+1] = conj(R[B-1])
//! ```
//!
//! Windows overlap by one block, and the tapers of the two windows that
//! cover a block sum to 1 at every frame: the real `2B`-point inverse
//! transforms of consecutive windows, added where they overlap, give the
//! frames back.
//!
//! **The stack.** For `M` microphones and `T` windows, entry `j M + m` of a
//! stacked vector is microphone `m` of the window `j` before the current
//! one. A covariance of order `D = M T` is kept as its upper triangle, row
//! after row: entry `(a, b)`, `a <= b`, at [`packed`]`(D, a, b)`,
//! `D (D + 1) / 2` values in all.
//!
//! **Clocks.** A window is two consecutive blocks of one channel of one
//! stream's clock in one epoch; nothing here reads an index, a rate or a
//! stream key, and the caller hands the blocks in order.

use crate::spectrum::Complex;

/// Writes into `out` the spectrum of the window of block `previous` then
/// block `current`, one channel's block transforms of two consecutive
/// blocks, under the taper. All three are `B + 1` bins, `B >= 2`; panics
/// otherwise.
pub(crate) fn window(previous: &[Complex], current: &[Complex], out: &mut [Complex]) {
    let bins = current.len();
    assert!(
        bins >= 3 && previous.len() == bins && out.len() == bins,
        "a window of {} and {} bins into {}",
        previous.len(),
        bins,
        out.len()
    );
    let joined = |k: usize| {
        if k.is_multiple_of(2) {
            current[k].add(previous[k])
        } else {
            current[k].sub(previous[k])
        }
    };
    let last = bins - 1;
    for (k, x) in out.iter_mut().enumerate() {
        let below = if k == 0 {
            joined(1).conj()
        } else {
            joined(k - 1)
        };
        let above = if k == last {
            joined(last - 1).conj()
        } else {
            joined(k + 1)
        };
        *x = joined(k).scale(0.5).sub(below.add(above).scale(0.25));
    }
}

/// The values of the upper triangle of a matrix of order `order`.
pub(crate) fn triangle(order: usize) -> usize {
    order * (order + 1) / 2
}

/// Where entry `(a, b)`, `a <= b < order`, of a matrix of order `order` sits
/// in its upper triangle kept row after row.
pub(crate) fn packed(order: usize, a: usize, b: usize) -> usize {
    debug_assert!(a <= b && b < order, "({a}, {b}) of order {order}");
    a * order - a * a.saturating_sub(1) / 2 + (b - a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::Fft;
    use crate::test_signals::{Noise, dft};
    use std::f64::consts::PI;

    /// The block transform of `frames`, by its definition.
    fn block_transform(frames: &[f32]) -> Vec<Complex> {
        let b = frames.len();
        let mut padded = vec![Complex::ZERO; b];
        padded.extend(frames.iter().map(|&x| Complex::new(x, 0.0)));
        dft(&padded, -1.0)[..=b]
            .iter()
            .map(|&(re, im)| Complex::new(re as f32, im as f32))
            .collect()
    }

    #[test]
    fn the_window_is_the_transform_of_the_tapered_blocks() {
        for block in [16, 256] {
            let mut noise = Noise(31 + block as u64);
            let frames = noise.take(2 * block);
            let (first, second) = frames.split_at(block);
            let mut got = vec![Complex::ZERO; block + 1];
            window(&block_transform(first), &block_transform(second), &mut got);
            let tapered: Vec<Complex> = frames
                .iter()
                .enumerate()
                .map(|(n, &x)| {
                    let h = 0.5 - 0.5 * (PI * n as f64 / block as f64).cos();
                    Complex::new((f64::from(x) * h) as f32, 0.0)
                })
                .collect();
            let want = dft(&tapered, -1.0);
            let size = want.iter().map(|w| w.0.hypot(w.1)).fold(0.0, f64::max);
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                let error = (f64::from(g.re) - w.0).hypot(f64::from(g.im) - w.1);
                assert!(error <= 1e-4 * size, "block {block}, bin {k}: {g:?} {w:?}");
            }
        }
    }

    #[test]
    fn the_tapers_sum_to_one() {
        let block = 64;
        let blocks = 12;
        let frames = Noise(5).take(block * blocks);
        let spectra: Vec<Vec<Complex>> = frames.chunks(block).map(block_transform).collect();
        let fft = Fft::new(2 * block);
        let mut out = vec![0.0f64; block * blocks + block];
        let mut x = vec![Complex::ZERO; block + 1];
        let mut full = vec![Complex::ZERO; 2 * block];
        for t in 1..blocks {
            window(&spectra[t - 1], &spectra[t], &mut x);
            full[..=block].copy_from_slice(&x);
            for k in 1..block {
                full[2 * block - k] = x[k].conj();
            }
            fft.inverse(&mut full);
            for (n, y) in full.iter().enumerate() {
                out[(t - 1) * block + n] += f64::from(y.re);
            }
        }
        let size = frames.iter().map(|x| x.abs()).fold(0.0, f32::max);
        // Blocks 1 to blocks - 2 are covered by two windows each.
        for n in block..(blocks - 1) * block {
            let error = (out[n] - f64::from(frames[n])).abs();
            assert!(error <= 1e-5 * f64::from(size), "frame {n}: {}", out[n]);
        }
    }

    #[test]
    fn the_packed_index_visits_the_upper_triangle_once_in_row_order() {
        for order in [1, 4, 20] {
            let mut next = 0;
            for a in 0..order {
                for b in a..order {
                    assert_eq!(packed(order, a, b), next, "({a}, {b}) of {order}");
                    next += 1;
                }
            }
            assert_eq!(next, triangle(order));
        }
    }
}
