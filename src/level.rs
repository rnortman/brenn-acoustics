//! A channel's level over a span, [`mean_square`], and in a band of bins of
//! one block's spectra, [`band_level`].
//!
//! **A stage without state.** [`mean_square`] has no cursor, no anchor, no
//! discontinuity operation and no order of calls: it reads any span its
//! source holds, in any order, which is what measuring past audio needs. Its
//! timing would be lag 0 and context 0.
//!
//! **No message.** It returns its value to its caller, who named the stream
//! and the span in the call; it has no state from which a message could come
//! later.
//!
//! **Clocks.** One stream, so one clock and one epoch: `span` is indices of
//! frames of that stream's clock in one epoch, and the value is a function of
//! those frames alone. It reads no rate. The span holds no loss of known
//! length, since a source's `held` covers none; that it crosses no break is
//! the caller's, as the source does not mark one. [`band_level`] reads the
//! spectra of one block, a span of their stream's clock in one epoch, and its
//! value is a function of that block's frames alone; it reads no rate and has
//! no state either.

use crate::spectrum::Spectra;
use brenn_stage::{FrameSource, Span, SpanError, check_held, chunks};
use std::fmt;

/// Why [`mean_square`] or [`band_level`] refused its arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelError {
    /// The channel is not below the source's, or the spectra's, `channels`.
    Channel { channel: usize, channels: usize },
    /// The band's first bin is above its last.
    BandOrder { first_bin: usize, last_bin: usize },
    /// The band's last bin is above the spectra's last, `B`.
    BandBeyond { last_bin: usize, block: usize },
    /// The span holds no frame: there is no mean of nothing.
    NoFrames,
    /// The source does not hold the span: indices of the source's stream's
    /// clock.
    Span(SpanError),
    /// A sample in the span, or a spectral value in the band, is NaN or
    /// infinite.
    NonFinite,
}

impl fmt::Display for LevelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LevelError::Channel { channel, channels } => {
                write!(f, "channel {channel} of a source of {channels} channels")
            }
            LevelError::BandOrder {
                first_bin,
                last_bin,
            } => write!(f, "a band from bin {first_bin} to bin {last_bin}"),
            LevelError::BandBeyond { last_bin, block } => {
                write!(f, "bin {last_bin} of spectra of bins 0 to {block}")
            }
            LevelError::NoFrames => write!(f, "a span of no frames has no mean square"),
            LevelError::Span(error) => error.fmt(f),
            LevelError::NonFinite => write!(f, "a sample or a spectral value is not finite"),
        }
    }
}

impl std::error::Error for LevelError {}

impl From<SpanError> for LevelError {
    fn from(error: SpanError) -> LevelError {
        LevelError::Span(error)
    }
}

/// The mean square of `channel` of `source` over `span`: the sum of the
/// squares of its samples, accumulated in `f64`, divided by the span's
/// length, as `f32`. The scale is the source's own; no reference level is
/// applied and nothing is in decibels.
///
/// Refuses, in this order and before reading a sample, a channel not below
/// `source.channels()`, a span of no frames and a span the source does not
/// hold; then refuses a sample that is not finite. One pass, in the source's
/// pieces, allocating nothing.
///
/// `span` is indices of `source`'s stream's clock in one epoch; the caller
/// hands no span that crosses a break.
pub fn mean_square(
    source: &(impl FrameSource<f32> + ?Sized),
    channel: usize,
    span: Span,
) -> Result<f32, LevelError> {
    let channels = source.channels();
    if channel >= channels {
        return Err(LevelError::Channel { channel, channels });
    }
    if span.is_empty() {
        return Err(LevelError::NoFrames);
    }
    check_held(source, span)?;
    let mut sum = 0.0f64;
    for piece in chunks(source, channel, span) {
        for &x in piece {
            if !x.is_finite() {
                return Err(LevelError::NonFinite);
            }
            let x = f64::from(x);
            sum += x * x;
        }
    }
    Ok((sum / span.len() as f64) as f32)
}

/// The level of one channel of one block in a band of bins: the mean, over
/// bins `first_bin..=last_bin`, of `|X[k]|^2 / B`, with `X` the block
/// transform of [`crate::spectrum`] and `B` the block's length. Accumulated in
/// `f64`, returned as `f32`; nothing is in decibels.
///
/// **What it reads.** By the transform's scale, white noise of variance `s^2`
/// gives `E|X[k]|^2 = B s^2`, so the level is `s^2`: the mean square the block
/// would have were every bin at the band's level. It is not the mean square of
/// a tone: a sine of amplitude `a` whose main lobe lies inside a band of `N`
/// bins reads about `a^2 B / (2N)`, since half of the transform's
/// `2B * B a^2 / 2` lies in bins `0..=B` and all of that half in the band. The
/// transform has no taper, so a tone outside the band leaks into it through
/// side lobes from 13 dB down.
///
/// Refuses, in this order and before reading a value, a channel not below
/// `spectra.channels()`, `first_bin > last_bin` and `last_bin > B`; then a
/// value in the band that is not finite. No state, allocating nothing.
///
/// **Clocks.** The block is the span the spectra are stamped with, of their
/// stream's clock in one epoch; the level is a function of those frames
/// alone. It reads no rate: bins are counts.
pub fn band_level(
    spectra: &Spectra<'_>,
    channel: usize,
    first_bin: usize,
    last_bin: usize,
) -> Result<f32, LevelError> {
    let channels = spectra.channels();
    if channel >= channels {
        return Err(LevelError::Channel { channel, channels });
    }
    if first_bin > last_bin {
        return Err(LevelError::BandOrder {
            first_bin,
            last_bin,
        });
    }
    let block = spectra.bins() - 1;
    if last_bin > block {
        return Err(LevelError::BandBeyond { last_bin, block });
    }
    let mut sum = 0.0f64;
    for x in &spectra.channel(channel)[first_bin..=last_bin] {
        if !x.is_finite() {
            return Err(LevelError::NonFinite);
        }
        sum += f64::from(x.re) * f64::from(x.re) + f64::from(x.im) * f64::from(x.im);
    }
    let bins = (last_bin - first_bin + 1) as f64;
    Ok((sum / bins / block as f64) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectrum::{BlockTransform, BlockTransformConfig, Complex};
    use crate::test_signals::noise;
    use brenn_stage::{Pieces, Planar, StreamKey};
    use std::cell::Cell;
    use std::f64::consts::PI;

    fn span(start: u64, end: u64) -> Span {
        Span::new(start, end).unwrap()
    }

    /// A source that counts the pieces read from it.
    struct Counted<'a> {
        inner: Planar<'a, f32>,
        reads: Cell<usize>,
    }

    impl FrameSource<f32> for Counted<'_> {
        fn stream(&self) -> StreamKey {
            self.inner.stream()
        }
        fn channels(&self) -> usize {
            self.inner.channels()
        }
        fn held(&self) -> Span {
            self.inner.held()
        }
        fn chunk(&self, channel: usize, span: Span) -> &[f32] {
            self.reads.set(self.reads.get() + 1);
            self.inner.chunk(channel, span)
        }
    }

    #[test]
    fn a_constant_is_its_square() {
        let ones = vec![0.5f32; 100];
        let zeros = vec![0.0f32; 100];
        let channels: [&[f32]; 2] = [&zeros, &ones];
        let source = Planar::new(StreamKey(3), 1000, &channels).unwrap();
        assert_eq!(mean_square(&source, 1, span(1000, 1100)), Ok(0.25));
        assert_eq!(mean_square(&source, 1, span(1040, 1041)), Ok(0.25));
        assert_eq!(mean_square(&source, 0, span(1000, 1100)), Ok(0.0));
    }

    #[test]
    fn a_sinusoid_is_half_its_amplitude_squared() {
        // Whole periods of 16 frames.
        let amplitude = 0.3f64;
        let x: Vec<f32> = (0..1600)
            .map(|n| (amplitude * (2.0 * PI * n as f64 / 16.0).sin()) as f32)
            .collect();
        let channels: [&[f32]; 1] = [&x];
        let source = Planar::new(StreamKey(1), 0, &channels).unwrap();
        let got = mean_square(&source, 0, span(160, 1440)).unwrap();
        let want = (amplitude * amplitude / 2.0) as f32;
        assert!((got - want).abs() < 1e-6, "{got} against {want}");
    }

    #[test]
    fn pieces_give_the_value_of_one_read() {
        let x: Vec<f32> = (0..997)
            .map(|n| ((n * 7919) % 211) as f32 / 300.0 - 0.3)
            .collect();
        let channels: [&[f32]; 1] = [&x];
        let whole = Planar::new(StreamKey(1), 50, &channels).unwrap();
        let pieces = Pieces::new(whole, 13);
        let asked = span(61, 1040);
        let one = mean_square(&whole, 0, asked).unwrap();
        assert_eq!(mean_square(&pieces, 0, asked), Ok(one));
        let direct: f64 = x[11..990]
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum();
        assert_eq!(one, (direct / 979.0) as f32);
    }

    #[test]
    fn each_refusal_reads_nothing() {
        let x = vec![0.1f32; 64];
        let channels: [&[f32]; 1] = [&x];
        let source = Counted {
            inner: Planar::new(StreamKey(1), 100, &channels).unwrap(),
            reads: Cell::new(0),
        };
        assert_eq!(
            mean_square(&source, 1, span(100, 110)),
            Err(LevelError::Channel {
                channel: 1,
                channels: 1
            })
        );
        assert_eq!(
            mean_square(&source, 0, span(120, 120)),
            Err(LevelError::NoFrames)
        );
        assert_eq!(
            mean_square(&source, 0, span(150, 170)),
            Err(LevelError::Span(SpanError::NotHeld {
                asked: span(150, 170),
                held: span(100, 164),
            }))
        );
        assert_eq!(source.reads.get(), 0);
    }

    #[test]
    fn refusals_come_in_order() {
        let x = vec![0.1f32; 4];
        let channels: [&[f32]; 1] = [&x];
        let source = Planar::new(StreamKey(1), 0, &channels).unwrap();
        // A bad channel over an empty span not held is the channel's refusal.
        assert!(matches!(
            mean_square(&source, 2, span(9, 9)),
            Err(LevelError::Channel { .. })
        ));
        // An empty span not held is no frames.
        assert_eq!(
            mean_square(&source, 0, span(9, 9)),
            Err(LevelError::NoFrames)
        );
    }

    #[test]
    fn a_sample_not_finite_is_refused() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut x = vec![0.1f32; 32];
            x[20] = bad;
            let channels: [&[f32]; 1] = [&x];
            let source = Planar::new(StreamKey(1), 0, &channels).unwrap();
            assert_eq!(
                mean_square(&source, 0, span(0, 32)),
                Err(LevelError::NonFinite)
            );
            // Outside the span it is not read.
            assert!(mean_square(&source, 0, span(0, 20)).is_ok());
        }
    }

    #[test]
    fn refusals_say_what_was_refused() {
        assert_eq!(
            LevelError::Channel {
                channel: 4,
                channels: 2
            }
            .to_string(),
            "channel 4 of a source of 2 channels"
        );
        assert_eq!(
            LevelError::Span(SpanError::NotHeld {
                asked: span(5, 9),
                held: span(0, 4),
            })
            .to_string(),
            SpanError::NotHeld {
                asked: span(5, 9),
                held: span(0, 4),
            }
            .to_string()
        );
    }

    /// The band level of every block of `x`, one channel, through the block
    /// transform at block `B`, over bins `first..=last`.
    fn band_levels(x: &[f32], block: usize, first: usize, last: usize) -> Vec<f32> {
        let channels: [&[f32]; 1] = [x];
        let source = Planar::new(StreamKey(2), 0, &channels).unwrap();
        let mut transform =
            BlockTransform::new(BlockTransformConfig { channels: 1, block }).unwrap();
        let mut levels = Vec::new();
        transform
            .process(&source, span(0, x.len() as u64), &mut |spectra| {
                levels.push(band_level(&spectra, 0, first, last).unwrap());
            })
            .unwrap();
        levels
    }

    fn db(x: f64) -> f64 {
        10.0 * x.log10()
    }

    const B: usize = 256;

    #[test]
    fn white_noise_reads_its_variance_in_a_band() {
        let amplitude = 0.4f32;
        // Uniform on [-a, a): variance a^2 / 3.
        let variance = f64::from(amplitude) * f64::from(amplitude) / 3.0;
        let x = noise(B * 400, amplitude, 17);
        let levels = band_levels(&x, B, 10, 128);
        assert_eq!(levels.len(), 400);
        let mean = levels.iter().map(|&l| f64::from(l)).sum::<f64>() / levels.len() as f64;
        let off = db(mean / variance).abs();
        assert!(off < 0.5, "{mean} against {variance}: {off} dB");
    }

    #[test]
    fn a_tone_in_the_band_reads_b_over_twice_its_bins() {
        // 35 cycles a block is bin 70 of the 2B-point transform.
        let x = sine(B * 8, 35.0 / B as f64);
        let want = B as f64 / (2.0 * 119.0);
        for level in band_levels(&x, B, 10, 128) {
            let off = db(f64::from(level) / want).abs();
            assert!(off < 0.2, "{level} against {want}: {off} dB");
        }
    }

    #[test]
    fn a_tone_below_the_band_reads_far_under_one_inside() {
        // 2 cycles a block is bin 4.
        let x = sine(B * 8, 2.0 / B as f64);
        let inside = B as f64 / (2.0 * 119.0);
        for level in band_levels(&x, B, 10, 128) {
            let under = db(inside / f64::from(level));
            assert!(under >= 10.0, "{level}: {under} dB under");
        }
    }

    #[test]
    fn silence_reads_zero() {
        let x = vec![0.0f32; B * 3];
        assert_eq!(band_levels(&x, B, 10, 128), vec![0.0; 3]);
    }

    #[test]
    fn a_band_of_every_bin_is_the_transform_s_whole_half() {
        // Bins 0..=B of one channel, read twice: as one band and bin by bin.
        let x = noise(B, 0.3, 5);
        let whole = band_levels(&x, B, 0, B)[0];
        let mut sum = 0.0f64;
        for k in 0..=B {
            sum += f64::from(band_levels(&x, B, k, k)[0]);
        }
        let by_bin = sum / (B + 1) as f64;
        assert!((f64::from(whole) - by_bin).abs() < 1e-6 * by_bin);
    }

    #[test]
    fn each_band_refusal_is_its_own() {
        let values = vec![Complex::default(); 2 * 5];
        let spectra = Spectra::new(StreamKey(1), span(0, 4), 2, &values).unwrap();
        assert_eq!(
            band_level(&spectra, 2, 0, 4),
            Err(LevelError::Channel {
                channel: 2,
                channels: 2
            })
        );
        // A bad channel with a bad band is the channel's refusal.
        assert!(matches!(
            band_level(&spectra, 2, 3, 1),
            Err(LevelError::Channel { .. })
        ));
        assert_eq!(
            band_level(&spectra, 1, 3, 1),
            Err(LevelError::BandOrder {
                first_bin: 3,
                last_bin: 1
            })
        );
        // A band out of order and beyond is out of order.
        assert!(matches!(
            band_level(&spectra, 1, 6, 5),
            Err(LevelError::BandOrder { .. })
        ));
        assert_eq!(
            band_level(&spectra, 1, 0, 5),
            Err(LevelError::BandBeyond {
                last_bin: 5,
                block: 4
            })
        );
        assert_eq!(band_level(&spectra, 1, 0, 4), Ok(0.0));
        assert_eq!(band_level(&spectra, 0, 2, 2), Ok(0.0));
    }

    #[test]
    fn a_value_not_finite_in_the_band_is_refused() {
        let mut values = vec![Complex::default(); 5];
        values[3].im = f32::NAN;
        let spectra = Spectra::new(StreamKey(1), span(0, 4), 1, &values).unwrap();
        assert_eq!(band_level(&spectra, 0, 2, 4), Err(LevelError::NonFinite));
        // Outside the band it is not read.
        assert_eq!(band_level(&spectra, 0, 0, 2), Ok(0.0));
    }

    #[test]
    fn band_refusals_say_what_was_refused() {
        assert_eq!(
            LevelError::BandOrder {
                first_bin: 9,
                last_bin: 3
            }
            .to_string(),
            "a band from bin 9 to bin 3"
        );
        assert_eq!(
            LevelError::BandBeyond {
                last_bin: 300,
                block: 256
            }
            .to_string(),
            "bin 300 of spectra of bins 0 to 256"
        );
    }

    /// A sine of amplitude 1 at `cycles` cycles a frame, from phase 0.
    fn sine(len: usize, cycles: f64) -> Vec<f32> {
        (0..len)
            .map(|n| (2.0 * PI * cycles * n as f64).sin() as f32)
            .collect()
    }
}
