//! A channel's level over a span: [`mean_square`].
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
//! the caller's, as the source does not mark one.

use brenn_stage::{FrameSource, Span, SpanError, check_held, chunks};
use std::fmt;

/// Why [`mean_square`] refused its arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelError {
    /// The channel is not below the source's `channels`.
    Channel { channel: usize, channels: usize },
    /// The span holds no frame: there is no mean of nothing.
    NoFrames,
    /// The source does not hold the span: indices of the source's stream's
    /// clock.
    Span(SpanError),
    /// A sample in the span is NaN or infinite.
    NonFinite,
}

impl fmt::Display for LevelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LevelError::Channel { channel, channels } => {
                write!(f, "channel {channel} of a source of {channels} channels")
            }
            LevelError::NoFrames => write!(f, "a span of no frames has no mean square"),
            LevelError::Span(error) => error.fmt(f),
            LevelError::NonFinite => write!(f, "a sample is not finite"),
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

#[cfg(test)]
mod tests {
    use super::*;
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
}
