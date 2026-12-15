//! The block transform, the spectra of one block of a stream, as stages hand
//! them to each other.
//!
//! # The block transform
//!
//! For a block of `B` frames `x[0..B)` of one channel:
//!
//! ```text
//! X[k] = sum_{n=0}^{B-1} x[n] exp(-2 pi i k (n + B) / (2B)),   k = 0..=B
//! ```
//!
//! That is the `2B`-point discrete Fourier transform of `[B zeros ; x]`,
//! bins `0..=B`, unnormalised. What a reader relies on:
//!
//! - **Scale.** White noise of variance `s^2` gives `E|X[k]|^2 = B s^2` in
//!   every bin away from 0 and `B`.
//! - **Resolution.** No taper. Bins are `rate / 2B` apart (31.25 Hz at a
//!   nominal 16 kHz and `B = 256`), twice as dense as the block resolves:
//!   neighbouring bins are correlated, a steady tone fills a main lobe four
//!   bins wide between nulls, and its side lobes start 13 dB down.
//! - **Phase.** The same zero padding on every channel, so the phase between
//!   two channels of one block is the phase between the channels.
//! - **No overlap.** Each frame is in exactly one block.
//!
//! [`Spectra`] carries the transform of one block of every channel of a
//! stream, stamped with the stream and the block's span, under the rules of
//! `brenn_stage`'s convention 10. [`Complex`] is its number type.
//!
//! # The stage
//!
//! [`BlockTransform`] cuts a stream's frames into blocks and hands each
//! block's [`Spectra`], a stage on the stage protocol. It computes the
//! transform [`crate::kalman_echo::KalmanCanceller`] computes of the frames
//! it writes, so a reader of spectra reads the canceller's and this stage's
//! alike, to the bit where the frames are the same: [`crate::vad::Vad`] on a
//! stream the canceller did not transform reads this stage's.
//!
//! # Clocks
//!
//! A block is a span of frames of its stream's clock in one epoch; its
//! spectra describe those frames and no others. Nothing here reads a rate:
//! the block and the bins are counts, and a figure in hertz is at a stated
//! nominal rate.

use crate::buffer::filled;
use crate::fft::Fft;
use crate::stage_io::{all_finite, copy_from};
use brenn_stage::saved::{F32s, Put};
use brenn_stage::{Cursor, FrameSource, Span, SpanError, StreamKey, Timing, check_held};
use std::fmt;

/// The most channels [`BlockTransformConfig::channels`] accepts.
const MAX_CHANNELS: usize = 64;

/// The longest block [`BlockTransformConfig::block`] accepts, in frames.
pub(crate) const MAX_BLOCK: usize = 32768;

/// A complex number in rectangular form: a pair of `f32`, `re` then `im`
/// with no padding, the layout any transform works on. The layout is
/// guaranteed, so a slice of `Complex` and one of interleaved `f32` pairs
/// hold the same bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    /// The real part.
    pub re: f32,
    /// The imaginary part.
    pub im: f32,
}

impl Complex {
    pub(crate) const ZERO: Complex = Complex { re: 0.0, im: 0.0 };

    pub(crate) fn new(re: f32, im: f32) -> Complex {
        Complex { re, im }
    }

    pub(crate) fn conj(self) -> Complex {
        Complex::new(self.re, -self.im)
    }

    pub(crate) fn mul(self, other: Complex) -> Complex {
        Complex::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }

    pub(crate) fn add(self, other: Complex) -> Complex {
        Complex::new(self.re + other.re, self.im + other.im)
    }

    pub(crate) fn sub(self, other: Complex) -> Complex {
        Complex::new(self.re - other.re, self.im - other.im)
    }

    pub(crate) fn scale(self, factor: f32) -> Complex {
        Complex::new(self.re * factor, self.im * factor)
    }

    pub(crate) fn norm(self) -> f32 {
        self.re.hypot(self.im)
    }

    /// `re^2 + im^2`.
    pub(crate) fn norm_sqr(self) -> f32 {
        self.re * self.re + self.im * self.im
    }

    /// Whether both parts are finite.
    pub(crate) fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

/// Writes `values` into a saved form as their real and imaginary parts in
/// turn, no count before them.
pub(crate) fn put_complex(put: &mut Put<'_>, values: &[Complex]) {
    for value in values {
        put.f32(value.re);
        put.f32(value.im);
    }
}

/// Copies values [`put_complex`] wrote into `to`, as many as `to` holds.
///
/// # Panics
///
/// Where `from` holds fewer than two floats per value of `to`.
pub(crate) fn copy_complex(from: &F32s<'_>, to: &mut [Complex]) {
    let mut parts = from.iter();
    for value in to {
        let re = parts.next().expect("a real part for each value");
        let im = parts.next().expect("an imaginary part for each value");
        *value = Complex::new(re, im);
    }
}

/// The block transform of one block of a stream, every channel: what a stage
/// hands out or takes under `brenn_stage`'s convention 10.
///
/// The values are channel by channel, `bins()` each, bin `k` of channel `c`
/// at `c * bins() + k`, by the definition in the
/// [module documentation](self) with `B` the span's length.
///
/// **Clocks.** The span is frames of the stream's clock in one epoch; the
/// values describe those frames and no others. It names no epoch, as a
/// message names none. Lent for the length of one call: a taker keeps only
/// what it copies.
#[derive(Clone, Copy, Debug)]
pub struct Spectra<'a> {
    stream: StreamKey,
    span: Span,
    channels: usize,
    bins: usize,
    values: &'a [Complex],
}

/// Why [`Spectra::new`] refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpectraError {
    /// No channels.
    NoChannels,
    /// The span holds no frame.
    EmptySpan,
    /// The values are not `channels * (span.len() + 1)`; `expected`
    /// saturates where that product does not fit.
    Length { expected: usize, got: usize },
}

impl fmt::Display for SpectraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SpectraError::NoChannels => write!(f, "spectra of no channels"),
            SpectraError::EmptySpan => write!(f, "spectra of an empty span"),
            SpectraError::Length { expected, got } => {
                write!(f, "{got} spectral values where there are {expected}")
            }
        }
    }
}

impl std::error::Error for SpectraError {}

impl<'a> Spectra<'a> {
    /// The spectra of `span` of `stream`, `channels` channels of
    /// `span.len() + 1` bins each in `values`. Refuses no channels, an empty
    /// span and values of another length; checks no value.
    ///
    /// `span` is of the stream's clock in one epoch, and `values` are taken
    /// as the block transform of exactly those frames.
    pub fn new(
        stream: StreamKey,
        span: Span,
        channels: usize,
        values: &'a [Complex],
    ) -> Result<Spectra<'a>, SpectraError> {
        if channels == 0 {
            return Err(SpectraError::NoChannels);
        }
        if span.is_empty() {
            return Err(SpectraError::EmptySpan);
        }
        let bins = usize::try_from(span.len())
            .ok()
            .and_then(|len| len.checked_add(1));
        let expected = bins.and_then(|bins| bins.checked_mul(channels));
        match (bins, expected) {
            (Some(bins), Some(expected)) if expected == values.len() => Ok(Spectra {
                stream,
                span,
                channels,
                bins,
                values,
            }),
            _ => Err(SpectraError::Length {
                expected: expected.unwrap_or(usize::MAX),
                got: values.len(),
            }),
        }
    }

    /// The stream the block is of.
    pub fn stream(&self) -> StreamKey {
        self.stream
    }

    /// The block's frames: indices of the stream's clock in one epoch.
    pub fn span(&self) -> Span {
        self.span
    }

    /// Channels, at least 1.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Bins per channel: the span's length plus 1.
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Channel `c`'s bins, `0..=span.len()`. Panics on a `c` not below
    /// [`Spectra::channels`], as a slice index does.
    pub fn channel(&self, c: usize) -> &'a [Complex] {
        assert!(
            c < self.channels,
            "channel {c} of spectra of {} channels",
            self.channels
        );
        &self.values[c * self.bins..(c + 1) * self.bins]
    }
}

/// How [`BlockTransform`] cuts a stream into blocks. There is no default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockTransformConfig {
    /// Channels of the stream: `1..=64`.
    pub channels: usize,
    /// Frames per block, frames of the stream's clock: a power of two within
    /// `1..=32768`. The transform is radix 2 over `2 * block` points, so
    /// another length is refused, not rounded.
    pub block: usize,
}

/// Why [`BlockTransform`] refused its configuration or its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockTransformError {
    /// [`BlockTransformConfig::channels`] is not within `1..=64`,
    /// or the allocator refuses the frames and values held per channel.
    Channels,
    /// [`BlockTransformConfig::block`] is not a power of two within
    /// `1..=32768`, or the allocator refuses the transform's working
    /// space.
    Block,
    /// The source's channels are not [`BlockTransformConfig::channels`].
    ChannelCount { expected: usize, got: usize },
    /// A span does not continue, or the source does not hold it: indices of
    /// the source's stream's clock.
    Span(SpanError),
    /// A sample in the span is NaN or infinite.
    NonFinite,
}

impl fmt::Display for BlockTransformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BlockTransformError::Channels => {
                write!(f, "channels not within 1 to {MAX_CHANNELS}")
            }
            BlockTransformError::Block => write!(
                f,
                "a block that is not a power of two within 1 to {MAX_BLOCK} frames"
            ),
            BlockTransformError::ChannelCount { expected, got } => {
                write!(f, "a source of {got} channels where there are {expected}")
            }
            BlockTransformError::Span(error) => error.fmt(f),
            BlockTransformError::NonFinite => write!(f, "a sample is not finite"),
        }
    }
}

impl std::error::Error for BlockTransformError {}

impl From<SpanError> for BlockTransformError {
    fn from(error: SpanError) -> BlockTransformError {
        BlockTransformError::Span(error)
    }
}

/// The block transform as a stage: a stream's frames in, each block's
/// [`Spectra`] out, under `brenn_stage`'s convention 10.
///
/// Blocks sit on a grid anchored at the first span consumed after
/// construction or after [`BlockTransform::lost`]: the first block starts at
/// that span's start, and each next block where the last ended. Glue that
/// wants this stage's blocks on another producer's grid, the canceller's,
/// hands its first span at one of that producer's block starts. What it
/// hands depends on the frames consumed, in order, and not on how calls cut
/// them.
///
/// **Cost and memory.** Per block, `channels` transforms of `2 * block`
/// points. Allocated in [`BlockTransform::new`] and never after:
/// `channels * block` samples, `2 * block` complex values of working space,
/// `channels * (block + 1)` complex values lent out, and `block` twiddles.
///
/// The state is `Clone`, and a clone continues exactly as the original.
///
/// **Clocks.** One stream, so one clock: every span handed to
/// [`BlockTransform::process`] is indices of that stream's clock in one
/// epoch, and a block is a span of it whose spectra describe those frames
/// and no others. The stage reads no rate and compares no stream key;
/// `block` is a count of frames. The spectra are stamped with the source's
/// stream and keep its indices. A break, a loss or a new epoch is told
/// through [`BlockTransform::lost`].
#[derive(Clone, Debug)]
pub struct BlockTransform {
    config: BlockTransformConfig,
    cursor: Cursor,
    /// Frames of the block being filled that have been consumed.
    fill: usize,
    /// The block being filled, channel by channel, `block` frames each.
    lines: Vec<f32>,
    /// The transform's working space, `2 * block` values.
    scratch: Vec<Complex>,
    /// The spectra lent out, channel by channel, `block + 1` bins each.
    values: Vec<Complex>,
    fft: Fft,
}

impl BlockTransform {
    /// A stage cutting blocks as `config` says, nothing consumed. Refuses
    /// channels out of range, then a block out of range or not a power of
    /// two, then a buffer the allocator refuses, as the field that sizes it.
    pub fn new(config: BlockTransformConfig) -> Result<BlockTransform, BlockTransformError> {
        let BlockTransformConfig { channels, block } = config;
        if !(1..=MAX_CHANNELS).contains(&channels) {
            return Err(BlockTransformError::Channels);
        }
        if !(block.is_power_of_two() && block <= MAX_BLOCK) {
            return Err(BlockTransformError::Block);
        }
        let fft = Fft::try_new(2 * block).ok_or(BlockTransformError::Block)?;
        let scratch = filled(2 * block, Complex::ZERO).ok_or(BlockTransformError::Block)?;
        let lines = filled(channels * block, 0.0).ok_or(BlockTransformError::Channels)?;
        let values =
            filled(channels * (block + 1), Complex::ZERO).ok_or(BlockTransformError::Channels)?;
        Ok(BlockTransform {
            config,
            cursor: Cursor::new(),
            fill: 0,
            lines,
            scratch,
            values,
            fft,
        })
    }

    /// The stage's lag, `block - 1` frames, and its context, 0, both in
    /// frames of the source's stream's clock: a block's spectra are handed
    /// once its last frame is consumed, and are a function of its frames
    /// alone.
    pub fn timing(&self) -> Timing {
        Timing {
            lag: self.config.block as u64 - 1,
            context: 0,
        }
    }

    /// Consumes `span` of every channel of `frames`, continuing from the
    /// last span consumed, and for each block the span completes calls
    /// `blocks` once with the block's [`Spectra`], stamped with
    /// `frames.stream()` and the block's span, lent for that call. A call
    /// over `n` frames hands at most `n / block + 1`. It writes no frames and
    /// emits no message: a block is handed during the call that consumes its
    /// last frame, with nothing before or after it. A span of no frames
    /// returns at once, having checked and changed nothing.
    ///
    /// Refuses, in this order and before anything changes or is handed: a
    /// source of other than `channels` channels, a span that does not start
    /// where the last ended (unless it is the first since construction or
    /// [`BlockTransform::lost`]), a source that does not hold the span, and
    /// a sample in the span that is not finite.
    ///
    /// `span` is indices of `frames`' stream's clock in one epoch, holding no
    /// break and no lost frame (convention 6 of `brenn_stage`).
    pub fn process(
        &mut self,
        frames: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        blocks: &mut impl FnMut(Spectra<'_>),
    ) -> Result<(), BlockTransformError> {
        if span.is_empty() {
            return Ok(());
        }
        let BlockTransformConfig { channels, block } = self.config;
        if frames.channels() != channels {
            return Err(BlockTransformError::ChannelCount {
                expected: channels,
                got: frames.channels(),
            });
        }
        self.cursor.check(span)?;
        check_held(frames, span)?;
        if !all_finite(frames, channels, span) {
            return Err(BlockTransformError::NonFinite);
        }

        // Unanchored, `fill` is zero and the grid starts at the span.
        let stream = frames.stream();
        let bins = block + 1;
        let mut at = span.start();
        while at < span.end() {
            let fill = self.fill;
            let take = ((block - fill) as u64).min(span.end() - at);
            let piece = Span::from_len(at, take).expect("a piece within the span");
            for c in 0..channels {
                let line = &mut self.lines[c * block..(c + 1) * block];
                copy_from(frames, c, piece, &mut line[fill..fill + take as usize]);
            }
            self.fill += take as usize;
            at += take;
            if self.fill == block {
                self.fill = 0;
                for c in 0..channels {
                    block_transform(
                        &self.fft,
                        &mut self.scratch,
                        &self.lines[c * block..(c + 1) * block],
                        &mut self.values[c * bins..(c + 1) * bins],
                    );
                }
                let done =
                    Span::new(at - block as u64, at).expect("a block ends where it completes");
                blocks(
                    Spectra::new(stream, done, channels, &self.values)
                        .expect("a block's spectra are of its channels and bins"),
                );
            }
        }
        self.cursor.advance(span);
        Ok(())
    }

    /// States a discontinuity: frames after the last frame consumed that the
    /// stage will not be given, a loss of known length, a break or a new
    /// epoch alike. It takes no index. The frames waiting in a partial block
    /// are dropped and no spectra are handed for them: a block transform is
    /// of `block` frames and of no fewer. The next span consumed anchors a
    /// new grid at whatever index it starts. A taker of the spectra is told
    /// by its own discontinuity operation, which its caller calls with this
    /// one.
    pub fn lost(&mut self) {
        self.fill = 0;
        self.cursor.lost();
    }
}

/// The block transform of `line`, `B` frames, into `bins`, `B + 1` values,
/// with `fft` of `2B` points and `scratch` of `2B` values as working space.
/// Panics on any other lengths.
pub(crate) fn block_transform(
    fft: &Fft,
    scratch: &mut [Complex],
    line: &[f32],
    bins: &mut [Complex],
) {
    let block = line.len();
    assert_eq!(
        scratch.len(),
        2 * block,
        "scratch of the transform's length"
    );
    assert_eq!(bins.len(), block + 1, "bins of the block's length plus 1");
    scratch[..block].fill(Complex::ZERO);
    for (value, x) in scratch[block..].iter_mut().zip(line) {
        *value = Complex::new(*x, 0.0);
    }
    fft.forward(scratch);
    bins.copy_from_slice(&scratch[..=block]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kalman_echo::{self, KalmanCanceller, KalmanConfig};
    use crate::test_signals::{
        convolve, dft, noises, sum, test_path, tested_vad_config, views, white,
    };
    use crate::vad::{Reading, Vad};
    use brenn_stage::{Message, Pieces, Planar, PlanarMut};
    use std::f64::consts::PI;

    /// The stream the stage's tests hand frames on.
    const STREAM: StreamKey = StreamKey(9);

    /// One block a stage handed: its stream, its span and its values' bits.
    #[derive(Debug, PartialEq)]
    struct Handed {
        stream: StreamKey,
        span: Span,
        bits: Vec<(u32, u32)>,
    }

    fn bits(values: &[Complex]) -> Vec<(u32, u32)> {
        values
            .iter()
            .map(|v| (v.re.to_bits(), v.im.to_bits()))
            .collect()
    }

    fn handed(spectra: Spectra<'_>) -> Handed {
        let values: Vec<Complex> = (0..spectra.channels())
            .flat_map(|c| spectra.channel(c).iter().copied())
            .collect();
        Handed {
            stream: spectra.stream(),
            span: spectra.span(),
            bits: bits(&values),
        }
    }

    fn stage(channels: usize, block: usize) -> BlockTransform {
        BlockTransform::new(BlockTransformConfig { channels, block }).unwrap()
    }

    /// Runs `stage` over `source` in calls of the given lengths from `first`,
    /// asserting each call's bound on blocks handed, and returns what it
    /// handed.
    fn run(
        stage: &mut BlockTransform,
        source: &impl FrameSource<f32>,
        first: u64,
        cuts: &[u64],
    ) -> Vec<Handed> {
        let mut said = Vec::new();
        let mut at = first;
        for &len in cuts {
            let before = said.len();
            stage
                .process(source, Span::new(at, at + len).unwrap(), &mut |s| {
                    said.push(handed(s))
                })
                .unwrap();
            assert!(said.len() - before <= len as usize / stage.config.block + 1);
            at += len;
        }
        said
    }

    /// The blocks of `mics`, from frame `first` of the stream, that start at
    /// `from` on a grid anchored there, as `block_transform` makes them.
    fn expected(mics: &[Vec<f32>], first: u64, from: u64, block: usize) -> Vec<Handed> {
        let offset = (from - first) as usize;
        let count = (mics[0].len() - offset) / block;
        (0..count)
            .map(|i| {
                let at = offset + i * block;
                let values: Vec<Complex> = mics
                    .iter()
                    .flat_map(|m| transform(&m[at..at + block]))
                    .collect();
                Handed {
                    stream: STREAM,
                    span: Span::from_len(first + at as u64, block as u64).unwrap(),
                    bits: bits(&values),
                }
            })
            .collect()
    }

    #[test]
    fn every_block_is_the_transform_of_its_frames() {
        for block in [1, 2, 64, 256] {
            for channels in [1, 2, 4] {
                let mics = noises(channels, 5 * block + block / 2, 0.1, block as u64);
                let views = views(&mics);
                let source = Planar::new(STREAM, 1000, &views).unwrap();
                let mut stage = stage(channels, block);
                let said = run(&mut stage, &source, 1000, &[mics[0].len() as u64]);
                assert_eq!(said.len(), 5, "block {block}, {channels} channels");
                assert_eq!(said, expected(&mics, 1000, 1000, block));
            }
        }
    }

    #[test]
    fn behind_the_canceller_the_spectra_are_the_cancellers() {
        const BLOCK: usize = kalman_echo::BLOCK;
        let first = 3 * BLOCK as u64;
        let len = 24 * BLOCK;
        let reference = white(len, 0.01, 31);
        let mics: Vec<Vec<f32>> = (0..2)
            .map(|m| {
                sum(
                    &convolve(&reference, &test_path(300.0, 5 + m)),
                    &white(len, 1e-4, 41 + m),
                )
            })
            .collect();
        let reference = [reference.as_slice()];
        let mic_views = views(&mics);
        let mut out = vec![vec![0.0f32; len]; 2];
        let mut cancelled = Vec::new();
        {
            let mut out_views: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            let mut canceller = KalmanCanceller::new(KalmanConfig {
                mics: 2,
                partitions: 16,
                drift: 0.99999,
            })
            .unwrap();
            let zeros = vec![0.0; 16 * BLOCK];
            canceller.set_filter(&[&zeros, &zeros], 1e-2).unwrap();
            canceller
                .process(
                    &Planar::new(StreamKey(1), first, &reference).unwrap(),
                    &Planar::new(STREAM, first, &mic_views).unwrap(),
                    Span::from_len(first, len as u64).unwrap(),
                    &mut PlanarMut::new(first, &mut out_views).unwrap(),
                    &mut |_| {},
                    &mut |b| cancelled.push(handed(b.residual())),
                )
                .unwrap();
        }
        assert_eq!(cancelled.len(), 24);
        let out_views = views(&out);
        let source = Planar::new(STREAM, first, &out_views).unwrap();
        let said = run(&mut stage(2, BLOCK), &source, first, &[len as u64]);
        assert_eq!(said, cancelled);
    }

    #[test]
    fn how_calls_cut_the_frames_changes_nothing() {
        let mics = noises(4, 1000, 0.1, 7);
        let views = views(&mics);
        let whole = Planar::new(STREAM, 300, &views).unwrap();
        let want = run(&mut stage(4, 64), &whole, 300, &[1000]);
        assert_eq!(want, expected(&mics, 300, 300, 64));
        let uneven = [1, 63, 64, 100, 7, 500, 265];
        assert_eq!(run(&mut stage(4, 64), &whole, 300, &uneven), want);
        let pieces = Pieces::new(whole, 13);
        assert_eq!(run(&mut stage(4, 64), &pieces, 300, &[1000]), want);
        assert_eq!(run(&mut stage(4, 64), &pieces, 300, &uneven), want);
    }

    #[test]
    fn refusals_change_nothing_and_hand_nothing() {
        let mics = noises(4, 1000, 0.1, 11);
        let views_ok = views(&mics);
        let source = Planar::new(STREAM, 300, &views_ok).unwrap();
        let want = run(&mut stage(4, 64), &source, 300, &[1000]);

        let mut tried = stage(4, 64);
        let mut said = run(&mut tried, &source, 300, &[100]);
        let mut count = 0;
        let mut refuse = |stage: &mut BlockTransform, source: &Planar<'_, f32>, span: Span| {
            stage
                .process(source, span, &mut |_| count += 1)
                .unwrap_err()
        };
        let three = Planar::new(STREAM, 300, &views_ok[..3]).unwrap();
        assert_eq!(
            refuse(&mut tried, &three, Span::new(400, 500).unwrap()),
            BlockTransformError::ChannelCount {
                expected: 4,
                got: 3
            }
        );
        assert!(matches!(
            refuse(&mut tried, &source, Span::new(401, 500).unwrap()),
            BlockTransformError::Span(_)
        ));
        assert!(matches!(
            refuse(&mut tried, &source, Span::new(400, 1301).unwrap()),
            BlockTransformError::Span(_)
        ));
        let mut bad = mics.clone();
        bad[2][150] = f32::NAN;
        let views_nan = views(&bad);
        let nan = Planar::new(STREAM, 300, &views_nan).unwrap();
        assert_eq!(
            refuse(&mut tried, &nan, Span::new(400, 500).unwrap()),
            BlockTransformError::NonFinite
        );
        assert_eq!(count, 0);

        let mut clone = tried.clone();
        said.extend(run(&mut tried, &source, 400, &[900]));
        assert_eq!(said, want);
        assert_eq!(run(&mut clone, &source, 400, &[900]), want[1..]);
    }

    #[test]
    fn an_empty_span_checks_nothing() {
        let mics = noises(2, 100, 0.1, 3);
        let views = views(&mics);
        let one = Planar::new(STREAM, 0, &views[..1]).unwrap();
        let mut stage = stage(2, 16);
        stage
            .process(&one, Span::new(50, 50).unwrap(), &mut |_| {
                panic!("nothing is handed")
            })
            .unwrap();
    }

    #[test]
    fn lost_drops_the_partial_block_and_the_next_span_anchors_anywhere() {
        let mics = noises(2, 6000, 0.1, 17);
        let views = views(&mics);
        let source = Planar::new(STREAM, 0, &views).unwrap();
        let mut stage = stage(2, 64);
        stage.lost();
        let said = run(&mut stage, &source, 0, &[100]);
        assert_eq!(said, expected(&mics, 0, 0, 64)[..1]);
        stage.lost();
        let said = run(&mut stage, &source, 5003, &[128]);
        let mut want = expected(&mics, 0, 5003, 64);
        want.truncate(2);
        assert_eq!(said, want);
        // Once the new grid is anchored, a span that does not start at 5131,
        // where the last ended, is refused.
        assert!(matches!(
            stage.process(&source, Span::new(100, 164).unwrap(), &mut |_| {}),
            Err(BlockTransformError::Span(_))
        ));
    }

    #[test]
    fn timing_is_a_block_less_one_and_no_context() {
        assert_eq!(
            stage(3, 256).timing(),
            Timing {
                lag: 255,
                context: 0
            }
        );
        assert_eq!(stage(1, 1).timing(), Timing { lag: 0, context: 0 });
    }

    #[test]
    fn new_refuses_each_field_out_of_range() {
        let new = |channels, block| BlockTransform::new(BlockTransformConfig { channels, block });
        for channels in [0, 65] {
            assert_eq!(new(channels, 64).err(), Some(BlockTransformError::Channels));
        }
        for block in [0, 3, 48, 65536] {
            assert_eq!(new(2, block).err(), Some(BlockTransformError::Block));
        }
        assert_eq!(new(0, 3).err(), Some(BlockTransformError::Channels));
        assert!(new(64, 1).is_ok());
        assert!(new(1, 32768).is_ok());
    }

    #[test]
    fn a_vad_takes_the_stages_blocks() {
        let mics = noises(4, 40 * 256, 0.1, 23);
        let views = views(&mics);
        let source = Pieces::new(Planar::new(STREAM, 0, &views).unwrap(), 100);
        let mut transform = stage(4, 256);
        let mut vad = Vad::new(tested_vad_config()).unwrap();
        let mut readings = Vec::new();
        let mut at = 0;
        for len in [300u64, 1000, 7, 4000, 4933] {
            transform
                .process(&source, Span::from_len(at, len).unwrap(), &mut |spectra| {
                    vad.process(spectra, None, &mut |m: Message<Reading>| readings.push(m))
                        .unwrap()
                })
                .unwrap();
            at += len;
        }
        assert_eq!(readings.len(), 40);
        for (i, m) in readings.iter().enumerate() {
            assert_eq!(m.stream, STREAM);
            assert_eq!(m.span, Span::from_len(i as u64 * 256, 256).unwrap());
        }
    }

    /// The block transform by its definition, in `f64`: bins `0..=B` of the
    /// `2B`-point transform of `B` zeros followed by the line.
    fn by_definition(line: &[f32]) -> Vec<(f64, f64)> {
        let b = line.len();
        let padded: Vec<Complex> = std::iter::repeat_n(0.0, b)
            .chain(line.iter().copied())
            .map(|x| Complex::new(x, 0.0))
            .collect();
        let mut bins = dft(&padded, -1.0);
        bins.truncate(b + 1);
        bins
    }

    fn transform(line: &[f32]) -> Vec<Complex> {
        let block = line.len();
        let mut scratch = vec![Complex::ZERO; 2 * block];
        let mut bins = vec![Complex::ZERO; block + 1];
        block_transform(&Fft::new(2 * block), &mut scratch, line, &mut bins);
        bins
    }

    #[test]
    fn the_transform_matches_its_definition() {
        for block in [1, 2, 8, 64, 256] {
            let line = white(block, 0.1, block as u64);
            let got = transform(&line);
            let want = by_definition(&line);
            let tolerance = 1e-5 * block as f64;
            for (k, (got, want)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (f64::from(got.re) - want.0).abs() < tolerance
                        && (f64::from(got.im) - want.1).abs() < tolerance,
                    "block {block}, bin {k}: got {got:?}, want {want:?}"
                );
            }
        }
    }

    #[test]
    fn an_impulse_has_the_phase_the_definition_states() {
        let block = 16;
        for at in [0, 3, 15] {
            let mut line = vec![0.0f32; block];
            line[at] = 1.0;
            for (k, got) in transform(&line).iter().enumerate() {
                let angle = -PI * (k * (at + block)) as f64 / block as f64;
                let (s, c) = angle.sin_cos();
                assert!(
                    (f64::from(got.re) - c).abs() < 1e-5 && (f64::from(got.im) - s).abs() < 1e-5,
                    "impulse at {at}, bin {k}: got {got:?}"
                );
            }
        }
    }

    #[test]
    fn spectra_refuse_and_hand_out_channels() {
        let stream = StreamKey(3);
        let span = Span::new(100, 104).unwrap();
        let values: Vec<Complex> = (0..10).map(|v| Complex::new(v as f32, 0.0)).collect();
        assert_eq!(
            Spectra::new(stream, span, 0, &values).err(),
            Some(SpectraError::NoChannels)
        );
        assert_eq!(
            Spectra::new(stream, Span::new(5, 5).unwrap(), 2, &values).err(),
            Some(SpectraError::EmptySpan)
        );
        assert_eq!(
            Spectra::new(stream, span, 3, &values).err(),
            Some(SpectraError::Length {
                expected: 15,
                got: 10
            })
        );
        assert_eq!(
            Spectra::new(stream, Span::new(0, u64::MAX).unwrap(), 2, &values).err(),
            Some(SpectraError::Length {
                expected: usize::MAX,
                got: 10
            })
        );
        let spectra = Spectra::new(stream, span, 2, &values).unwrap();
        assert_eq!(spectra.stream(), stream);
        assert_eq!(spectra.span(), span);
        assert_eq!((spectra.channels(), spectra.bins()), (2, 5));
        assert_eq!(spectra.channel(0), &values[..5]);
        assert_eq!(spectra.channel(1), &values[5..]);
    }

    #[test]
    #[should_panic(expected = "channel 2 of spectra of 2 channels")]
    fn a_channel_past_the_last_panics() {
        let values = [Complex::ZERO; 4];
        let spectra = Spectra::new(StreamKey(0), Span::new(0, 1).unwrap(), 2, &values).unwrap();
        spectra.channel(2);
    }
}
