//! Whether a stream holds sound standing above its stationary floor in a
//! band, block by block, from the block transform of its frames: [`Vad`].
//!
//! A stage on the stage protocol, the `brenn_stage` crate, that takes the
//! spectra of one block of a stream under convention 10 ([`Spectra`], by the
//! block transform of [`crate::spectrum`]) and emits one [`Reading`] per
//! block as a [`Message`] stamped with the spectra's stream and span. It
//! computes no transform: behind [`crate::kalman_echo::KalmanCanceller`] it
//! reads the canceller's [`crate::kalman_echo::CancelledBlock::residual`],
//! and elsewhere the spectra of [`crate::spectrum::BlockTransform`] or
//! whatever else produced them.
//!
//! # The recurrences
//!
//! Per block, from the spectra `X_c[k]` of the block's `C` channels, for the
//! bins `k` of the band `[first_bin, last_bin]`; `l` counts the blocks
//! consumed since construction, from 0:
//!
//! ```text
//! P_l[k] = (1/C) sum_c |X_c[k]|^2                       the block's power, mean over channels
//! S_l[k] = P_0[k]                                       l = 0
//!        = a S_{l-1}[k] + (1 - a) P_l[k]                l > 0
//! M_l[k] = min of S_j[k] over j = max(0, l-D+1) ..= l    the last D blocks, this one included
//! F_l[k] = max(b M_l[k], F_min)                         the floor
//! K_l[k] = (1/C) sum_c known_c[k]                       known power, mean over channels; 0 where none is given
//! mark_l[k] = P_l[k] > t (F_l[k] + g K_l[k])
//! marked_l  = count of k in the band with mark_l[k]
//! speech_l  = marked_l >= m
//! ```
//!
//! `a` is [`VadConfig::smoothing`], `D` [`VadConfig::window`], `b`
//! [`VadConfig::bias`], `F_min` [`VadConfig::min_floor`], `t`
//! [`VadConfig::threshold`], `g` [`VadConfig::known_gain`] and `m`
//! [`VadConfig::min_marked`].
//!
//! **The minimum of the smoothed power.** A talker's power in a bin comes and
//! goes; a refrigerator's, a fan's or a room's does not. The minimum of `S`
//! over the window reads what is there when the talker is not, in every bin
//! the talker leaves for several of the smoothing's time constants within the
//! window. At the tested setting the time constant is about 12 blocks, about
//! 200 ms, so a bin has to be empty for about half a second in every 1.5 s
//! for the minimum to reach the noise. Speech passes because its pitch and
//! formants move, so that no bin is held, and because talkers pause between
//! phrases. A minimum is biased low, and `b` corrects it. This is the
//! minimum-statistics idea (R. Martin, "Noise power spectral density
//! estimation based on optimal smoothing and minimum statistics", IEEE Trans.
//! Speech and Audio Processing 9, 2001) in a plain form: one smoothing
//! constant, an exact sliding minimum, a fixed bias. A shorter smoothing puts
//! the minimum further below the noise, and noise alone is marked.
//!
//! **Known power.** A caller that knows how much of a bin's power is not a
//! talker hands it, per channel and bin, and a bin is marked only over the
//! floor plus `g` times it. Behind an echo canceller the spectra hold the
//! echo the canceller left, and a reading of them marks the device's own
//! playback where it stands above the room, unless the echo estimate's power
//! is handed: [`crate::kalman_echo::CancelledBlock::echo_power`] is that
//! power, and `g` stands for the part of the echo the canceller leaves.
//! Known power does not enter `S`: the floor stays a reading of the stream.
//!
//! **What it cannot do.** It says that a block holds sound standing above the
//! stream's stationary floor in the band, which tells a talker from a quiet
//! room, a refrigerator or a fan, and nothing more:
//!
//! - A sound that holds its bins with gaps shorter than about half a second
//!   raises the floor under itself and stops being marked after about a
//!   window: a held vowel, a steady tone, and a voice of fixed pitch gated at
//!   a syllable's rate alike.
//! - A sound that starts is marked until the window has passed it, a fan
//!   switching on or a step up in the noise included, about 1.5 s at the
//!   tested setting. A step down marks nothing: the minimum follows `S`
//!   down.
//! - Music, a dog and a television are marked as a talker is.
//! - A talker under noise at the talker's own level is marked in far fewer of
//!   its blocks than in quiet.
//! - `S` starts at the first block's power, so a detector started during
//!   speech has a floor that is too high until the window has passed a pause.
//!   [`Reading::settled`] says when the window is full, not that the floor is
//!   right.
//! - After a run of digital silence the minimum is zero for a window, the
//!   floor is `F_min`, and every bin whose power is above `t F_min` is
//!   marked: at the tested `F_min`, any noise above about `1.6e-11` per
//!   sample at a block of 256. `F_min` keeps a floor of zero from marking
//!   every bin that is not exactly zero; it does not hide the noise that
//!   follows silence.
//! - Behind a canceller whose filter has not converged, more echo is left
//!   than `g` allows for, and playback is marked.
//!
//! It holds no hangover and joins no blocks into runs: that is the reader's
//! rule, as [`crate::activity`]'s documentation says of its blocks.
//! [`Vad::marks`] is the per-bin measure, for a reader that weights bins.
//!
//! # The tested setting
//!
//! At a nominal 16 kHz and a block of 256 frames (16 ms), the setting the
//! tests run at:
//!
//! | field | value | from |
//! |---|---|---|
//! | band | bins `10..=128`, 312.5 to 4000 Hz | the earlier run's 300 to 4000 Hz |
//! | `smoothing` | 0.922 | the earlier run's 0.85 per 32 ms hop: `sqrt(0.85)` |
//! | `window` | 94 | the earlier run's 47 hops of 32 ms: 1.5 s |
//! | `bias` | 2.0 | the earlier run's, kept |
//! | `threshold` | 4.0 (6 dB) | the earlier run's, kept |
//! | `min_floor` | `1e-9` | below any microphone's self-noise at full scale 1 |
//! | `min_marked` | 6 | above what noise alone marks in one channel |
//! | `known_gain` | 0.01 (-20 dB) | for the canceller's `echo_power` once it has converged |
//!
//! The first five are carried over, not tuned, from an earlier, unpublished
//! run of the minimum-statistics method on 1024-frame Hann windows at a hop
//! of 512, where the mean over channels was read as a binary mask per bin.
//! The times are converted to blocks of 256 and the bias and threshold kept
//! as that run had them, so none is tuned to this transform. A block of 256
//! with no taper
//! has a main lobe 125 Hz wide between nulls: the harmonics of a low voice
//! are not separated.
//!
//! **On recorded rooms.** The tested setting, read on recordings of a
//! four-microphone array in two rooms: the fraction of 16 ms blocks read as
//! speech, four microphones, after the first window of each recording, with
//! no hangover. A block is the talker's, or a sound's, when that source is
//! sounding over at least half of it, within 40 dB of its peak.
//!
//! | what sounds | blocks | speech |
//! |---|---|---|
//! | a talker in a quiet room | 8 859 | 0.68 |
//! | nothing, the same room | 7 867 | 0.01 |
//! | a talker in a second quiet room | 1 088 | 0.69 |
//! | nothing, the second room | 812 | 0.02 |
//! | pink noise alone | 530 | 0.02 |
//! | pink noise at the talker's level, alone | 7 739 | 0.05 |
//! | a talker and pink noise at its level | 8 860 | 0.22 |
//! | a talker about 5 dB over pink noise | 8 860 | 0.38 |
//! | music alone | 530 | 0.95 |
//! | recorded speech and sound, alone | 530 | 0.51 |
//!
//! On one microphone the figures are within 0.06 of these.
//!
//! Behind [`crate::kalman_echo::KalmanCanceller`] (16 partitions, drift
//! 0.99999), with the device's loudspeaker playing speech at -50 dBFS on the
//! first microphone and the canceller taking 27 dB of it out of the band, a
//! talker at -67 dBFS added from 30 s in, over blocks the canceller did not
//! hold:
//!
//! | detector fed | talker and playback (2 231 blocks) | playback alone (2 064 blocks) |
//! |---|---|---|
//! | the microphones | 0.62 | 0.52 |
//! | the residual, no known power | 0.61 | 0.16 |
//! | the residual, `echo_power`, `g = 0.003` | 0.53 | 0.05 |
//! | the residual, `echo_power`, `g = 0.01` | 0.47 | 0.02 |
//! | the residual, `echo_power`, `g = 0.03` | 0.41 | 0.01 |
//! | the residual, `echo_power`, `g = 0.1` | 0.33 | 0.00 |
//!
//! The same talker alone reads 0.67. The talker was placed by adding its
//! recording to the playback's, one recording of each.
//!
//! **Cost**, at four channels and the tested setting, per block: about
//! 25 000 operations, most of them the window's minimum. State: the window
//! of smoothed powers, `4 * band * window` bytes, 45 kB, and under 2 kB
//! besides, all allocated in [`Vad::new`].
//!
//! # Clocks
//!
//! One stream, the spectra's. A block is a span of that stream's clock in
//! one epoch, and a reading is stamped with it and names no epoch. The stage
//! reads no rate: the band is in bins, the window in blocks, and the figures
//! in hertz and seconds above are at a nominal 16 kHz and a block of 256. It
//! compares no stream key. Blocks are taken in order, each starting where the
//! last ended; a break, a loss or a new epoch is told through [`Vad::lost`].
//! Known powers describe the spectra's block, on the spectra's clock.
//!
//! # Saved state
//!
//! [`Vad::save`] writes the state to bytes and [`Vad::restore`] reads them
//! into a state built from the same configuration, which then emits what the
//! saved one would have, to the bit. The saved cursor is an index of the
//! stream last consumed, in its epoch then; whoever restores hands it that
//! stream on from there, or calls [`Vad::lost`] first.

use crate::spectrum::Spectra;
use brenn_stage::saved::{Put, Refused, Take};
use brenn_stage::{Cursor, Message, MessageSink, SpanError, Timing};
use std::fmt;

/// [`Vad`]'s mark in saved bytes.
const MARK: u32 = u32::from_le_bytes(*b"vad1");

/// The most blocks [`VadConfig::window`] accepts.
pub const MAX_WINDOW: usize = 4096;

/// How [`Vad`] reads a stream. There is no default; the tested setting is in
/// the [module documentation](self).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VadConfig {
    /// Frames per block, at least 1: spectra of another span length are
    /// refused. Frames of the stream's clock.
    pub block: usize,
    /// The band's first bin.
    pub first_bin: usize,
    /// The band's last bin: `first_bin <= last_bin <= block`.
    pub last_bin: usize,
    /// `a`, the smoothing per block: finite, in `[0, 1)`.
    pub smoothing: f32,
    /// `D`, the minimum's window in blocks consumed: `1..=MAX_WINDOW`.
    pub window: usize,
    /// `b`, the factor on the minimum: finite, above 0.
    pub bias: f32,
    /// `t`, the factor a bin's power must exceed its floor by: finite, above
    /// 0.
    pub threshold: f32,
    /// `F_min`, the least floor, at the spectra's scale: finite, not
    /// negative.
    pub min_floor: f32,
    /// `g`, the factor on known power: finite, not negative. At 0 known
    /// power counts for nothing. Its tested value is for
    /// [`crate::kalman_echo::CancelledBlock::echo_power`] once the canceller
    /// has converged; while its filter is cold, the echo it leaves is
    /// under-read.
    pub known_gain: f32,
    /// `m`, the least marked bins for a block to be speech: in
    /// `1..=(last_bin - first_bin + 1)`.
    pub min_marked: usize,
}

/// One block's reading, the body of a [`Message`] stamped with the spectra's
/// stream and span.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    /// Whether `marked` is at least [`VadConfig::min_marked`].
    pub speech: bool,
    /// Bins of the band marked in this block.
    pub marked: usize,
    /// The sum of `P` over the band, accumulated in `f64`, as `f32`.
    pub power: f32,
    /// The sum of `F` over the band, accumulated in `f64`, as `f32`.
    /// `10 log10(power / floor)` is the block's level over its floor.
    pub floor: f32,
    /// The sum of `g K` over the band, accumulated in `f64`, as `f32`; 0
    /// where no known power was given.
    pub known: f32,
    /// At least [`VadConfig::window`] blocks have been consumed since
    /// construction, so the minimum is over a full window.
    pub settled: bool,
}

/// Why [`Vad`] refused its configuration or a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VadError {
    /// [`VadConfig::block`] is 0 or has no bin past it, or the allocator
    /// refuses its marks.
    BlockFrames,
    /// The band is not `first_bin <= last_bin <= block`, or the allocator
    /// refuses its values.
    Band,
    /// [`VadConfig::smoothing`] is not finite or not in `[0, 1)`.
    Smoothing,
    /// [`VadConfig::window`] is not in `1..=MAX_WINDOW`, or its rows over
    /// the band cannot be counted in a `usize` or the allocator refuses them.
    Window,
    /// [`VadConfig::bias`] is not finite or not above 0.
    Bias,
    /// [`VadConfig::threshold`] is not finite or not above 0.
    Threshold,
    /// [`VadConfig::min_floor`] is not finite or is negative.
    MinFloor,
    /// [`VadConfig::known_gain`] is not finite or is negative.
    KnownGain,
    /// [`VadConfig::min_marked`] is 0 or more than the band's bins.
    MinMarked,
    /// The spectra's span is not [`VadConfig::block`] frames.
    Block { expected: usize, got: u64 },
    /// The spectra's span does not start where the last ended: indices of
    /// the stream's clock.
    Span(SpanError),
    /// A value in the band is not finite, or its power or the channels' mean
    /// of it is not.
    NonFinite,
    /// The known powers are not `channels * bins` values.
    KnownLength { expected: usize, got: usize },
    /// A known power in the band is negative or not finite, or the channels'
    /// mean of it is not finite.
    KnownValue,
}

impl fmt::Display for VadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VadError::BlockFrames => write!(f, "a block of no frames, or too long"),
            VadError::Band => write!(f, "the band is not within the block's bins, or too wide"),
            VadError::Smoothing => write!(f, "the smoothing is not finite and in [0, 1)"),
            VadError::Window => write!(
                f,
                "the window is not 1 to {MAX_WINDOW} blocks, or too large over the band"
            ),
            VadError::Bias => write!(f, "the bias is not finite and above 0"),
            VadError::Threshold => write!(f, "the threshold is not finite and above 0"),
            VadError::MinFloor => write!(f, "the least floor is not finite and not negative"),
            VadError::KnownGain => {
                write!(f, "the gain on known power is not finite and not negative")
            }
            VadError::MinMarked => write!(f, "the least marked bins are not within the band"),
            VadError::Block { expected, got } => {
                write!(f, "spectra of {got} frames where blocks are {expected}")
            }
            VadError::Span(error) => error.fmt(f),
            VadError::NonFinite => write!(f, "a spectral value in the band is not finite"),
            VadError::KnownLength { expected, got } => {
                write!(f, "{got} known powers where there are {expected}")
            }
            VadError::KnownValue => {
                write!(f, "a known power in the band is negative or not finite")
            }
        }
    }
}

impl std::error::Error for VadError {}

impl From<SpanError> for VadError {
    fn from(error: SpanError) -> VadError {
        VadError::Span(error)
    }
}

// TODO(reuse-third-copy-of-filled-allocation-helper): use `buffer::filled`.
/// `len` copies of `value`, or `None` when the allocator refuses them.
fn filled<T: Clone>(len: usize, value: T) -> Option<Vec<T>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(len).ok()?;
    buffer.resize(len, value);
    Some(buffer)
}

/// The detector's state: the smoothed powers, the window of them, and the
/// marks of the last block.
///
/// The state is `Clone`, and a clone continues exactly as the original.
/// Nothing is allocated after [`Vad::new`].
///
/// **Clocks.** It reads one stream's blocks, spans of that stream's clock in
/// one epoch, each starting where the last ended; it compares no stream key
/// and reads no rate. Its caller tells it of every frame it will not be given
/// a block of with [`Vad::lost`], a partial block a producer flushed
/// included.
#[derive(Clone, Debug)]
pub struct Vad {
    config: VadConfig,
    cursor: Cursor,
    /// Blocks consumed since construction, saturating at the window.
    count: usize,
    /// The window's row the next block's `S` is written to.
    row: usize,
    /// `S` of the band's bins.
    smoothed: Vec<f32>,
    /// The window, bin by bin: bin `i` of the band holds its rows at
    /// `i * window..(i + 1) * window`, row `l mod window` taking `S_l`.
    ring: Vec<f32>,
    /// The marks of the last block, `block + 1` values.
    marks: Vec<bool>,
    /// `P` of the band's bins, for the block being taken.
    power: Vec<f32>,
    /// `g K` of the band's bins, for the block being taken.
    known: Vec<f32>,
}

impl Vad {
    /// A detector reading as `config` says, nothing consumed. Refuses, in
    /// the order of [`VadConfig`]'s fields, any field out of its range; then
    /// a window whose rows over the band cannot be counted in a `usize`; then
    /// a buffer the allocator refuses, as the field it is sized by: the marks
    /// by the block, the band's values by the band, the window's rows by the
    /// window.
    pub fn new(config: VadConfig) -> Result<Vad, VadError> {
        let c = &config;
        if c.block == 0 || c.block == usize::MAX {
            return Err(VadError::BlockFrames);
        }
        if !(c.first_bin <= c.last_bin && c.last_bin <= c.block) {
            return Err(VadError::Band);
        }
        if !(c.smoothing.is_finite() && (0.0..1.0).contains(&c.smoothing)) {
            return Err(VadError::Smoothing);
        }
        if !(1..=MAX_WINDOW).contains(&c.window) {
            return Err(VadError::Window);
        }
        if !(c.bias.is_finite() && c.bias > 0.0) {
            return Err(VadError::Bias);
        }
        if !(c.threshold.is_finite() && c.threshold > 0.0) {
            return Err(VadError::Threshold);
        }
        if !(c.min_floor.is_finite() && c.min_floor >= 0.0) {
            return Err(VadError::MinFloor);
        }
        if !(c.known_gain.is_finite() && c.known_gain >= 0.0) {
            return Err(VadError::KnownGain);
        }
        let band = c.last_bin - c.first_bin + 1;
        if !(1..=band).contains(&c.min_marked) {
            return Err(VadError::MinMarked);
        }
        let rows = band.checked_mul(c.window).ok_or(VadError::Window)?;
        let marks = filled(c.block + 1, false).ok_or(VadError::BlockFrames)?;
        let smoothed = filled(band, 0.0).ok_or(VadError::Band)?;
        let power = filled(band, 0.0).ok_or(VadError::Band)?;
        let known = filled(band, 0.0).ok_or(VadError::Band)?;
        let ring = filled(rows, 0.0).ok_or(VadError::Window)?;
        Ok(Vad {
            config,
            cursor: Cursor::new(),
            count: 0,
            row: 0,
            smoothed,
            ring,
            marks,
            power,
            known,
        })
    }

    /// The stage's lag, 0, and its context, `window * block` frames of the
    /// stream's clock: a block is read when its spectra are handed, and the
    /// minimum is over the last `window` blocks. `S` remembers further back,
    /// fading by a factor of `smoothing` per block.
    pub fn timing(&self) -> Timing {
        Timing {
            lag: 0,
            context: (self.config.window as u64).saturating_mul(self.config.block as u64),
        }
    }

    /// Takes one block's spectra and emits exactly one [`Reading`] to
    /// `messages`, stamped with the spectra's stream and span, by the
    /// recurrences of the [module documentation](self). Any count of
    /// channels is taken, and the means are over those given.
    ///
    /// `known` is the power, per channel and bin in the layout of the
    /// spectra's values (`channels * bins` values, channel by channel), of
    /// sound in this block known not to be a talker: behind
    /// [`crate::kalman_echo::KalmanCanceller`], the block's
    /// [`crate::kalman_echo::CancelledBlock::echo_power`]. It describes the
    /// spectra's block on the spectra's clock. `None` is as a slice of zeros,
    /// to the bit; only the band's bins are read.
    ///
    /// The spectra's span is of their stream's clock in one epoch, and starts
    /// where the last one ended unless it is the first since construction or
    /// [`Vad::lost`]. Refuses, in this order and before anything changes or
    /// is emitted: a span of other than `block` frames, a span that does not
    /// start where the last ended, a value in the band's bins that is not
    /// finite or whose power or channels' mean is not, a `known` of another
    /// length, and a `known` value in the band that is negative or not finite
    /// or whose channels' mean is not.
    pub fn process(
        &mut self,
        spectra: Spectra<'_>,
        known: Option<&[f32]>,
        messages: &mut impl MessageSink<Message<Reading>>,
    ) -> Result<(), VadError> {
        let span = spectra.span();
        let block = self.config.block;
        if span.len() != block as u64 {
            return Err(VadError::Block {
                expected: block,
                got: span.len(),
            });
        }
        self.cursor.check(span)?;
        let (first, last) = (self.config.first_bin, self.config.last_bin);
        let (channels, bins) = (spectra.channels(), spectra.bins());
        let scale = 1.0 / channels as f32;

        for (i, k) in (first..=last).enumerate() {
            let mut sum = 0.0f32;
            for c in 0..channels {
                let x = spectra.channel(c)[k];
                if !(x.re.is_finite() && x.im.is_finite()) {
                    return Err(VadError::NonFinite);
                }
                sum += x.norm_sqr();
            }
            let power = sum * scale;
            if !power.is_finite() {
                return Err(VadError::NonFinite);
            }
            self.power[i] = power;
        }
        let gain = self.config.known_gain;
        match known {
            None => self.known.fill(0.0),
            Some(known) => {
                let expected = channels * bins;
                if known.len() != expected {
                    return Err(VadError::KnownLength {
                        expected,
                        got: known.len(),
                    });
                }
                for (i, k) in (first..=last).enumerate() {
                    let mut sum = 0.0f32;
                    for c in 0..channels {
                        let value = known[c * bins + k];
                        if !(value.is_finite() && value >= 0.0) {
                            return Err(VadError::KnownValue);
                        }
                        sum += value;
                    }
                    let mean = sum * scale;
                    if !mean.is_finite() {
                        return Err(VadError::KnownValue);
                    }
                    self.known[i] = gain * mean;
                }
            }
        }

        let a = self.config.smoothing;
        let fresh = self.count == 0;
        let window = self.config.window;
        let filled = (self.count + 1).min(window);
        let (bias, threshold, min_floor) = (
            self.config.bias,
            self.config.threshold,
            self.config.min_floor,
        );
        let (mut marked, mut power_sum, mut floor_sum, mut known_sum) = (0, 0.0f64, 0.0f64, 0.0f64);
        for (i, k) in (first..=last).enumerate() {
            let power = self.power[i];
            let s = if fresh {
                power
            } else {
                a * self.smoothed[i] + (1.0 - a) * power
            };
            self.smoothed[i] = s;
            let rows = &mut self.ring[i * window..(i + 1) * window];
            rows[self.row] = s;
            let minimum = rows[..filled].iter().copied().fold(f32::INFINITY, f32::min);
            let floor = (bias * minimum).max(min_floor);
            let known = self.known[i];
            let mark = power > threshold * (floor + known);
            self.marks[k] = mark;
            marked += usize::from(mark);
            power_sum += f64::from(power);
            floor_sum += f64::from(floor);
            known_sum += f64::from(known);
        }
        self.row = (self.row + 1) % window;
        self.count = filled;
        self.cursor.advance(span);
        messages.emit(Message {
            stream: spectra.stream(),
            span,
            body: Reading {
                speech: marked >= self.config.min_marked,
                marked,
                power: power_sum as f32,
                floor: floor_sum as f32,
                known: known_sum as f32,
                settled: self.count >= window,
            },
        });
        Ok(())
    }

    /// The marks of the last block consumed, `block + 1` values, one per
    /// bin: `false` outside the band and before the first block. Of the
    /// block of the last [`Reading`] emitted.
    pub fn marks(&self) -> &[bool] {
        &self.marks
    }

    /// States a discontinuity: blocks after the last one consumed that the
    /// stage will not be given, a loss of known length, a break or a new
    /// epoch alike. It takes no index and emits nothing. The next spectra may
    /// start at any index. `S`, the window and the count of blocks consumed
    /// are kept: the floor is of the room and not of an index, and the window
    /// counts blocks consumed, not frames elapsed.
    pub fn lost(&mut self) {
        self.cursor.lost();
    }

    /// Saves the state, as `brenn_stage::saved` states: the configuration's
    /// block, band and window, for the check; the cursor; the count of
    /// blocks consumed, saturated at the window; the window's next row; `S`;
    /// the window's filled rows; and the band's marks. Allocates nothing
    /// where `put`'s vector has room.
    ///
    /// The cursor's end is an index of the stream last consumed, in the
    /// epoch it was counting in; the bytes name neither.
    pub fn save(&self, put: &mut Put<'_>) {
        let c = &self.config;
        put.mark(MARK);
        put.usize(c.block);
        put.usize(c.first_bin);
        put.usize(c.last_bin);
        put.usize(c.window);
        self.cursor.save(put);
        put.usize(self.count);
        put.usize(self.row);
        put.f32s(&self.smoothed);
        for rows in self.ring.chunks(c.window) {
            put.f32s(&rows[..self.count]);
        }
        for &mark in &self.marks[c.first_bin..=c.last_bin] {
            put.bool(mark);
        }
    }

    /// Restores a state [`Vad::save`] saved into this one, built from the
    /// configuration the saved one was. It then continues as the saved one
    /// would, to the bit. Refuses, changing nothing: another mark, bytes
    /// that end early, another block, band or window, a count above the
    /// window, a next row that a state of that count cannot have, and a
    /// smoothed power that is negative or not finite. Allocates nothing.
    ///
    /// The spectra handed next continue the saved stream in the saved epoch
    /// from where the saved state stood, or [`Vad::lost`] is called first.
    pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused> {
        let c = self.config;
        let band = c.last_bin - c.first_bin + 1;
        let mut ahead = take.clone();
        ahead.mark(MARK)?;
        for (what, value) in [
            ("block", c.block),
            ("first bin", c.first_bin),
            ("last bin", c.last_bin),
            ("window", c.window),
        ] {
            if ahead.usize(what)? != value {
                return Err(Refused::Value { what });
            }
        }
        let mut cursor = Cursor::new();
        cursor.restore(&mut ahead)?;
        let count = ahead.usize("count of blocks")?;
        if count > c.window {
            return Err(Refused::Value {
                what: "count of blocks",
            });
        }
        let row = ahead.usize("next row")?;
        if row >= c.window || (count < c.window && row != count) {
            return Err(Refused::Value { what: "next row" });
        }
        let smoothed = ahead.f32s(band)?;
        let rows = ahead.f32s(band * count)?;
        let valid = |v: f32| v.is_finite() && v >= 0.0;
        if !smoothed.iter().all(valid) || !rows.iter().all(valid) {
            return Err(Refused::Value {
                what: "smoothed power",
            });
        }
        let marks_at = ahead.clone();
        for _ in 0..band {
            ahead.bool("mark")?;
        }

        *take = ahead;
        self.cursor = cursor;
        self.count = count;
        self.row = row;
        for (to, from) in self.smoothed.iter_mut().zip(smoothed.iter()) {
            *to = from;
        }
        let mut values = rows.iter();
        for bin_rows in self.ring.chunks_mut(c.window) {
            for (to, from) in bin_rows[..count].iter_mut().zip(&mut values) {
                *to = from;
            }
        }
        let mut marks = marks_at;
        self.marks.fill(false);
        for mark in &mut self.marks[c.first_bin..=c.last_bin] {
            *mark = marks.bool("mark").expect("read once already");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fft::Fft;
    use crate::kalman_echo::{self, KalmanCanceller, KalmanConfig};
    use crate::spectrum::{Complex, block_transform};
    use crate::test_signals::{FS, Noise, convolve, mean_square, noises, sum, white, with_noise};
    use brenn_stage::{Planar, PlanarMut, Span, StreamKey};

    const B: usize = 256;
    const BINS: usize = B + 1;
    const STREAM: StreamKey = StreamKey(5);
    /// The share of white noise's power in the tested band, bins 10..=128.
    const BAND_SHARE: f64 = 119.0 / 256.0;

    // TODO(reuse-vad-tested-setting-spelled-out-again-in-tests): use
    // `test_signals::tested_vad_config`.
    fn tested() -> VadConfig {
        VadConfig {
            block: B,
            first_bin: 10,
            last_bin: 128,
            smoothing: 0.922,
            window: 94,
            bias: 2.0,
            threshold: 4.0,
            min_floor: 1e-9,
            known_gain: 0.01,
            min_marked: 6,
        }
    }

    fn vad(config: VadConfig) -> Vad {
        Vad::new(config).unwrap()
    }

    /// The block transforms of `lines`' whole blocks: per block, every
    /// channel's bins, channel by channel.
    fn transforms(lines: &[Vec<f32>]) -> Vec<Vec<Complex>> {
        let fft = Fft::new(2 * B);
        let mut scratch = vec![Complex::ZERO; 2 * B];
        (0..lines[0].len() / B)
            .map(|l| {
                let mut values = vec![Complex::ZERO; lines.len() * BINS];
                for (line, bins) in lines.iter().zip(values.chunks_mut(BINS)) {
                    block_transform(&fft, &mut scratch, &line[l * B..(l + 1) * B], bins);
                }
                values
            })
            .collect()
    }

    /// One reading and the marks after it.
    type Read = (Reading, Vec<bool>);

    /// Runs `vad` over `blocks`, block `l` stamped with the span from
    /// `first + l * block`, with `known[l]` where given.
    fn run_from(
        vad: &mut Vad,
        blocks: &[Vec<Complex>],
        known: Option<&[Vec<f32>]>,
        first: u64,
    ) -> Vec<Read> {
        let block = vad.config.block;
        blocks
            .iter()
            .enumerate()
            .map(|(l, values)| {
                let channels = values.len() / (block + 1);
                let span = Span::from_len(first + (l * block) as u64, block as u64).unwrap();
                let spectra = Spectra::new(STREAM, span, channels, values).unwrap();
                let mut said = Vec::new();
                vad.process(spectra, known.map(|k| k[l].as_slice()), &mut |m| {
                    said.push(m)
                })
                .unwrap();
                assert_eq!(said.len(), 1);
                assert_eq!((said[0].stream, said[0].span), (STREAM, span));
                (said[0].body, vad.marks().to_vec())
            })
            .collect()
    }

    fn run(vad: &mut Vad, blocks: &[Vec<Complex>], known: Option<&[Vec<f32>]>) -> Vec<Read> {
        run_from(vad, blocks, known, 0)
    }

    /// A reading's bits, so that two compare to the bit.
    fn reading_bits(r: &Reading) -> ReadingBits {
        let bits = (r.power.to_bits(), r.floor.to_bits(), r.known.to_bits());
        (r.speech, r.marked, bits.0, bits.1, bits.2, r.settled)
    }

    /// A reading's fields, its `f32`s by their bits.
    type ReadingBits = (bool, usize, u32, u32, u32, bool);

    fn all_bits(reads: &[Read]) -> Vec<(ReadingBits, Vec<bool>)> {
        reads
            .iter()
            .map(|(r, m)| (reading_bits(r), m.clone()))
            .collect()
    }

    /// Whether frame `t` is in a burst of a gate `on` frames on and `on`
    /// off, shifted by `offset`.
    fn gate_on(t: usize, on: usize, offset: usize) -> bool {
        ((t + offset) / on).is_multiple_of(2)
    }

    /// Harmonics of `pitch` Hz from `low` to `high` Hz at a nominal 16 kHz,
    /// of equal amplitude and mean power `power` while on, gated `on`
    /// frames on and `on` off, shifted by `offset`.
    fn talker(
        len: usize,
        pitch: f64,
        (low, high): (f64, f64),
        power: f64,
        on: usize,
        offset: usize,
    ) -> Vec<f32> {
        let harmonics: Vec<f64> = (1..)
            .map(|h| h as f64 * pitch)
            .skip_while(|f| *f < low)
            .take_while(|f| *f <= high)
            .collect();
        let amplitude = (2.0 * power / harmonics.len() as f64).sqrt();
        // Phases drawn at random: phases in a fixed progression make the
        // harmonics' leakage into each other's bins interfere alike in every
        // block, which no voice does.
        let mut draw = Noise(pitch as u64);
        let phases: Vec<f64> = harmonics
            .iter()
            .map(|_| (f64::from(draw.next()) + 1.0) * std::f64::consts::PI)
            .collect();
        (0..len)
            .map(|t| {
                if !gate_on(t, on, offset) {
                    return 0.0;
                }
                let time = t as f64 / FS as f64;
                harmonics
                    .iter()
                    .zip(&phases)
                    .map(|(f, phase)| (2.0 * std::f64::consts::PI * f * time + phase).sin())
                    .sum::<f64>() as f32
                    * amplitude as f32
            })
            .collect()
    }

    /// The indices of the blocks lying wholly inside a burst (`true`) or a
    /// gap (`false`) of the gate, from `from` on, the frames `lead` before
    /// each block included; a gap block also has the block before it in
    /// the gap.
    fn blocks_in(
        blocks: usize,
        on: usize,
        offset: usize,
        burst: bool,
        lead: usize,
        from: usize,
    ) -> Vec<usize> {
        let wholly = |l: usize| {
            let start = (l * B).saturating_sub(lead);
            (start..(l + 1) * B).all(|t| gate_on(t, on, offset) == burst)
        };
        (from.max(1)..blocks)
            .filter(|&l| wholly(l) && (burst || wholly(l - 1)))
            .collect()
    }

    fn fraction(reads: &[Read], which: &[usize]) -> f64 {
        assert!(!which.is_empty());
        which.iter().filter(|&&l| reads[l].0.speech).count() as f64 / which.len() as f64
    }

    #[test]
    fn the_recurrences_are_as_documented() {
        let config = VadConfig {
            block: 16,
            first_bin: 2,
            last_bin: 12,
            smoothing: 0.7,
            window: 5,
            bias: 1.5,
            threshold: 3.0,
            min_floor: 1e-3,
            known_gain: 0.5,
            min_marked: 3,
        };
        let (channels, bins, count) = (3, 17, 80usize);
        let mut noise = Noise(31);
        let blocks: Vec<Vec<Complex>> = (0..count)
            .map(|_| {
                let level = 10f32.powf(noise.next() * 1.5);
                (0..channels * bins)
                    .map(|_| Complex::new(noise.next() * level, noise.next() * level))
                    .collect()
            })
            .collect();
        let known: Vec<Vec<f32>> = (0..count)
            .map(|l| {
                (0..channels * bins)
                    .map(|_| {
                        if l.is_multiple_of(2) {
                            0.0
                        } else {
                            (noise.next() + 1.0) * 0.3
                        }
                    })
                    .collect()
            })
            .collect();
        let got = run(&mut vad(config), &blocks, Some(&known));

        let (first, last, a) = (2, 12, 0.7f64);
        let mut history: Vec<Vec<f64>> = Vec::new();
        for (l, (reading, marks)) in got.iter().enumerate() {
            let mean =
                |f: &dyn Fn(usize) -> f64| (0..channels).map(f).sum::<f64>() / channels as f64;
            let p: Vec<f64> = (first..=last)
                .map(|k| {
                    mean(&|c| {
                        let x = blocks[l][c * bins + k];
                        f64::from(x.re).powi(2) + f64::from(x.im).powi(2)
                    })
                })
                .collect();
            let s: Vec<f64> = match history.last() {
                None => p.clone(),
                Some(s) => s
                    .iter()
                    .zip(&p)
                    .map(|(s, p)| a * s + (1.0 - a) * p)
                    .collect(),
            };
            history.push(s);
            let window = &history[history.len().saturating_sub(5)..];
            let (mut marked, mut power, mut floor, mut known_sum) = (0, 0.0, 0.0, 0.0);
            for (i, k) in (first..=last).enumerate() {
                let m = window.iter().map(|s| s[i]).fold(f64::INFINITY, f64::min);
                let f = (1.5 * m).max(1e-3);
                let g_k = 0.5 * mean(&|c| f64::from(known[l][c * bins + k]));
                let mark = p[i] > 3.0 * (f + g_k);
                assert_eq!(marks[k], mark, "block {l}, bin {k}");
                marked += usize::from(mark);
                power += p[i];
                floor += f;
                known_sum += g_k;
            }
            assert!(marks[..first].iter().chain(&marks[last + 1..]).all(|m| !m));
            assert_eq!(reading.marked, marked, "block {l}");
            assert_eq!(reading.speech, marked >= 3);
            assert_eq!(reading.settled, l >= 4);
            for (got, want) in [
                (reading.power, power),
                (reading.floor, floor),
                (reading.known, known_sum),
            ] {
                assert!(
                    (f64::from(got) - want).abs() <= 1e-5 * want + 1e-12,
                    "block {l}: {got} against {want}"
                );
            }
        }
        assert!(got.iter().any(|r| r.0.speech) && got.iter().any(|r| !r.0.speech));
    }

    #[test]
    fn stationary_noise_is_not_speech() {
        let len = 20 * FS;
        for channels in [1, 4] {
            let reads = run(
                &mut vad(tested()),
                &transforms(&noises(channels, len, 1e-4, 100)),
                None,
            );
            let settled: Vec<&Read> = reads.iter().filter(|r| r.0.settled).collect();
            assert_eq!(settled.len(), reads.len() - 93);
            let speech =
                settled.iter().filter(|r| r.0.speech).count() as f64 / settled.len() as f64;
            let marked =
                settled.iter().map(|r| r.0.marked).sum::<usize>() as f64 / settled.len() as f64;
            if channels == 1 {
                assert!(speech < 0.02, "one channel: {speech}");
                assert!(marked < 1.5, "one channel: {marked} bins marked");
            } else {
                assert_eq!(speech, 0.0, "four channels");
            }
        }
    }

    /// The talker-like signal gated `on` frames on and off at `over_db` over
    /// the band's share of independent noise on `channels` channels, read
    /// at the tested setting: its readings, and the blocks inside a burst
    /// and in a gap once settled.
    fn talker_in_noise(
        channels: usize,
        on: usize,
        over_db: f64,
    ) -> (Vec<Read>, Vec<usize>, Vec<usize>) {
        let (len, noise) = (20 * FS, 1e-4);
        let power = noise * BAND_SHARE * 10f64.powf(over_db / 10.0);
        let signal = talker(len, 150.0, (300.0, 1500.0), power, on, 0);
        let lines = with_noise(&vec![signal; channels], noise, 200);
        let reads = run(&mut vad(tested()), &transforms(&lines), None);
        let blocks = reads.len();
        let window = tested().window;
        (
            reads,
            blocks_in(blocks, on, 0, true, 0, window),
            blocks_in(blocks, on, 0, false, 0, window),
        )
    }

    #[test]
    fn a_talker_like_signal_over_the_noise_is_speech() {
        let (reads, bursts, gaps) = talker_in_noise(4, FS / 2, 6.0);
        let (in_bursts, in_gaps) = (fraction(&reads, &bursts), fraction(&reads, &gaps));
        assert!(in_bursts >= 0.9, "bursts: {in_bursts}");
        assert!(in_gaps <= 0.02, "gaps: {in_gaps}");
        let spacing = FS as f64 / (2 * B) as f64;
        let (mut near, mut all) = (0, 0);
        for &l in &bursts {
            for (k, _) in reads[l].1.iter().enumerate().filter(|(_, m)| **m) {
                let f = k as f64 * spacing;
                let harmonic = (f / 150.0).round() * 150.0;
                all += 1;
                near += usize::from(
                    (300.0..=1500.0).contains(&harmonic) && (f - harmonic).abs() <= 2.0 * spacing,
                );
            }
        }
        assert!(
            near as f64 >= 0.9 * all as f64,
            "{near} of {all} marks near a harmonic"
        );
    }

    /// The limit the module documentation states: a sound that refills its
    /// bins within about half a second raises the floor under itself. A
    /// change that lifts this restates the documentation.
    #[test]
    fn short_gaps_are_a_limit() {
        let (reads, bursts, _) = talker_in_noise(4, FS / 8, 6.0);
        let in_bursts = fraction(&reads, &bursts);
        assert!(in_bursts < 0.1, "bursts: {in_bursts}");
    }

    /// The limit the module documentation states: a talker at the noise's
    /// level is read in fewer of its blocks.
    #[test]
    fn equal_level_is_a_limit() {
        let (over, over_bursts, _) = talker_in_noise(1, FS / 2, 6.0);
        let (equal, equal_bursts, _) = talker_in_noise(1, FS / 2, 0.0);
        assert!(fraction(&equal, &equal_bursts) < fraction(&over, &over_bursts));
    }

    /// A tone of amplitude `amplitude` at `hz` from frame `start` on.
    fn tone(len: usize, hz: f64, amplitude: f32, start: usize) -> Vec<f32> {
        (0..len)
            .map(|t| {
                if t < start {
                    return 0.0;
                }
                let phase = 2.0 * std::f64::consts::PI * hz * t as f64 / FS as f64;
                amplitude * phase.sin() as f32
            })
            .collect()
    }

    /// Whether any of `reads` marks a bin within `around` of `bin`.
    fn marks_near(reads: &[Read], bin: usize, around: usize) -> bool {
        reads
            .iter()
            .any(|(_, m)| m[bin - around..=bin + around].iter().any(|m| *m))
    }

    #[test]
    fn known_power_is_not_marked() {
        let len = 10 * FS;
        let start = 100 * B;
        let (one, two) = (
            tone(len, 1000.0, 0.05, start),
            tone(len, 2500.0, 0.05, start),
        );
        let lines: Vec<Vec<f32>> = with_noise(&vec![one.clone(); 4], 1e-6, 300)
            .iter()
            .map(|line| sum(line, &two))
            .collect();
        let blocks = transforms(&lines);
        // The first tone's power at its bins and 8 either side, every channel.
        let (bin_one, bin_two) = (32, 80);
        let known: Vec<Vec<f32>> = transforms(&[one])
            .iter()
            .map(|t| {
                let mut powers: Vec<f32> = t.iter().map(|x| x.norm_sqr()).collect();
                for (k, p) in powers.iter_mut().enumerate() {
                    if k.abs_diff(bin_one) > 8 {
                        *p = 0.0;
                    }
                }
                powers.repeat(4)
            })
            .collect();
        let config = VadConfig {
            known_gain: 1.0,
            ..tested()
        };
        let with = run(&mut vad(config), &blocks, Some(&known));
        let without = run(&mut vad(config), &blocks, None);
        // A tone of a whole count of cycles per block fills the bin it is on
        // and the two beside it, of the 2B-point grid.
        assert!(
            marks_near(&without[100..], bin_one, 1),
            "the tone is marked without known power"
        );
        assert!(
            !marks_near(&with, bin_one, 1),
            "the tone is marked with its power known"
        );
        assert!(marks_near(&with[100..], bin_two, 1));
        for (w, wo) in with.iter().zip(&without) {
            assert_eq!(
                w.1[bin_two - 8..=bin_two + 8],
                wo.1[bin_two - 8..=bin_two + 8]
            );
        }
        // `Reading::known` is the sum of g K over the band.
        for (l, (reading, _)) in with.iter().enumerate() {
            let want: f64 = (10..=128).map(|k| f64::from(known[l][k])).sum();
            assert!((f64::from(reading.known) - want).abs() <= 1e-5 * want);
        }

        // None, zeros, and any known at a gain of 0 read alike, to the bit.
        let zeros = vec![vec![0.0f32; 4 * BINS]; blocks.len()];
        let without_bits = |reads: &[Read]| {
            reads
                .iter()
                .map(|(r, m)| (reading_bits(&Reading { known: 0.0, ..*r }), m.clone()))
                .collect::<Vec<_>>()
        };
        let none = run(&mut vad(tested()), &blocks, None);
        let zero = run(&mut vad(tested()), &blocks, Some(&zeros));
        let ignored = run(
            &mut vad(VadConfig {
                known_gain: 0.0,
                ..tested()
            }),
            &blocks,
            Some(&known),
        );
        assert_eq!(all_bits(&zero), all_bits(&none));
        assert_eq!(without_bits(&ignored), without_bits(&none));
    }

    #[test]
    fn a_steady_tone_is_absorbed() {
        let len = 10 * FS;
        let start = 150 * B;
        let lines = with_noise(&vec![tone(len, 1000.0, 0.05, start); 4], 1e-6, 400);
        let reads = run(&mut vad(tested()), &transforms(&lines), None);
        assert!(
            marks_near(&reads[150..153], 32, 1),
            "the tone is marked as it starts"
        );
        assert!(
            !marks_near(&reads[150 + 94 + 60..], 32, 1),
            "the tone is still marked"
        );
    }

    #[test]
    fn a_level_step_is_marked_until_the_window_passes() {
        let len = 12 * FS;
        let step = 300;
        let rising: Vec<Vec<f32>> = noises(1, len, 1e-6, 500)
            .into_iter()
            .map(|line| {
                line.iter()
                    .enumerate()
                    .map(|(t, x)| if t < step * B { *x } else { x * 10.0 })
                    .collect()
            })
            .collect();
        let reads = run(&mut vad(tested()), &transforms(&rising), None);
        assert!(reads[step].0.speech, "the step up is not marked");
        let after: Vec<usize> = (step + 94 + 60..reads.len()).collect();
        assert!(fraction(&reads, &after) <= 0.02);

        let falling: Vec<Vec<f32>> = rising
            .iter()
            .map(|line| {
                line.iter()
                    .enumerate()
                    .map(|(t, x)| if t < step * B { x * 10.0 } else { x / 10.0 })
                    .collect()
            })
            .collect();
        let reads = run(&mut vad(tested()), &transforms(&falling), None);
        assert!(
            reads[step..step + 30].iter().all(|r| r.0.marked == 0),
            "the step down marks"
        );
        let after: Vec<usize> = (step..reads.len()).collect();
        assert!(fraction(&reads, &after) <= 0.02);
    }

    #[test]
    fn zeros_mark_nothing_and_the_least_floor_holds() {
        let len = 6 * FS;
        let quiet = 100;
        // Noise of a power per bin, B s^2, at the least floor.
        let power = f64::from(tested().min_floor) / B as f64;
        let lines: Vec<Vec<f32>> = noises(1, len, power, 600)
            .into_iter()
            .map(|mut line| {
                line[..quiet * B].fill(0.0);
                line
            })
            .collect();
        let blocks = transforms(&lines);
        let reads = run(&mut vad(tested()), &blocks, None);
        assert!(reads[..quiet].iter().all(|r| r.0.marked == 0));
        assert!(
            reads[quiet..quiet + 94]
                .iter()
                .all(|r| r.0.marked < 119 / 2)
        );
        // With no least floor, every bin of the noise after zeros is marked.
        let bare = run(
            &mut vad(VadConfig {
                min_floor: 0.0,
                ..tested()
            }),
            &blocks,
            None,
        );
        assert_eq!(bare[quiet].0.marked, 119);
        // A least floor of ten times the noise's power per bin marks nothing.
        let noise = transforms(&noises(1, len, 1e-6, 601));
        let high = VadConfig {
            min_floor: 10.0 * B as f32 * 1e-6,
            ..tested()
        };
        assert!(
            run(&mut vad(high), &noise, None)
                .iter()
                .all(|r| r.0.marked == 0)
        );
    }

    #[test]
    fn bins_outside_the_band_are_not_read() {
        let blocks = transforms(&noises(2, 4 * FS, 1e-4, 700));
        let loud: Vec<Vec<Complex>> = blocks
            .iter()
            .map(|values| {
                let mut values = values.clone();
                for (i, v) in values.iter_mut().enumerate() {
                    if !(10..=128).contains(&(i % BINS)) {
                        *v = Complex::new(1e3, -1e3);
                    }
                }
                values
            })
            .collect();
        let quiet = run(&mut vad(tested()), &blocks, None);
        let reads = run(&mut vad(tested()), &loud, None);
        assert_eq!(all_bits(&reads), all_bits(&quiet));
        assert!(
            reads
                .iter()
                .all(|(_, m)| m.len() == BINS && m[..10].iter().chain(&m[129..]).all(|m| !m))
        );
    }

    #[test]
    fn the_power_is_the_mean_over_channels() {
        let signal = transforms(&[white(4 * FS, 1e-4, 800)]);
        let four: Vec<Vec<Complex>> = signal
            .iter()
            .map(|v| {
                v.iter()
                    .copied()
                    .chain(std::iter::repeat_n(Complex::ZERO, 3 * BINS))
                    .collect()
            })
            .collect();
        let one: Vec<Vec<Complex>> = signal
            .iter()
            .map(|v| v.iter().map(|x| x.scale(0.5)).collect())
            .collect();
        let a = run(&mut vad(tested()), &four, None);
        let b = run(&mut vad(tested()), &one, None);
        assert_eq!(all_bits(&a), all_bits(&b));
    }

    #[test]
    fn lost_keeps_the_floor_and_takes_any_index() {
        let blocks = transforms(&noises(2, 3 * FS, 1e-4, 900));
        let config = VadConfig {
            window: 20,
            ..tested()
        };
        let want = run(&mut vad(config), &blocks, None);

        let mut stage = vad(config);
        let mut got = run_from(&mut stage, &blocks[..30], None, 1000);
        stage.lost();
        got.extend(run_from(&mut stage, &blocks[30..60], None, 7));
        stage.lost();
        got.extend(run_from(&mut stage, &blocks[60..], None, 1 << 40));
        assert_eq!(all_bits(&got), all_bits(&want));
        let settled: Vec<bool> = got.iter().map(|r| r.0.settled).collect();
        assert!(settled[..19].iter().all(|s| !s) && settled[19..].iter().all(|s| *s));
    }

    fn saved(stage: &Vad) -> Vec<u8> {
        let mut out = Vec::new();
        stage.save(&mut Put::new(&mut out));
        out
    }

    #[test]
    fn every_refusal_changes_nothing() {
        let config = tested();
        let refused = [
            (VadConfig { block: 0, ..config }, VadError::BlockFrames),
            (
                VadConfig {
                    block: usize::MAX,
                    ..config
                },
                VadError::BlockFrames,
            ),
            // Marks of `usize::MAX` bytes: more than any allocation may be.
            (
                VadConfig {
                    block: usize::MAX - 1,
                    ..config
                },
                VadError::BlockFrames,
            ),
            // The window's rows over the band overflow a `usize`.
            (
                VadConfig {
                    block: 1 << 62,
                    first_bin: 0,
                    last_bin: 1 << 62,
                    window: 8,
                    ..config
                },
                VadError::Window,
            ),
            (
                VadConfig {
                    first_bin: 129,
                    ..config
                },
                VadError::Band,
            ),
            (
                VadConfig {
                    last_bin: 257,
                    ..config
                },
                VadError::Band,
            ),
            (
                VadConfig {
                    smoothing: 1.0,
                    ..config
                },
                VadError::Smoothing,
            ),
            (
                VadConfig {
                    smoothing: -0.1,
                    ..config
                },
                VadError::Smoothing,
            ),
            (
                VadConfig {
                    smoothing: f32::NAN,
                    ..config
                },
                VadError::Smoothing,
            ),
            (
                VadConfig {
                    window: 0,
                    ..config
                },
                VadError::Window,
            ),
            (
                VadConfig {
                    window: MAX_WINDOW + 1,
                    ..config
                },
                VadError::Window,
            ),
            (
                VadConfig {
                    bias: 0.0,
                    ..config
                },
                VadError::Bias,
            ),
            (
                VadConfig {
                    bias: f32::INFINITY,
                    ..config
                },
                VadError::Bias,
            ),
            (
                VadConfig {
                    threshold: 0.0,
                    ..config
                },
                VadError::Threshold,
            ),
            (
                VadConfig {
                    threshold: f32::NAN,
                    ..config
                },
                VadError::Threshold,
            ),
            (
                VadConfig {
                    min_floor: -1e-9,
                    ..config
                },
                VadError::MinFloor,
            ),
            (
                VadConfig {
                    min_floor: f32::INFINITY,
                    ..config
                },
                VadError::MinFloor,
            ),
            (
                VadConfig {
                    known_gain: -0.1,
                    ..config
                },
                VadError::KnownGain,
            ),
            (
                VadConfig {
                    known_gain: f32::NAN,
                    ..config
                },
                VadError::KnownGain,
            ),
            (
                VadConfig {
                    min_marked: 0,
                    ..config
                },
                VadError::MinMarked,
            ),
            (
                VadConfig {
                    min_marked: 120,
                    ..config
                },
                VadError::MinMarked,
            ),
        ];
        for (config, error) in refused {
            assert_eq!(Vad::new(config).err(), Some(error), "{config:?}");
        }
        assert!(
            Vad::new(VadConfig {
                smoothing: 0.0,
                min_floor: 0.0,
                known_gain: 0.0,
                min_marked: 119,
                window: MAX_WINDOW,
                ..config
            })
            .is_ok()
        );

        let blocks = transforms(&noises(2, B * 12, 1e-4, 1000));
        let mut stage = vad(VadConfig {
            window: 4,
            ..config
        });
        run(&mut stage, &blocks[..6], None);
        let before = saved(&stage);
        let at = |l: usize| Span::from_len((l * B) as u64, B as u64).unwrap();
        let mut bad = blocks[6].clone();
        bad[BINS + 50] = Complex::new(f32::NAN, 0.0);
        let mut huge = blocks[6].clone();
        huge[60] = Complex::new(1e30, 0.0);
        let short = vec![0.0f32; 2 * BINS - 1];
        let mut negative = vec![0.0f32; 2 * BINS];
        negative[BINS + 20] = -1.0;
        let mut overflowing = vec![0.0f32; 2 * BINS];
        overflowing[20] = f32::MAX;
        overflowing[BINS + 20] = f32::MAX;
        let odd = vec![Complex::ZERO; 2 * B];
        let cases: Vec<(Spectra<'_>, Option<&[f32]>, VadError)> = vec![
            (
                Spectra::new(
                    STREAM,
                    Span::from_len((6 * B) as u64, (B - 1) as u64).unwrap(),
                    2,
                    &odd,
                )
                .unwrap(),
                None,
                VadError::Block {
                    expected: B,
                    got: (B - 1) as u64,
                },
            ),
            (
                Spectra::new(STREAM, at(7), 2, &blocks[7]).unwrap(),
                None,
                VadError::Span(SpanError::NotContinuous {
                    expected: (6 * B) as u64,
                    got: (7 * B) as u64,
                }),
            ),
            (
                Spectra::new(STREAM, at(6), 2, &bad).unwrap(),
                None,
                VadError::NonFinite,
            ),
            (
                Spectra::new(STREAM, at(6), 2, &huge).unwrap(),
                None,
                VadError::NonFinite,
            ),
            (
                Spectra::new(STREAM, at(6), 2, &blocks[6]).unwrap(),
                Some(&short),
                VadError::KnownLength {
                    expected: 2 * BINS,
                    got: 2 * BINS - 1,
                },
            ),
            (
                Spectra::new(STREAM, at(6), 2, &blocks[6]).unwrap(),
                Some(&negative),
                VadError::KnownValue,
            ),
            (
                Spectra::new(STREAM, at(6), 2, &blocks[6]).unwrap(),
                Some(&overflowing),
                VadError::KnownValue,
            ),
        ];
        let marks = stage.marks().to_vec();
        for (spectra, known, error) in cases {
            let mut said = Vec::new();
            assert_eq!(
                stage.process(spectra, known, &mut |m: Message<Reading>| said.push(m)),
                Err(error)
            );
            assert!(said.is_empty());
            assert_eq!(saved(&stage), before);
            assert_eq!(stage.marks(), marks);
        }
        let mut clean = vad(VadConfig {
            window: 4,
            ..config
        });
        let want = run(&mut clean, &blocks, None);
        let got = run_from(&mut stage, &blocks[6..], None, (6 * B) as u64);
        assert_eq!(all_bits(&got), all_bits(&want[6..]));
        assert_eq!(
            VadError::Block {
                expected: 4,
                got: 3
            }
            .to_string(),
            "spectra of 3 frames where blocks are 4"
        );
    }

    #[test]
    fn a_clone_and_a_restored_state_continue_as_the_original() {
        let blocks = transforms(&noises(3, 3 * FS, 1e-4, 1100));
        let config = VadConfig {
            window: 30,
            ..tested()
        };
        // Inside the first window, and after it has wrapped.
        for at in [10, 70] {
            let mut stage = vad(config);
            run(&mut stage, &blocks[..at], None);
            let mut copy = stage.clone();
            let bytes = saved(&stage);
            let mut restored = vad(config);
            let mut take = Take::new(&bytes);
            restored.restore(&mut take).unwrap();
            take.finish().unwrap();
            assert_eq!(saved(&restored), bytes);
            assert_eq!(restored.marks(), stage.marks());
            let first = (at * B) as u64;
            let want = all_bits(&run_from(&mut stage, &blocks[at..], None, first));
            assert_eq!(
                all_bits(&run_from(&mut copy, &blocks[at..], None, first)),
                want
            );
            assert_eq!(
                all_bits(&run_from(&mut restored, &blocks[at..], None, first)),
                want
            );
        }
    }

    #[test]
    fn bytes_that_cannot_be_a_state_are_refused_and_change_nothing() {
        let blocks = transforms(&noises(1, 2 * FS, 1e-4, 1200));
        let config = VadConfig {
            window: 30,
            ..tested()
        };
        let mut source = vad(config);
        run(&mut source, &blocks[..10], None);
        let bytes = saved(&source);
        let mut other = vad(VadConfig {
            window: 31,
            ..tested()
        });
        run(&mut other, &blocks[..10], None);
        let foreign = saved(&other);
        // The count follows the mark, four sizes and the cursor's 13 bytes.
        let count_at = 4 + 4 * 8 + 13;
        let with = |at: usize, value: u64| {
            let mut b = bytes.clone();
            b[at..at + 8].copy_from_slice(&value.to_le_bytes());
            b
        };
        let mut wrong_mark = bytes.clone();
        wrong_mark[0] ^= 1;
        let mut negative = bytes.clone();
        let s_at = count_at + 16;
        negative[s_at..s_at + 4].copy_from_slice(&(-1.0f32).to_le_bytes());
        let cases: [(Vec<u8>, Refused); 6] = [
            (
                wrong_mark,
                Refused::Mark {
                    expected: MARK,
                    found: MARK ^ 1,
                },
            ),
            (foreign, Refused::Value { what: "window" }),
            (
                with(count_at, 31),
                Refused::Value {
                    what: "count of blocks",
                },
            ),
            (with(count_at + 8, 3), Refused::Value { what: "next row" }),
            (
                negative,
                Refused::Value {
                    what: "smoothed power",
                },
            ),
            (
                bytes[..bytes.len() - 1].to_vec(),
                Refused::Short { wanted: 1, left: 0 },
            ),
        ];
        let mut stage = vad(config);
        run(&mut stage, &blocks[..20], None);
        let before = saved(&stage);
        for (offered, refused) in cases {
            let mut take = Take::new(&offered);
            assert_eq!(stage.restore(&mut take), Err(refused));
            assert_eq!(take.left(), offered.len());
            assert_eq!(saved(&stage), before);
        }
    }

    #[test]
    fn timing_is_the_window() {
        assert_eq!(
            vad(tested()).timing(),
            Timing {
                lag: 0,
                context: 94 * 256
            }
        );
    }

    /// Runs a canceller of `mics.len()` microphones over `reference` and
    /// `mics` in one call, handing every view to `each`. Returns every
    /// observation with the first frame of its block.
    fn through_canceller(
        reference: &[f32],
        mics: &[Vec<f32>],
        mut each: impl FnMut(kalman_echo::CancelledBlock<'_>),
    ) -> Vec<(u64, kalman_echo::Observation)> {
        let mut observations = Vec::new();
        let mut canceller = KalmanCanceller::new(KalmanConfig {
            mics: mics.len(),
            partitions: 2,
            drift: 0.99999,
        })
        .unwrap();
        let len = reference.len();
        let reference = [reference];
        let mic_views: Vec<&[f32]> = mics.iter().map(|m| m.as_slice()).collect();
        let mut outs = vec![vec![0.0f32; len]; mics.len()];
        let mut out_views: Vec<&mut [f32]> = outs.iter_mut().map(|o| o.as_mut_slice()).collect();
        canceller
            .process(
                &Planar::new(StreamKey(1), 0, &reference).unwrap(),
                &Planar::new(STREAM, 0, &mic_views).unwrap(),
                Span::new(0, len as u64).unwrap(),
                &mut PlanarMut::new(0, &mut out_views).unwrap(),
                &mut |m: Message<kalman_echo::Observation>| {
                    observations.push((m.span.start(), m.body))
                },
                &mut each,
            )
            .unwrap();
        observations
    }

    /// Microphone `mic`'s cancellation depth in dB over the blocks not held
    /// that start within `[start, end)` seconds of `observations`.
    fn depth_db(
        observations: &[(u64, kalman_echo::Observation)],
        mic: usize,
        start: usize,
        end: usize,
    ) -> f64 {
        let span = (start * FS) as u64..(end * FS) as u64;
        let (fed, left) = observations
            .iter()
            .filter(|(at, o)| o.mic == mic && !o.held && span.contains(at))
            .fold((0.0, 0.0), |(fed, left), (_, o)| {
                (
                    fed + f64::from(o.mic_power),
                    left + f64::from(o.output_power),
                )
            });
        10.0 * (fed / left).log10()
    }

    /// Hands `view` to `stage` with `known` or none, and keeps the reading.
    fn read_view(
        stage: &mut Vad,
        view: &kalman_echo::CancelledBlock<'_>,
        known: bool,
        reads: &mut Vec<Read>,
    ) {
        let known = known.then(|| view.echo_power());
        stage
            .process(view.residual(), known, &mut |m: Message<Reading>| {
                reads.push((m.body, Vec::new()))
            })
            .unwrap();
        reads.last_mut().unwrap().1 = stage.marks().to_vec();
    }

    #[test]
    fn behind_the_canceller_it_reads_the_microphones() {
        let len = 10 * FS;
        let noise = 1e-4;
        let signal = talker(
            len,
            150.0,
            (300.0, 1500.0),
            4.0 * noise * BAND_SHARE,
            FS / 2,
            0,
        );
        let mics = with_noise(&vec![signal; 4], noise, 1300);
        let (mut through, mut views) = (vad(tested()), Vec::new());
        through_canceller(&vec![0.0; len], &mics, |view| {
            read_view(&mut through, &view, true, &mut views)
        });
        let direct = run(&mut vad(tested()), &transforms(&mics), None);
        assert_eq!(all_bits(&views), all_bits(&direct));
        let bursts = blocks_in(views.len(), FS / 2, 0, true, 0, 94);
        assert!(fraction(&views, &bursts) >= 0.9);
    }

    /// A short echo path for microphone `m`: 64 taps of decaying noise.
    fn short_path(m: u64) -> Vec<f32> {
        let mut noise = Noise(1400 + m);
        (0..64)
            .map(|k| noise.next() * (-(k as f32) / 12.0).exp() * 0.5)
            .collect()
    }

    #[test]
    fn the_devices_own_voice_is_not_speech_behind_the_canceller() {
        let len = 40 * FS;
        let on = FS / 2;
        let reference = talker(len, 150.0, (300.0, 1500.0), 1e-2, on, 0);
        let echoes: Vec<Vec<f32>> = (0..4)
            .map(|m| convolve(&reference, &short_path(m)))
            .collect();
        let echo_on: f64 = echoes.iter().map(|e| mean_square(e)).sum::<f64>() / 4.0 * 2.0;
        let mics: Vec<Vec<f32>> = noises(4, len, echo_on / 100.0, 1500)
            .iter()
            .zip(&echoes)
            .map(|(n, e)| sum(n, e))
            .collect();
        // Read once the canceller has converged, over the last 20 s.
        let from = 20 * FS / B;
        let reference_bursts = blocks_in(len / B, on, 0, true, 64, from);

        let (mut known, mut bare) = (vad(tested()), vad(tested()));
        let (mut with, mut without) = (Vec::new(), Vec::new());
        let observations = through_canceller(&reference, &mics, |view| {
            read_view(&mut known, &view, true, &mut with);
            read_view(&mut bare, &view, false, &mut without);
        });
        // Converged when the reading began: each microphone's depth over
        // [15, 20] s is within 3 dB of its depth over [35, 40] s.
        for mic in 0..4 {
            let (then, last) = (
                depth_db(&observations, mic, 15, 20),
                depth_db(&observations, mic, 35, 40),
            );
            assert!(
                (then - last).abs() <= 3.0,
                "microphone {mic}: depth {then} dB over [15, 20] s, {last} dB over [35, 40] s"
            );
        }
        let (with, without) = (
            fraction(&with, &reference_bursts),
            fraction(&without, &reference_bursts),
        );
        assert!(
            with <= without,
            "{with} with the echo power against {without} without"
        );
        assert!(with < 0.05, "playback read as speech in {with}");

        // A talker 10 dB under the echo, in bursts of its own.
        let (other_on, offset) = (FS * 6 / 10, FS / 4);
        let other = talker(
            len,
            210.0,
            (420.0, 2100.0),
            echo_on / 10.0,
            other_on,
            offset,
        );
        let mics: Vec<Vec<f32>> = mics.iter().map(|m| sum(m, &other)).collect();
        let (mut stage, mut reads) = (vad(tested()), Vec::new());
        through_canceller(&reference, &mics, |view| {
            read_view(&mut stage, &view, true, &mut reads)
        });
        let talker_bursts = blocks_in(len / B, other_on, offset, true, 0, from);
        let read = fraction(&reads, &talker_bursts);
        assert!(read >= 0.5, "the talker read as speech in {read}");
    }
}
