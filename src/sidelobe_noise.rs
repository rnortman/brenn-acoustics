//! What the noise looks like across a layout's microphones and the windows
//! before, for each place its caller may come to listen at, learned from the
//! stretches of sound in which that place was quietest: [`SidelobeNoise`].
//!
//! A stage on the stage protocol, the `brenn_stage` crate. It takes, block by
//! block, the spectra of a layout's microphones under convention 10
//! ([`Spectra`], by the block transform of [`crate::spectrum`]) and, per
//! target, its caller's [`Word`]. For each target it keeps per bin the
//! covariance of the microphones of the current window stacked with those of
//! past windows, and lends it as [`Stacked`], which a beam with taps over
//! past windows is designed from. It computes no transform: a window's
//! spectrum is made from two blocks' spectra.
//!
//! It works on any [`Layout`], at any target [`Region`] the layout can
//! place, and names no geometry. It reads the target's centre through
//! [`Layout::arrivals`] and never its width; [`SidelobeNoise::target`] hands
//! it back as given, width included.
//!
//! # The algorithm
//!
//! `M` microphones; `B` frames per block; `S_m(t)[k]`, `k = 0..=B`,
//! microphone `m`'s block transform of block `t`; `T` taps; `D = M T`; the
//! band is bins `k_0..=k_1`, `K` of them.
//!
//! **Windows.** Window `t` is blocks `t - 1` and `t` under the Hann taper
//! `h[n] = 1/2 - 1/2 cos(pi n / B)`, `n = 0..2B`; its spectrum, bins `0..=B`
//! of the `2B`-point transform, is made from the two blocks' spectra:
//!
//! ```text
//! R_m(t)[k] = S_m(t)[k] + (-1)^k S_m(t-1)[k]
//! X_m(t)[k] = R_m(t)[k] / 2 - R_m(t)[k-1] / 4 - R_m(t)[k+1] / 4
//!             with R[-1] = conj(R[1]) and R[B+1] = conj(R[B-1])
//! ```
//!
//! The stacked vector of window `t` at bin `k` holds the microphones of the
//! current window and then of each of the `T - 1` before it: entry `j M + m`
//! is `X_m(t - j)[k]`. A block before the stage's anchor, and a window before
//! it, are zeros.
//!
//! **What is learned.** A *stretch* is `stretch` consecutive windows, the
//! first starting at the first window after the anchor. Stretch `i`'s matrix
//! is the plain mean over its windows,
//! `R_i[k] = (1 / stretch) sum_t x(t)[k] x(t)[k]^H`, and a target that
//! accepts it folds it in, with `n` the count of stretches it has folded:
//!
//! ```text
//! n = 0:   Phi <- R_i
//! n >= 1:  Phi <- Phi + (R_i - Phi) / memory
//! n <- n + 1                                     (held at u32::MAX)
//! ```
//!
//! Nothing is normalised. The top-left `M` by `M` corner of `R_i[k]`, the
//! covariance of the microphones within the stretch's windows, is `C_i[k]`.
//!
//! **The score.** For a target at `p`, with `q[k]` the weights of the
//! superdirective beam towards `p` at `k / 2B` cycles per frame (at the floor
//! `min_white_noise_gain` on its white noise gain, designed against the
//! responses over their root-mean-square gain, so that `beam_k` is at the
//! level of the raw channels as `blocked_k` is) and `e[k]` the unit
//! steering vector of `p`:
//!
//! ```text
//! beam_k    = q^H C_i q
//! blocked_k = ( tr C_i - e^H C_i e ) / (M - 1)
//! s_i       = mean over band bins with beam_k > 0 and blocked_k > 0 of 10 log10(beam_k / blocked_k)
//! ```
//!
//! in dB, computed in `f64`. A stretch with no such bin has no score. The
//! score is low when little of the stretch's sound came from the target's
//! place and high when most did.
//!
//! **The calibration.** `q` and `e` are of the microphones as the
//! [`Calibration`] states them, read for how they differ: the steering
//! vector is `d_m = r_m g_m exp(+2 pi i v a_m)` with `r_m = c_m(v) / ρ(v)`,
//! `c_m(v)` microphone `m`'s gain and phase there ([`Calibration::at`]) and
//! `ρ(v)` the microphones' root-mean-square gain, `e = d / |d|`, and `q` is
//! designed against the model field `r_m conj(r_n) sinc(2 v t_mn)`, its
//! floor on the white noise gain `min_white_noise_gain` times the level
//! towards the target as `crate::superdirective` states it. Gains and phases
//! are both read; a gain common to every microphone changes no score. What
//! is learned, `C_i` and `Phi`, is of the raw channels,
//! in which the microphones' differences already are, and is as true under
//! one calibration as under another: [`SidelobeNoise::set_calibration`]
//! remakes `q` and `e` and keeps it. The band lies within bins `1..=B - 1`,
//! so the response at `v = 0` and `v = 1/2` is not read.
//!
//! **The gate.** Each target keeps its last `ring` scores, the newest
//! included. With `v_0 <= … <= v_{c-1}` those in order and
//! `x = share (c - 1)`, the threshold is
//! `v_floor(x) + (x - floor(x)) (v_ceil(x) - v_floor(x))`, and the gate passes
//! a stretch when `c >= warm` and its score is at or under the threshold. A
//! stretch with no score enters no ring and passes no gate.
//! [`SidelobeNoise::forget_scores`] empties every ring and keeps what was
//! learned, for a caller whose new calibration moves the scores.
//!
//! **The caller's word.** A stretch's word for a target is [`Word::Hold`] if
//! any of its blocks was handed `Hold`, else [`Word::Learn`] if every one was
//! handed `Learn`, else [`Word::Gate`]. `Hold` refuses the stretch, `Learn`
//! accepts it, `Gate` leaves it to the gate. The score enters the ring
//! whatever the word.
//!
//! **The delay.** An accepted stretch is folded in when `delay` further
//! stretches have completed, not before; [`SidelobeNoise::refuse_waiting`]
//! withdraws the acceptance of every stretch waiting for one target. What
//! [`SidelobeNoise::learned`] lends never holds the last `delay` completed
//! stretches nor the stretch under way: at any call it holds nothing of the
//! last `delay * stretch` blocks handed.
//!
//! # What it cannot do
//!
//! - **The gate accepts a share of the stretches whether or not the target's
//!   talker paused.** A talker who speaks at the target for longer than the
//!   ring covers is learned, the quieter part of the speech first, unless
//!   the caller says [`Word::Hold`].
//! - **It scores a place, not a person.** Sound from any source the layout
//!   hears as it hears the target scores as the target's.
//! - **A target that is not where the talker is** scores the talker as noise
//!   and learns it.
//! - **Its memory is short by design**, `memory` stretches: it follows a
//!   source that starts and stops, and forgets a source that has been silent
//!   for a few accepted stretches.
//! - **The statistics are of windows of two blocks on the block grid it was
//!   handed.** A beam that cuts the same stream into blocks elsewhere reads
//!   them as statistics of its own windows, which they are only on average.
//! - **With `delay` 0 it cannot keep a wake phrase out of what it lends**,
//!   and with any `delay` it keeps out only the last `delay * stretch` blocks
//!   before the read: a detector that fires later than that after the phrase
//!   began has let the phrase's start in.
//!
//! # Its place among stages
//!
//! Behind [`crate::kalman_echo::KalmanCanceller`] it is handed each block's
//! residual spectra;
//! elsewhere, a [`crate::spectrum::BlockTransform`]'s. Targets are the places
//! the caller may come to listen at: the region of a track its caller's
//! tracker keeps, a prior from the house, or a fan of directions where it
//! has neither.
//! Words come from whatever knows: a wake detector's fire (`Hold` to the
//! command's end), a camera's or a radar's word that nobody is at a place
//! (`Learn`) or that somebody there is speaking (`Hold`), a tracker's word
//! that a track was not heard. A caller with no such knowledge hands `Gate`.
//!
//! **At a wake.** `delay` is set so that `delay * stretch` blocks is at
//! least the time from the wake phrase's first frame to the block at which
//! the caller reads [`SidelobeNoise::learned`]: the phrase, the detector's
//! latency after it, and whatever the caller adds before it reads. When the
//! detector fires for a talker at a target, the caller reads `learned` for
//! that slot at once and designs its beam from it; calls
//! [`SidelobeNoise::refuse_waiting`] for the slot; hands `Hold` for the slot
//! with every block until the command ends; and runs the retained
//! microphones from before the phrase to the command's end through the beam.
//! Under a shorter `delay` what is lent may hold the phrase's first
//! stretches, which `refuse_waiting` cannot then withdraw.
//!
//! # The tested setting
//!
//! At a nominal 16 kHz: `block` 256; band bins `10..=128`, 312.5 to
//! 4000 Hz; `taps` 5; `stretch` 16 (a quarter of a second); `ring` 62 (16 s);
//! `warm` 8; `share` 0.5; `memory` 4; `delay` 5 (80 blocks, 1.28 s);
//! `min_white_noise_gain` 0.1. On a line of four microphones 33 mm apart, one
//! target. `delay` 5 covers a wake phrase and a detector's latency that
//! together come to 1.28 s: on the recorded wake phrases below, 0.86 to
//! 1.12 s long, that leaves a detector 0.16 to 0.42 s. Each further stretch
//! of `delay` costs `8 M (B + 1) stretch` bytes (131 kB at the tested
//! setting) and statistics a quarter of a second older.
//!
//! # On recorded rooms
//!
//! The tested setting, read on recordings of that line in two furnished
//! rooms, the sources loudspeakers in the room: a synthesised voice reading
//! short commands, each a wake phrase and a command, alone or with an
//! interferer from another place. Two plays of about 70 s of each recording,
//! the block transform and the stage started afresh at each play, one target
//! at the voice's angle, [`Word::Gate`] for every block. Of the stretches
//! wholly inside blocks in which neither source, the voice alone, the
//! interferer alone or both sounded, after the first 5 s, the share the gate
//! accepted, each play's:
//!
//! | recording | neither | voice alone | interferer alone | both |
//! |---|---|---|---|---|
//! | voice alone at 98°, room A | 0.86 / 0.79 | 0.15 / 0.14 | | |
//! | voice alone at 139°, room B | 0.74 / 0.81 | 0.15 / 0.17 | | |
//! | voice at 98° and pink noise at its level from 32°, room A | | | 0.97 / 0.89 | 0.09 / 0.15 |
//! | voice at 98° and a second voice about 4 dB under it from 32°, room A | | | 0.96 / 0.97 | 0.33 / 0.26 |
//! | voice at 139° and a second voice about 5 dB under it from 66°, room B | | | 0.98 / 0.89 | 0.18 / 0.23 |
//! | voice at 98° and recorded music from 32°, room A | | | 0.93 / 0.97 | 0.05 / 0.25 |
//!
//! Cells of fewer than 20 stretches are left empty. The voice alone is
//! refused in 0.83 to 0.86 of its stretches and the interferer alone accepted
//! in 0.89 to 0.98: the gate learns the interferer, and of the voice mostly
//! its pauses. What a beam designed from these statistics does with them,
//! and what it costs a beam when every stretch is accepted, is in
//! [`crate::sidelobe`].
//!
//! **A talker who speaks for longer than the ring.** A recording of the same
//! line in a furnished room, of commands at 98° and a second voice from 32°
//! throughout, four plays of about two minutes; on one of them the voice at
//! 98° speaks other sentences without a break between commands. There 0.78
//! of the blocks of the stretches the gate accepted held the voice, against
//! 0.87 of all blocks: the gate takes the quieter half of a talker who does
//! not pause, as "What it cannot do" says, and a beam designed from it loses
//! 1.5 dB of that talker. On the three plays on which the voice pauses, 0.01
//! to 0.38 against 0.25 to 0.63.
//!
//! **A late fire.** On the same four plays, as a caller with a wake detector
//! and nothing else: `Gate` throughout; at each command, `learned`, a beam
//! designed from it, `refuse_waiting` and `Hold` to the command's end, the
//! read either when the stretch that holds the wake phrase's end completes or
//! at the first block that ends 0.5 s or more after it. Word errors of the
//! commands through a transcriber (Whisper's small model), of 512 words, and
//! the beam's level against the superdirective beam's over the blocks of the
//! voice alone and of the second voice alone, the range over the plays:
//!
//! | `delay` | read | word errors | voice alone, dB | second voice alone, dB |
//! |---|---|---|---|---|
//! | 5 | at the phrase's end | 30 | −1.5 to −0.3 | −2.3 to −0.2 |
//! | 5 | 0.5 s after it | 28 | −1.5 to −0.3 | −2.5 to −0.7 |
//! | 7 | at the phrase's end | 48 | −1.4 to −0.2 | −2.2 to +0.1 |
//! | 7 | 0.5 s after it | 44 | −1.4 to −0.3 | −2.2 to +0.1 |
//!
//! A fire 0.5 s late cost nothing at `delay` 5 on these plays, likely
//! because the gate refuses most stretches of a voice at the target on its
//! own (above). `delay` 7 gave nothing back: 48 word errors against 30 with
//! the read at the phrase's end, 44 against 28 with it 0.5 s late, on
//! statistics half a second older.
//!
//! # Cost and memory
//!
//! For `M` microphones, `K` band bins, `D = M T`, `J` targets:
//!
//! - Per block: the window, `3 M (B + 1)` complex additions; the scalings by
//!   `1 / stretch`, `K M` for the corner and `(B + 1) D` for the stack; the
//!   corner, `K M (M + 1) / 2` complex multiply-adds; the stacked products,
//!   `(B + 1) D (D + 1) / 2`, where the departing stretch is accepted by some
//!   target. At the tested setting 1 190 and 53 970, at most 3.4 million a
//!   second.
//! - Per stretch and target: the score, of the order of `2 K M^2`
//!   multiply-adds and `K` logarithms, and a sort of `ring` values; a fold,
//!   `(B + 1) D (D + 1) / 2` complex scale-and-adds. At the tested setting
//!   about 58 000 per target and stretch, 0.23 million a second per target.
//! - At [`SidelobeNoise::set_target`]: `K` runs of the superdirective beam's
//!   loading rule at order `M`; at [`SidelobeNoise::set_calibration`], as
//!   many per target held.
//! - Memory, all allocated in [`SidelobeNoise::new`], in bytes: the windows
//!   kept for the delay and the stack, `8 M (B + 1) (delay stretch + T)`,
//!   699 kB at the tested setting; the departing stretch's matrix,
//!   `8 (B + 1) D (D + 1) / 2`, 432 kB; per target slot the same again, the
//!   ring, `4 ring`, and the score beam's weights, `32 K M`; the calibration,
//!   `8 M P` at `P` grid points. At the tested setting 1.6 MB with one slot
//!   and 2.9 MB with four.
//!
//! # Clocks
//!
//! One stream, the spectra's. A block is a span of that stream's clock in
//! one epoch; a [`Decision`] is stamped with that stream and the span of its
//! stretch's blocks and names no epoch. The stage reads no rate and compares
//! no stream key: the band is in bins, `stretch`, `ring`, `warm`, `memory`
//! and `delay` count windows or stretches, and every figure in hertz or
//! seconds here is at a nominal 16 kHz and a block of 256. The layout's scale
//! is frames of the microphones' clock per metre, and every microphone is on
//! that one clock. A word describes the spectra's block; nothing can check
//! that it does. Blocks are taken in order, each starting where the last
//! ended; a break, a loss or a new epoch is told through
//! [`SidelobeNoise::lost`]. [`Stacked`] carries no stream, span or index: it
//! is statistics as they stood when lent, on no clock, and its `block` is a
//! count of frames of the clock of the stream it was learned from.
//! [`SidelobeNoise::set_target`], [`SidelobeNoise::set_calibration`] and
//! [`SidelobeNoise::refuse_waiting`] take effect by the order of calls, at
//! no stated index. The calibration's frequencies are cycles per frame of
//! the microphones' clock at its nominal rate.

use crate::array::{ArrivalError, Layout};
use crate::beam_design::Weights;
use crate::calibration::{Calibration, Mismatch};
use crate::region::Region;
use crate::spectrum::{Complex, Spectra};
use crate::windows::{packed, triangle, window};
use brenn_stage::{Cursor, Message, MessageSink, Span, SpanError, Timing};
use std::fmt;

/// The least block [`SidelobeNoiseConfig::block`] accepts, in frames.
const MIN_BLOCK: usize = 16;

/// The longest block [`SidelobeNoiseConfig::block`] accepts, in frames.
const MAX_BLOCK: usize = 32768;

/// The most target slots [`SidelobeNoiseConfig::targets`] accepts.
const MAX_TARGETS: usize = 16;

/// The most taps [`SidelobeNoiseConfig::taps`] accepts.
const MAX_TAPS: usize = 16;

/// The most windows per stretch [`SidelobeNoiseConfig::stretch`] accepts.
const MAX_STRETCH: usize = 1024;

/// The most scores per target [`SidelobeNoiseConfig::ring`] accepts.
const MAX_RING: usize = 4096;

/// The longest delay [`SidelobeNoiseConfig::delay`] accepts, in stretches.
const MAX_DELAY: usize = 64;

/// The greatest power `|S|²` of a spectral value [`SidelobeNoise::process`]
/// accepts.
///
/// A window value is at most twice a spectral value in magnitude:
/// `|R| <= |S_t| + |S_{t-1}|` and `|X| <= (1/2 + 1/4 + 1/4) max |R|`, so
/// `|X|² <= f32::MAX / 16`, and every product of two window values and each
/// of its two real sums is at most that in magnitude. A stretch's mean is
/// accumulated as a sum of terms each divided by `stretch` before it is
/// added, so it is at most `f32::MAX / 16` but for rounding, whatever
/// `stretch` and `taps`. A stored entry, a running mean of such means, is
/// within the same bound, and the difference of a mean and an entry in a
/// fold is at most `f32::MAX / 8`: no step leaves `f32`'s finite range.
const MAX_POWER: f32 = f32::MAX / 64.0;

/// How [`SidelobeNoise`] learns. There is no default; the tested setting is
/// in the [module documentation](self).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SidelobeNoiseConfig {
    /// `B`, frames per block of the stream's clock: a power of two,
    /// `16..=32768`. Spectra of another span length are refused.
    pub block: usize,
    /// The score's band's first bin: `1 <= first_bin <= last_bin`.
    pub first_bin: usize,
    /// The score's band's last bin: `last_bin <= block - 1`.
    pub last_bin: usize,
    /// Slots for targets: `1..=16`.
    pub targets: usize,
    /// `T`, the current window and the `T - 1` before it: `1..=16`.
    pub taps: usize,
    /// Windows per stretch: `1..=1024`.
    pub stretch: usize,
    /// Scores kept per target: `1..=4096`.
    pub ring: usize,
    /// Scores a target must hold before the gate passes a stretch:
    /// `1..=ring`.
    pub warm: usize,
    /// The quantile of the ring at or under which the gate passes a stretch:
    /// within `(0, 1]`.
    pub share: f32,
    /// The stretches over which a fold forgets: at least 1.
    pub memory: u32,
    /// Stretches an accepted stretch waits before it is folded in: `0..=64`.
    pub delay: usize,
    /// The floor on the white noise gain of the beam the score listens with,
    /// relative to the level towards the target as
    /// [`crate::superdirective`] states it: within `(0, 1]`.
    pub min_white_noise_gain: f32,
}

/// What the caller knows of one target in one block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word {
    /// The caller has nothing to say: the gate decides.
    Gate,
    /// The block holds nothing of the target's talker.
    Learn,
    /// The target's talker is, or may be, speaking.
    Hold,
}

/// One stretch's account of one target: the body of a [`Message`] from
/// [`SidelobeNoise::process`], stamped with the stream and the span of the
/// stretch's blocks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Decision {
    /// The target's slot.
    pub target: usize,
    /// The stretch's score, in dB; `None` where it has none.
    pub score: Option<f32>,
    /// The stretch's word for the target.
    pub word: Word,
    /// Whether the stretch will be folded in, unless its acceptance is
    /// refused while it waits.
    pub accepted: bool,
}

/// The statistics of one target, lent: per bin, the covariance of the
/// stacked vector of `taps` windows of `mics` microphones, and the count of
/// stretches folded in.
///
/// A covariance of order `D = mics * taps` is kept as its upper triangle, row
/// after row: entry `(a, b)`, `a <= b`, at `a D - a (a - 1) / 2 + (b - a)`,
/// the mean of `x_a conj(x_b)`, entry `j * mics + m` of the stack being
/// microphone `m` of the window `j` before the current one; `D (D + 1) / 2`
/// values a bin. The lower triangle is its conjugate.
///
/// [`SidelobeNoise::learned`] lends a slot's; [`Stacked::new`] builds one
/// from a slice, for statistics held elsewhere, another host's or a
/// recording's.
///
/// **Clocks.** It carries no stream, span or index and is on no clock: it is
/// statistics as they stood when lent. Its `block` is a count of frames of
/// the clock of the stream it was learned from, and nothing in it can check
/// which stream that was, nor where that stream's blocks began.
#[derive(Clone, Copy, Debug)]
pub struct Stacked<'a> {
    block: usize,
    mics: usize,
    taps: usize,
    covariances: &'a [Complex],
    stretches: u32,
}

/// Why [`Stacked::new`] refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackedError {
    /// A `block` of zero.
    Block,
    /// A count of microphones of zero.
    Mics,
    /// A count of taps of zero.
    Taps,
    /// The covariances are not `(block + 1) D (D + 1) / 2` values;
    /// `expected` saturates where that product does not fit.
    Covariances { expected: usize, got: usize },
}

impl fmt::Display for StackedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StackedError::Block => write!(f, "statistics of a block of no frames"),
            StackedError::Mics => write!(f, "statistics of no microphones"),
            StackedError::Taps => write!(f, "statistics of no taps"),
            StackedError::Covariances { expected, got } => {
                write!(f, "{got} covariance values where there are {expected}")
            }
        }
    }
}

impl std::error::Error for StackedError {}

impl<'a> Stacked<'a> {
    /// The statistics of windows of two blocks of `block` frames, `taps` of
    /// them stacked, on `mics` microphones: `covariances`, bin after bin,
    /// each the upper triangle of order `mics * taps` in the order the type
    /// states, `block + 1` bins; `stretches`, the count of stretches folded
    /// in. Refuses a `block`, `mics` or `taps` of zero and a slice of another
    /// length; checks no value.
    pub fn new(
        block: usize,
        mics: usize,
        taps: usize,
        covariances: &'a [Complex],
        stretches: u32,
    ) -> Result<Stacked<'a>, StackedError> {
        if block == 0 {
            return Err(StackedError::Block);
        }
        if mics == 0 {
            return Err(StackedError::Mics);
        }
        if taps == 0 {
            return Err(StackedError::Taps);
        }
        let expected = mics
            .checked_mul(taps)
            .and_then(|d| d.checked_mul(d + 1))
            .map(|n| n / 2)
            .and_then(|n| n.checked_mul(block.checked_add(1)?));
        if expected != Some(covariances.len()) {
            return Err(StackedError::Covariances {
                expected: expected.unwrap_or(usize::MAX),
                got: covariances.len(),
            });
        }
        Ok(Stacked {
            block,
            mics,
            taps,
            covariances,
            stretches,
        })
    }

    /// Frames per block of the stream the statistics were learned from.
    pub fn block(&self) -> usize {
        self.block
    }

    /// Microphones.
    pub fn mics(&self) -> usize {
        self.mics
    }

    /// Windows stacked: the current and `taps - 1` before it.
    pub fn taps(&self) -> usize {
        self.taps
    }

    /// Bins: `block + 1`.
    pub fn bins(&self) -> usize {
        self.block + 1
    }

    /// The order of each covariance, `mics * taps`.
    pub fn order(&self) -> usize {
        self.mics * self.taps
    }

    /// Bin `bin`'s covariance, the upper triangle of order
    /// [`Stacked::order`], `D (D + 1) / 2` values. Panics on a bin not below
    /// [`Stacked::bins`], as a slice does.
    pub fn covariance(&self, bin: usize) -> &'a [Complex] {
        assert!(bin < self.bins(), "bin {bin} of {}", self.bins());
        let size = triangle(self.order());
        &self.covariances[bin * size..(bin + 1) * size]
    }

    /// The count of stretches folded in, held at `u32::MAX`.
    pub fn stretches(&self) -> u32 {
        self.stretches
    }
}

/// Why [`SidelobeNoise`] refused its configuration, a target or a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SidelobeNoiseError {
    /// [`SidelobeNoiseConfig::block`] is not a power of two within
    /// `16..=32768`.
    Block,
    /// The band is not `1 <= first_bin <= last_bin <= block - 1`.
    Band,
    /// [`SidelobeNoiseConfig::targets`] is not within `1..=16`.
    Targets,
    /// [`SidelobeNoiseConfig::taps`] is not within `1..=16`.
    Taps,
    /// [`SidelobeNoiseConfig::stretch`] is not within `1..=1024`.
    Stretch,
    /// [`SidelobeNoiseConfig::ring`] is not within `1..=4096`.
    Ring,
    /// [`SidelobeNoiseConfig::warm`] is not within `1..=ring`.
    Warm,
    /// [`SidelobeNoiseConfig::share`] is not within `(0, 1]`.
    Share,
    /// [`SidelobeNoiseConfig::memory`] is 0.
    Memory,
    /// [`SidelobeNoiseConfig::delay`] is above 64.
    Delay,
    /// [`SidelobeNoiseConfig::min_white_noise_gain`] is not within `(0, 1]`.
    MinWhiteNoiseGain,
    /// Twice the layout's reach is more than a quarter of a block.
    LayoutTooWide,
    /// A calibration of `got` microphones on a layout of `expected`.
    CalibrationMics { expected: usize, got: usize },
    /// A calibration at `got` grid points where the stage's is at
    /// `expected`.
    CalibrationPoints { expected: usize, got: usize },
    /// A buffer cannot be counted in a `usize` or the allocator refuses it.
    Allocation,
    /// A target slot not below [`SidelobeNoiseConfig::targets`].
    Slot { slot: usize },
    /// The layout refuses the target.
    Target(ArrivalError),
    /// The spectra's channels are not the layout's microphones.
    MicCount { expected: usize, got: usize },
    /// The spectra's span is not [`SidelobeNoiseConfig::block`] frames.
    BlockLength { expected: usize, got: u64 },
    /// The spectra's span does not start where the last ended: indices of
    /// the stream's clock.
    Span(SpanError),
    /// The words are not one per target slot.
    WordsLength { expected: usize, got: usize },
    /// A spectral value is not finite, or its power `|S|²` is above
    /// `f32::MAX / 64`, past which the statistics would not stay finite.
    OutOfRange,
}

impl fmt::Display for SidelobeNoiseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use SidelobeNoiseError as E;
        match self {
            E::Block => write!(
                f,
                "a block that is not a power of two of {MIN_BLOCK} to {MAX_BLOCK} frames"
            ),
            E::Band => write!(f, "the band is not within the block's bins"),
            E::Targets => write!(f, "target slots not 1 to {MAX_TARGETS}"),
            E::Taps => write!(f, "taps not 1 to {MAX_TAPS}"),
            E::Stretch => write!(f, "windows per stretch not 1 to {MAX_STRETCH}"),
            E::Ring => write!(f, "scores kept not 1 to {MAX_RING}"),
            E::Warm => write!(f, "the scores before the gate passes not 1 to the ring"),
            E::Share => write!(f, "the share is not within (0, 1]"),
            E::Memory => write!(f, "a memory of no stretches"),
            E::Delay => write!(f, "a delay of more than {MAX_DELAY} stretches"),
            E::MinWhiteNoiseGain => write!(f, "the white noise gain floor is not within (0, 1]"),
            E::LayoutTooWide => write!(f, "the layout is too wide for the block"),
            E::CalibrationMics { expected, got } => write!(
                f,
                "a calibration of {got} microphones where there are {expected}"
            ),
            E::CalibrationPoints { expected, got } => write!(
                f,
                "a calibration at {got} grid points where the stage's is at {expected}"
            ),
            E::Allocation => write!(f, "the statistics' buffers cannot be allocated"),
            E::Slot { slot } => write!(f, "target slot {slot} is out of range"),
            E::Target(error) => write!(f, "the target: {error}"),
            E::MicCount { expected, got } => write!(
                f,
                "spectra of {got} channels where there are {expected} microphones"
            ),
            E::BlockLength { expected, got } => {
                write!(f, "spectra of {got} frames where blocks are {expected}")
            }
            E::Span(error) => error.fmt(f),
            E::WordsLength { expected, got } => {
                write!(f, "{got} words where there are {expected} slots")
            }
            E::OutOfRange => write!(
                f,
                "a spectral value is not finite or its power is above f32::MAX / 64"
            ),
        }
    }
}

impl std::error::Error for SidelobeNoiseError {}

impl From<Mismatch> for SidelobeNoiseError {
    fn from(m: Mismatch) -> Self {
        match m {
            Mismatch::Mics { expected, got } => Self::CalibrationMics { expected, got },
            Mismatch::Points { expected, got } => Self::CalibrationPoints { expected, got },
        }
    }
}

impl From<SpanError> for SidelobeNoiseError {
    fn from(error: SpanError) -> SidelobeNoiseError {
        SidelobeNoiseError::Span(error)
    }
}

/// One target slot: the target, its score beam, its ring, its waiting
/// acceptances and its statistics.
#[derive(Clone, Debug)]
struct Slot {
    target: Option<Region>,
    /// Whether the slot has held its target since the stretch under way
    /// began.
    since: bool,
    /// Whether a block of the stretch under way was handed `Hold`, and
    /// whether every one was handed `Learn`.
    hold: bool,
    learn: bool,
    /// The score beam's weights `q` and the unit steering vector `e`, at
    /// `i * M + m` for band bin `i`.
    q: Vec<[f64; 2]>,
    e: Vec<[f64; 2]>,
    /// The ring of scores: `count` held, the next written at `next`.
    scores: Vec<f32>,
    count: usize,
    next: usize,
    /// Per stretch `i`, at `i % (delay + 1)`, whether its acceptance stands
    /// and it is not yet folded in.
    waiting: Vec<bool>,
    /// `Phi[k]`, the upper triangle of order `D`, at `k * D (D + 1) / 2`.
    covariances: Vec<Complex>,
    stretches: u32,
}

/// The stage's state: the layout, the windows kept, the stretch under way,
/// the departing stretch and a slot per target.
///
/// The state is `Clone`, and a clone continues exactly as the original.
/// Nothing is allocated after [`SidelobeNoise::new`]. It has no saved form.
///
/// **Clocks.** It reads one stream's blocks, spans of that stream's clock in
/// one epoch, each starting where the last ended; it compares no stream key
/// and reads no rate. The layout's scale is frames of the microphones' clock
/// per metre. Its caller tells it of every block it will not be given with
/// [`SidelobeNoise::lost`].
#[derive(Clone, Debug)]
pub struct SidelobeNoise {
    config: SidelobeNoiseConfig,
    layout: Layout,
    cursor: Cursor,
    weights: Weights,
    /// The block before the next, microphone `m` at `m * (B + 1)`.
    previous: Vec<Complex>,
    /// The last `delay * stretch + T` windows, window `t` at
    /// `(t % that) * M * (B + 1)`, microphone `m` then bin `k` within.
    windows: Vec<Complex>,
    /// Windows made since the anchor.
    made: u64,
    /// The first frame of the stretch under way.
    start: u64,
    /// The stretch under way's corner over the band, band bin `i` at
    /// `i * M (M + 1) / 2`, the upper triangle of order `M`.
    corner: Vec<Complex>,
    /// The departing stretch's matrix, bin `k` at `k * D (D + 1) / 2`.
    departing: Vec<Complex>,
    /// Whether the departing stretch's matrix holds every window of it so
    /// far.
    building: bool,
    /// Working space: a stacked vector, and it divided by `stretch`.
    stack: Vec<Complex>,
    scaled: Vec<Complex>,
    /// Working space: a ring's scores in order.
    sorted: Vec<f32>,
    slots: Vec<Slot>,
}

/// `len` copies of `value`, or [`SidelobeNoiseError::Allocation`].
fn buffer<T: Clone>(len: Option<usize>, value: T) -> Result<Vec<T>, SidelobeNoiseError> {
    crate::buffer::sized(len, value).ok_or(SidelobeNoiseError::Allocation)
}

impl SidelobeNoise {
    /// A stage on `layout`, its microphones as `calibration` states them,
    /// learning as `config` says, every target slot empty and nothing
    /// consumed. The layout and the calibration are cloned and nothing is
    /// borrowed. A caller with no calibration to state hands
    /// [`Calibration::identity`]`(layout.mics(), 2)`; one that will hand
    /// [`SidelobeNoise::set_calibration`] a calibration at `P` points builds
    /// the stage with one at `P`.
    ///
    /// Refuses, in this order: each configuration field out of its range, in
    /// the order of the fields; a layout whose reach, doubled, is more than a
    /// quarter of the block; a calibration of other microphones than the
    /// layout's; a buffer the allocator refuses or whose size does not fit a
    /// `usize`.
    pub fn new(
        layout: &Layout,
        calibration: &Calibration,
        config: SidelobeNoiseConfig,
    ) -> Result<SidelobeNoise, SidelobeNoiseError> {
        use SidelobeNoiseError as E;
        let c = &config;
        if !(c.block.is_power_of_two() && (MIN_BLOCK..=MAX_BLOCK).contains(&c.block)) {
            return Err(E::Block);
        }
        if !(1 <= c.first_bin && c.first_bin <= c.last_bin && c.last_bin < c.block) {
            return Err(E::Band);
        }
        if !(1..=MAX_TARGETS).contains(&c.targets) {
            return Err(E::Targets);
        }
        if !(1..=MAX_TAPS).contains(&c.taps) {
            return Err(E::Taps);
        }
        if !(1..=MAX_STRETCH).contains(&c.stretch) {
            return Err(E::Stretch);
        }
        if !(1..=MAX_RING).contains(&c.ring) {
            return Err(E::Ring);
        }
        if !(1..=c.ring).contains(&c.warm) {
            return Err(E::Warm);
        }
        if !(c.share > 0.0 && c.share <= 1.0) {
            return Err(E::Share);
        }
        if c.memory == 0 {
            return Err(E::Memory);
        }
        if c.delay > MAX_DELAY {
            return Err(E::Delay);
        }
        if !(c.min_white_noise_gain > 0.0 && c.min_white_noise_gain <= 1.0) {
            return Err(E::MinWhiteNoiseGain);
        }
        if !layout.fits_block(c.block) {
            return Err(E::LayoutTooWide);
        }
        let mics = layout.mics();
        calibration.of_mics(mics)?;
        let bins = c.block + 1;
        let band = c.last_bin - c.first_bin + 1;
        let order = mics * c.taps;
        let matrices = bins.checked_mul(triangle(order));
        let kept = (c.delay * c.stretch + c.taps)
            .checked_mul(mics)
            .and_then(|n| n.checked_mul(bins));
        let weights =
            Weights::new(layout, calibration, c.min_white_noise_gain, 0).ok_or(E::Allocation)?;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(c.targets)
            .map_err(|_| E::Allocation)?;
        for _ in 0..c.targets {
            slots.push(Slot {
                target: None,
                since: false,
                hold: false,
                learn: false,
                q: buffer(band.checked_mul(mics), [0.0; 2])?,
                e: buffer(band.checked_mul(mics), [0.0; 2])?,
                scores: buffer(Some(c.ring), 0.0)?,
                count: 0,
                next: 0,
                waiting: buffer(Some(c.delay + 1), false)?,
                covariances: buffer(matrices, Complex::ZERO)?,
                stretches: 0,
            });
        }
        Ok(SidelobeNoise {
            config,
            layout: layout.clone(),
            cursor: Cursor::new(),
            weights,
            previous: buffer(mics.checked_mul(bins), Complex::ZERO)?,
            windows: buffer(kept, Complex::ZERO)?,
            made: 0,
            start: 0,
            corner: buffer(band.checked_mul(triangle(mics)), Complex::ZERO)?,
            departing: buffer(matrices, Complex::ZERO)?,
            building: false,
            stack: buffer(Some(order), Complex::ZERO)?,
            scaled: buffer(Some(order), Complex::ZERO)?,
            sorted: buffer(Some(c.ring), 0.0)?,
            slots,
        })
    }

    /// The target in slot `slot`, `None` where the slot is empty. Panics on a
    /// slot not below [`SidelobeNoiseConfig::targets`], as a slice does.
    pub fn target(&self, slot: usize) -> Option<Region> {
        self.slots[slot].target
    }

    /// Puts `target` in slot `slot`, or empties the slot with `None`.
    ///
    /// A target starts with nothing learned: no stretch folded, an empty
    /// ring, nothing waiting. Setting a slot that holds a target, to the same
    /// region or another, starts it again. It computes the target's
    /// steering and its score beam's weights over the band, `K` runs of the
    /// superdirective beam's loading rule at order `M`. Refuses a slot not
    /// below [`SidelobeNoiseConfig::targets`] and a region the layout
    /// refuses, changing nothing. Allocates nothing. It takes effect at the
    /// next stretch to start: a stretch under way when it is called is not
    /// scored for that slot.
    pub fn set_target(
        &mut self,
        slot: usize,
        target: Option<&Region>,
    ) -> Result<(), SidelobeNoiseError> {
        if slot >= self.config.targets {
            return Err(SidelobeNoiseError::Slot { slot });
        }
        if let Some(target) = target {
            self.weights
                .place_alone(target)
                .map_err(SidelobeNoiseError::Target)?;
            self.steer(slot);
        }
        let s = &mut self.slots[slot];
        s.target = target.copied();
        s.since = false;
        s.count = 0;
        s.next = 0;
        s.waiting.fill(false);
        s.covariances.fill(Complex::ZERO);
        s.stretches = 0;
        Ok(())
    }

    /// The calibration every score beam and unit steering vector is made
    /// with.
    pub fn calibration(&self) -> &Calibration {
        self.weights.calibration()
    }

    /// Replaces the calibration and remakes, for every slot that holds a
    /// target, its score beam's weights `q` and its unit steering vector `e`
    /// over the band from the target it holds: `K` runs of the
    /// superdirective beam's loading rule at order `M` per target. What each
    /// target has learned is kept: its statistics, its count of stretches,
    /// its ring of scores and what is waiting. Allocates nothing. Refuses,
    /// changing nothing, a calibration of other microphones than the
    /// layout's and one at other grid points than the stage's. It takes
    /// effect by the order of calls, at no stated index: the next stretch
    /// scored is scored with the new beam. The rings keep scores made with
    /// the beam before the call, and until they have turned over the gate's
    /// threshold is drawn from both; a caller whose new calibration moves
    /// the scores calls [`SidelobeNoise::forget_scores`] with it, no stretch
    /// decided between the two.
    pub fn set_calibration(&mut self, calibration: &Calibration) -> Result<(), SidelobeNoiseError> {
        self.weights.set_calibration(calibration)?;
        for slot in 0..self.slots.len() {
            if let Some(target) = self.slots[slot].target {
                self.weights
                    .place_alone(&target)
                    .expect("a target the layout took");
                self.steer(slot);
            }
        }
        Ok(())
    }

    /// Empties every target's ring of scores. Everything else is kept: the
    /// statistics, the count of stretches folded, what is waiting, the
    /// stretch under way and the cursor. From the call a target's gate
    /// passes nothing until [`SidelobeNoiseConfig::warm`] scores have entered
    /// its ring, as after [`SidelobeNoise::set_target`], and then draws its
    /// threshold from scores made since the call; [`Word::Learn`] and
    /// [`Word::Hold`] are unaffected. A stretch under way is scored when it
    /// completes, into the emptied ring. It cannot be refused and allocates
    /// nothing; it takes effect by the order of calls, at no stated index.
    pub fn forget_scores(&mut self) {
        for s in &mut self.slots {
            s.count = 0;
            s.next = 0;
        }
    }

    /// Puts slot `slot`'s score beam's weights `q` and unit steering vector
    /// `e` over the band, for the target placed in the weights.
    fn steer(&mut self, slot: usize) {
        let SidelobeNoiseConfig {
            block,
            first_bin,
            last_bin,
            ..
        } = self.config;
        let mics = self.layout.mics();
        let s = &mut self.slots[slot];
        for (i, k) in (first_bin..=last_bin).enumerate() {
            self.weights.model(k as f64 / (2 * block) as f64);
            let at = i * mics..(i + 1) * mics;
            s.q[at.clone()].copy_from_slice(self.weights.chosen());
            self.weights.unit_steering(&mut s.e[at]);
        }
    }

    /// Lag 0 and context 0, frames of the spectra's stream's clock: a block
    /// is taken when it is handed. A stretch is learned `delay` stretches
    /// after it completes. The statistics never become independent of their
    /// start; what was folded in `u` folds ago weighs `(1 - 1 / memory)^u`.
    pub fn timing(&self) -> Timing {
        Timing { lag: 0, context: 0 }
    }

    /// Takes one block: `spectra` of the layout's microphones, channel `m`
    /// microphone `m`, and `words`, one per target slot, what the caller
    /// knows of that slot's target in this block. The word at an empty slot
    /// is not read.
    ///
    /// Makes the block's window and adds it to the stretch under way. Where
    /// that stretch completes, for every slot that holds a target and has
    /// held it since the stretch began, scores it, decides it and emits one
    /// [`Decision`], in slot order, stamped with the spectra's stream and the
    /// span of the stretch's blocks: at most
    /// [`SidelobeNoiseConfig::targets`] messages a call. Adds the stacked
    /// products of the window made `delay * stretch` windows ago to the
    /// departing stretch where some slot's acceptance of it stands, and
    /// where that stretch completes folds it into every slot whose
    /// acceptance stands.
    ///
    /// The spectra's span is of their stream's clock in one epoch, and starts
    /// where the last one ended unless it is the first since construction or
    /// [`SidelobeNoise::lost`]. Words describe the spectra's block; nothing
    /// can check that they do.
    ///
    /// Refuses, in this order and before anything changes: channels other
    /// than the layout's microphones; a span of other than `block` frames; a
    /// span that does not start where the last ended; words of other than
    /// one per slot; a value that is not finite or whose power `|S|²` is
    /// above `f32::MAX / 64`.
    pub fn process(
        &mut self,
        spectra: Spectra<'_>,
        words: &[Word],
        messages: &mut impl MessageSink<Message<Decision>>,
    ) -> Result<(), SidelobeNoiseError> {
        use SidelobeNoiseError as E;
        let mics = self.layout.mics();
        if spectra.channels() != mics {
            return Err(E::MicCount {
                expected: mics,
                got: spectra.channels(),
            });
        }
        let span = spectra.span();
        let SidelobeNoiseConfig {
            block,
            targets,
            stretch,
            delay,
            ..
        } = self.config;
        if span.len() != block as u64 {
            return Err(E::BlockLength {
                expected: block,
                got: span.len(),
            });
        }
        self.cursor.check(span)?;
        if words.len() != targets {
            return Err(E::WordsLength {
                expected: targets,
                got: words.len(),
            });
        }
        if !(0..mics).all(|c| spectra.channel(c).iter().all(|x| x.norm_sqr() <= MAX_POWER)) {
            return Err(E::OutOfRange);
        }

        let bins = block + 1;
        let kept = self.windows.len() / (mics * bins);
        let t = self.made;
        let at = (t % kept as u64) as usize * mics * bins;
        for m in 0..mics {
            let current = spectra.channel(m);
            let previous = &mut self.previous[m * bins..(m + 1) * bins];
            let out = &mut self.windows[at + m * bins..at + (m + 1) * bins];
            window(previous, current, out);
            previous.copy_from_slice(current);
        }

        let (stretch64, place) = (stretch as u64, (t % stretch as u64) as usize);
        if place == 0 {
            self.start = span.start();
            self.corner.fill(Complex::ZERO);
            for s in &mut self.slots {
                s.since = s.target.is_some();
                s.hold = false;
                s.learn = true;
            }
        }
        for (s, &word) in self.slots.iter_mut().zip(words) {
            if s.since {
                s.hold |= word == Word::Hold;
                s.learn &= word == Word::Learn;
            }
        }
        self.add_corner(at);

        let arriving = t / stretch64;
        let completes = place == stretch - 1;
        let ring = delay + 1;
        if completes {
            let stamp = Span::new(self.start, span.end()).expect("a stretch ends after it starts");
            for j in 0..targets {
                let decision = self.decide(j);
                let s = &mut self.slots[j];
                s.waiting[(arriving % ring as u64) as usize] = decision.is_some_and(|d| d.accepted);
                if let Some(body) = decision {
                    messages.emit(Message {
                        stream: spectra.stream(),
                        span: stamp,
                        body,
                    });
                }
            }
        }

        let lagged = (delay * stretch) as u64;
        if t >= lagged {
            let departing = arriving - delay as u64;
            let index = (departing % ring as u64) as usize;
            // With `delay` 0 the departing stretch is the one under way, not
            // yet decided: it can be accepted only by a slot scoring it.
            let stands = if delay == 0 {
                self.slots.iter().any(|s| s.since)
            } else {
                self.slots
                    .iter()
                    .any(|s| s.target.is_some() && s.waiting[index])
            };
            if place == 0 {
                self.building = stands;
                if stands {
                    self.departing.fill(Complex::ZERO);
                }
            }
            if self.building && stands {
                self.add_stacked(t - lagged);
            }
            if completes && self.building {
                let memory = self.config.memory as f32;
                for s in &mut self.slots {
                    if s.target.is_some() && s.waiting[index] {
                        fold(&mut s.covariances, &self.departing, s.stretches, memory);
                        s.stretches = s.stretches.saturating_add(1);
                    }
                    s.waiting[index] = false;
                }
            }
        }
        self.made += 1;
        self.cursor.advance(span);
        Ok(())
    }

    /// Withdraws, for slot `slot`, the acceptance of every stretch that has
    /// been decided and not yet folded in. It does not touch the stretch
    /// under way. With `delay` 0 nothing waits and it does nothing. Refuses a
    /// slot not below [`SidelobeNoiseConfig::targets`].
    pub fn refuse_waiting(&mut self, slot: usize) -> Result<(), SidelobeNoiseError> {
        let s = self
            .slots
            .get_mut(slot)
            .ok_or(SidelobeNoiseError::Slot { slot })?;
        s.waiting.fill(false);
        Ok(())
    }

    /// The statistics of slot `slot` as they stand, lent; `None` for an
    /// empty slot. A slot that has folded nothing lends zeros with
    /// `stretches` 0. Panics on a slot not below
    /// [`SidelobeNoiseConfig::targets`], as a slice does.
    pub fn learned(&self, slot: usize) -> Option<Stacked<'_>> {
        let s = &self.slots[slot];
        s.target?;
        Some(Stacked {
            block: self.config.block,
            mics: self.layout.mics(),
            taps: self.config.taps,
            covariances: &s.covariances,
            stretches: s.stretches,
        })
    }

    /// States a discontinuity: blocks after the last one consumed that the
    /// stage will not be given, a loss of known length, a break or a new
    /// epoch alike. It takes no index and emits nothing. The stretch under
    /// way, the stretches waiting and the windows kept for them are dropped,
    /// the block before the next is taken as zeros, and the next spectra may
    /// start at any index. Each target's statistics, count and ring of scores
    /// are kept: they are of the room.
    pub fn lost(&mut self) {
        self.cursor.lost();
        self.previous.fill(Complex::ZERO);
        self.windows.fill(Complex::ZERO);
        self.made = 0;
        self.building = false;
        for s in &mut self.slots {
            s.since = false;
            s.waiting.fill(false);
        }
    }

    /// Adds the products of the window at `at` in the kept windows, over the
    /// band, each divided by `stretch`, to the corner.
    fn add_corner(&mut self, at: usize) {
        let SidelobeNoiseConfig {
            block,
            first_bin,
            last_bin,
            stretch,
            ..
        } = self.config;
        let (mics, bins) = (self.layout.mics(), block + 1);
        let size = triangle(mics);
        let scale = 1.0 / stretch as f32;
        let window = &self.windows[at..at + mics * bins];
        for (i, k) in (first_bin..=last_bin).enumerate() {
            for m in 0..mics {
                self.stack[m] = window[m * bins + k];
            }
            products(
                &self.stack[..mics],
                scale,
                &mut self.scaled[..mics],
                &mut self.corner[i * size..(i + 1) * size],
            );
        }
    }

    /// Adds the stacked products of window `u`, each divided by `stretch`,
    /// to the departing stretch's matrix at every bin. A window before the
    /// anchor is zeros.
    fn add_stacked(&mut self, u: u64) {
        let SidelobeNoiseConfig {
            block,
            taps,
            stretch,
            ..
        } = self.config;
        let (mics, bins) = (self.layout.mics(), block + 1);
        let kept = (self.windows.len() / (mics * bins)) as u64;
        let size = triangle(mics * taps);
        let scale = 1.0 / stretch as f32;
        for k in 0..bins {
            for j in 0..taps {
                let entries = &mut self.stack[j * mics..(j + 1) * mics];
                if (j as u64) > u {
                    entries.fill(Complex::ZERO);
                    continue;
                }
                let at = ((u - j as u64) % kept) as usize * mics * bins;
                for (m, x) in entries.iter_mut().enumerate() {
                    *x = self.windows[at + m * bins + k];
                }
            }
            products(
                &self.stack,
                scale,
                &mut self.scaled,
                &mut self.departing[k * size..(k + 1) * size],
            );
        }
    }

    /// Scores and decides the stretch just completed for slot `j`, putting
    /// its score in the ring; `None` where the slot does not hold a target
    /// or has not held it since the stretch began.
    fn decide(&mut self, j: usize) -> Option<Decision> {
        let SidelobeNoiseConfig {
            warm, share, ring, ..
        } = self.config;
        let mics = self.layout.mics();
        let s = &mut self.slots[j];
        if !s.since {
            return None;
        }
        let score = score(&self.corner, &s.q, &s.e, mics);
        if let Some(value) = score {
            s.scores[s.next] = value;
            s.next = (s.next + 1) % ring;
            s.count = (s.count + 1).min(ring);
        }
        let word = if s.hold {
            Word::Hold
        } else if s.learn {
            Word::Learn
        } else {
            Word::Gate
        };
        let accepted = match word {
            Word::Hold => false,
            Word::Learn => true,
            Word::Gate => score.is_some_and(|value| {
                let c = s.count;
                if c < warm {
                    return false;
                }
                let sorted = &mut self.sorted[..c];
                sorted.copy_from_slice(&s.scores[..c]);
                sorted.sort_unstable_by(f32::total_cmp);
                let x = f64::from(share) * (c - 1) as f64;
                let (low, high) = (x.floor() as usize, x.ceil() as usize);
                let (a, b) = (f64::from(sorted[low]), f64::from(sorted[high]));
                f64::from(value) <= a + (x - low as f64) * (b - a)
            }),
        };
        Some(Decision {
            target: j,
            score,
            word,
            accepted,
        })
    }
}

/// Adds `x_a conj(x_b) * scale`, `a <= b`, to `matrix`, the upper triangle
/// of order `x.len()`; `scaled` takes `x * scale`. The diagonal's imaginary
/// parts are left as they were, at zero.
fn products(x: &[Complex], scale: f32, scaled: &mut [Complex], matrix: &mut [Complex]) {
    let order = x.len();
    for (u, &v) in scaled.iter_mut().zip(x) {
        *u = v.scale(scale);
    }
    for a in 0..order {
        let u = scaled[a];
        let row = packed(order, a, a);
        let diagonal = &mut matrix[row];
        diagonal.re += u.re * x[a].re + u.im * x[a].im;
        for b in a + 1..order {
            let entry = &mut matrix[row + b - a];
            *entry = entry.add(u.mul(x[b].conj()));
        }
    }
}

/// Folds `mean` into `covariances`, which has folded `folded` stretches.
fn fold(covariances: &mut [Complex], mean: &[Complex], folded: u32, memory: f32) {
    if folded == 0 {
        covariances.copy_from_slice(mean);
        return;
    }
    for (p, &r) in covariances.iter_mut().zip(mean) {
        *p = Complex::new(p.re + (r.re - p.re) / memory, p.im + (r.im - p.im) / memory);
    }
}

/// `w^H C w` for `C` the upper triangle of order `w.len()` in `corner`.
fn quadratic(corner: &[Complex], w: &[[f64; 2]]) -> f64 {
    let order = w.len();
    let mut sum = 0.0;
    for a in 0..order {
        let row = packed(order, a, a);
        let [ar, ai] = w[a];
        sum += (ar * ar + ai * ai) * f64::from(corner[row].re);
        for b in a + 1..order {
            let c = corner[row + b - a];
            let (cr, ci) = (f64::from(c.re), f64::from(c.im));
            let [br, bi] = w[b];
            // conj(w_a) C_ab w_b, twice its real part for the pair.
            let (xr, xi) = (ar * cr + ai * ci, ar * ci - ai * cr);
            sum += 2.0 * (xr * br - xi * bi);
        }
    }
    sum
}

/// The score of a corner for a target's score beam `q` and unit steering
/// vector `e`, band bin after band bin.
fn score(corner: &[Complex], q: &[[f64; 2]], e: &[[f64; 2]], mics: usize) -> Option<f32> {
    let size = triangle(mics);
    let (mut sum, mut count) = (0.0, 0usize);
    for ((c, q), e) in corner
        .chunks_exact(size)
        .zip(q.chunks_exact(mics))
        .zip(e.chunks_exact(mics))
    {
        let beam = quadratic(c, q);
        let trace: f64 = (0..mics).map(|m| f64::from(c[packed(mics, m, m)].re)).sum();
        let blocked = (trace - quadratic(c, e)) / (mics - 1) as f64;
        if beam > 0.0 && blocked > 0.0 {
            sum += 10.0 * (beam / blocked).log10();
            count += 1;
        }
    }
    (count > 0).then(|| (sum / count as f64) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::Arrival;
    use crate::region::Cone;
    use crate::spectrum::{BlockTransform, BlockTransformConfig};
    use crate::test_signals::{
        DEGREE, LATER, Noise, SCALE, arrivals, arriving_wave, at, common_gain, erred,
        gain_and_delay, identity, mismatch, moving, rms_gain, shaped, source, test_array,
        tested_sidelobe_noise_config as tested, with_noise,
    };
    use brenn_stage::{Planar, StreamKey};
    use std::f64::consts::PI;

    const STREAM: StreamKey = StreamKey(11);
    const BLOCK: usize = 256;
    const FIRST: usize = 10;
    const LAST: usize = 128;
    const MICS: usize = 4;

    type C64 = (f64, f64);

    fn layout() -> Layout {
        test_array().layout(SCALE).unwrap()
    }

    /// A setting small enough to compare whole states: blocks of 32, two
    /// slots, two taps, stretches of two windows.
    fn small() -> SidelobeNoiseConfig {
        SidelobeNoiseConfig {
            block: 32,
            first_bin: 2,
            last_bin: 16,
            targets: 2,
            taps: 2,
            stretch: 2,
            ring: 4,
            warm: 1,
            share: 0.5,
            memory: 2,
            delay: 1,
            min_white_noise_gain: 0.1,
        }
    }

    /// A stage at `config` on `layout`, `targets` in slots from 0.
    fn stage_on(layout: &Layout, config: SidelobeNoiseConfig, targets: &[Region]) -> SidelobeNoise {
        calibrated(layout, &identity(layout.mics()), config, targets)
    }

    /// [`stage_on`] with the microphones as `calibration` states them.
    fn calibrated(
        layout: &Layout,
        calibration: &Calibration,
        config: SidelobeNoiseConfig,
        targets: &[Region],
    ) -> SidelobeNoise {
        let mut stage = SidelobeNoise::new(layout, calibration, config).unwrap();
        for (slot, target) in targets.iter().enumerate() {
            stage.set_target(slot, Some(target)).unwrap();
        }
        stage
    }

    /// A stage at `config` on the line, `targets` in slots from 0.
    fn stage_with(config: SidelobeNoiseConfig, targets: &[Region]) -> SidelobeNoise {
        stage_on(&layout(), config, targets)
    }

    /// `values` as the spectra of `len` frames of [`STREAM`] from `start`.
    fn spectra_at(start: u64, len: u64, values: &[Complex]) -> Spectra<'_> {
        let span = Span::from_len(start, len).unwrap();
        Spectra::new(STREAM, span, values.len() / (len as usize + 1), values).unwrap()
    }

    /// `values` as the spectra of block `l` of [`STREAM`] for a stage's
    /// block.
    fn spectra<'a>(stage: &SidelobeNoise, l: usize, values: &'a [Complex]) -> Spectra<'a> {
        let block = stage.config.block as u64;
        spectra_at(l as u64 * block, block, values)
    }

    /// Hands `values` to `stage` as block `l` of [`STREAM`] with `words`;
    /// the messages it emitted.
    fn take(
        stage: &mut SidelobeNoise,
        l: usize,
        values: &[Complex],
        words: &[Word],
    ) -> Vec<Message<Decision>> {
        let spectra = spectra(stage, l, values);
        let mut said = Vec::new();
        stage
            .process(spectra, words, &mut |m: Message<Decision>| said.push(m))
            .unwrap();
        said
    }

    /// Hands `blocks` to `stage` from block `from` on, `word` for every
    /// slot; every message emitted.
    fn run(
        stage: &mut SidelobeNoise,
        from: usize,
        blocks: &[Vec<Complex>],
        word: Word,
    ) -> Vec<Message<Decision>> {
        let words = vec![word; stage.config.targets];
        let mut said = Vec::new();
        for (l, values) in blocks.iter().enumerate() {
            said.extend(take(stage, from + l, values, &words));
        }
        said
    }

    fn bodies(said: &[Message<Decision>]) -> Vec<Decision> {
        said.iter().map(|m| m.body).collect()
    }

    /// Independent values in every microphone and bin of a block of `block`
    /// frames, each part uniform in `[-1, 1)`.
    fn noisy(block: usize, seed: u64) -> Vec<Complex> {
        let mut noise = Noise(seed);
        (0..MICS * (block + 1))
            .map(|_| Complex::new(noise.next(), noise.next()))
            .collect()
    }

    /// The spectra of one source alone at `region` on the line, blocks of
    /// `block`: bin `k` of microphone `m` is `level S[k] g_m exp(i omega_k
    /// a_m)`, `S[k]` of unit magnitude and a phase from `seed`.
    fn lone(block: usize, region: &Region, level: f64, seed: u64) -> Vec<Complex> {
        let arrivals = arrivals(&layout(), region);
        let mut noise = Noise(seed);
        let phases: Vec<f64> = (0..=block).map(|_| PI * f64::from(noise.next())).collect();
        arrivals
            .iter()
            .flat_map(|a| {
                phases.iter().enumerate().map(move |(k, phase)| {
                    let turn = phase + PI * k as f64 / block as f64 * a.advance;
                    let size = level * a.gain;
                    Complex::new((size * turn.cos()) as f32, (size * turn.sin()) as f32)
                })
            })
            .collect()
    }

    fn plus(a: &[Complex], b: &[Complex]) -> Vec<Complex> {
        a.iter().zip(b).map(|(x, y)| x.add(*y)).collect()
    }

    /// The block spectra of `mics` by a block transform from frame 0.
    fn spectra_of(mics: &[Vec<f32>], block: usize) -> Vec<Vec<Complex>> {
        let views: Vec<&[f32]> = mics.iter().map(Vec::as_slice).collect();
        let frames = Planar::new(STREAM, 0, &views).unwrap();
        let mut transform = BlockTransform::new(BlockTransformConfig {
            channels: mics.len(),
            block,
        })
        .unwrap();
        let mut out = Vec::new();
        let len = mics[0].len() as u64;
        transform
            .process(&frames, Span::new(0, len).unwrap(), &mut |s: Spectra<
                '_,
            >| {
                out.push(
                    (0..s.channels())
                        .flat_map(|c| s.channel(c).iter().copied())
                        .collect(),
                );
            })
            .unwrap();
        out
    }

    fn conj((re, im): C64) -> C64 {
        (re, -im)
    }

    /// The windows of `blocks`, each `MICS` channels of `bins` bins, by
    /// their formula in `f64`: window `t` of blocks `t - 1` and `t`, the
    /// block before the first zeros; microphone `m`, bin `k` at `m bins + k`.
    fn reference_windows(blocks: &[Vec<Complex>], bins: usize) -> Vec<Vec<C64>> {
        let zeros = vec![Complex::ZERO; blocks[0].len()];
        (0..blocks.len())
            .map(|t| {
                let previous = if t == 0 { &zeros } else { &blocks[t - 1] };
                let current = &blocks[t];
                let mut out = vec![(0.0, 0.0); current.len()];
                for m in 0..current.len() / bins {
                    let r = |k: usize| -> C64 {
                        let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                        let (c, p) = (current[m * bins + k], previous[m * bins + k]);
                        (
                            f64::from(c.re) + sign * f64::from(p.re),
                            f64::from(c.im) + sign * f64::from(p.im),
                        )
                    };
                    for k in 0..bins {
                        let below = if k == 0 { conj(r(1)) } else { r(k - 1) };
                        let above = if k == bins - 1 {
                            conj(r(bins - 2))
                        } else {
                            r(k + 1)
                        };
                        let x = r(k);
                        out[m * bins + k] = (
                            x.0 / 2.0 - (below.0 + above.0) / 4.0,
                            x.1 / 2.0 - (below.1 + above.1) / 4.0,
                        );
                    }
                }
                out
            })
            .collect()
    }

    /// The mean of `x x^H` over windows `from..from + stretch` of `windows`,
    /// stacked over `taps`, as upper triangles bin after bin, in `f64`. A
    /// window before the first is zeros.
    fn reference_mean(
        windows: &[Vec<C64>],
        from: usize,
        stretch: usize,
        taps: usize,
        bins: usize,
    ) -> Vec<C64> {
        let mics = windows[0].len() / bins;
        let order = mics * taps;
        let size = triangle(order);
        let mut out = vec![(0.0, 0.0); bins * size];
        let mut x = vec![(0.0, 0.0); order];
        for t in from..from + stretch {
            for k in 0..bins {
                for j in 0..taps {
                    for m in 0..mics {
                        x[j * mics + m] = if j <= t {
                            windows[t - j][m * bins + k]
                        } else {
                            (0.0, 0.0)
                        };
                    }
                }
                for a in 0..order {
                    for b in a..order {
                        let (p, q) = (x[a], x[b]);
                        let entry = &mut out[k * size + packed(order, a, b)];
                        entry.0 += (p.0 * q.0 + p.1 * q.1) / stretch as f64;
                        entry.1 += (p.1 * q.0 - p.0 * q.1) / stretch as f64;
                    }
                }
            }
        }
        out
    }

    /// Folds `mean` into `phi` as the recursion does, in `f64`.
    fn reference_fold(phi: &mut [C64], mean: &[C64], folded: u32, memory: f64) {
        for (p, r) in phi.iter_mut().zip(mean) {
            if folded == 0 {
                *p = *r;
            } else {
                p.0 += (r.0 - p.0) / memory;
                p.1 += (r.1 - p.1) / memory;
            }
        }
    }

    /// Asserts that `got`, upper triangles of order `order` bin after bin,
    /// is `want` within `1e-4` of each bin's size, its greatest diagonal
    /// entry.
    fn assert_near(got: &[Complex], want: &[C64], order: usize, what: &str) {
        let size = triangle(order);
        assert_eq!(got.len(), want.len(), "{what}");
        for (k, (g, w)) in got
            .chunks_exact(size)
            .zip(want.chunks_exact(size))
            .enumerate()
        {
            let scale = (0..order)
                .map(|a| w[packed(order, a, a)].0)
                .fold(0.0, f64::max);
            for (i, (g, w)) in g.iter().zip(w).enumerate() {
                let error = (f64::from(g.re) - w.0).hypot(f64::from(g.im) - w.1);
                assert!(
                    error <= 1e-4 * scale,
                    "{what}, bin {k}, entry {i}: {g:?} {w:?}"
                );
            }
        }
    }

    fn complex_bits(xs: &[Complex], out: &mut Vec<u64>) {
        out.extend(
            xs.iter()
                .map(|x| (u64::from(x.re.to_bits()) << 32) | u64::from(x.im.to_bits())),
        );
    }

    /// Everything the stage holds, as text for its cursor and targets and
    /// bits for the rest.
    fn state(stage: &SidelobeNoise) -> (String, Vec<u64>) {
        let mut bits = vec![stage.made, stage.start, u64::from(stage.building)];
        complex_bits(&stage.previous, &mut bits);
        complex_bits(&stage.windows, &mut bits);
        complex_bits(&stage.corner, &mut bits);
        complex_bits(&stage.departing, &mut bits);
        let mut text = format!("{:?}", stage.cursor);
        for s in &stage.slots {
            text += &format!("{:?}", s.target);
            bits.extend([s.since, s.hold, s.learn].map(u64::from));
            bits.extend([s.count, s.next].map(|n| n as u64));
            bits.push(u64::from(s.stretches));
            bits.extend(s.waiting.iter().map(|&w| u64::from(w)));
            bits.extend(s.scores.iter().map(|x| u64::from(x.to_bits())));
            bits.extend(s.q.iter().chain(&s.e).flat_map(|w| w.map(f64::to_bits)));
            complex_bits(&s.covariances, &mut bits);
        }
        (text, bits)
    }

    fn learned_bits(stage: &SidelobeNoise, slot: usize) -> (Vec<u64>, u32) {
        let learned = stage.learned(slot).unwrap();
        let mut bits = Vec::new();
        complex_bits(learned.covariances, &mut bits);
        (bits, learned.stretches())
    }

    /// The mean score of the stretches of `mics` through a stage at the
    /// tested setting on `layout` with a target at `target`.
    fn mean_score(layout: &Layout, target: &Region, mics: &[Vec<f32>]) -> f64 {
        let mut stage = stage_on(layout, tested(), &[*target]);
        let said = run(&mut stage, 0, &spectra_of(mics, BLOCK), Word::Gate);
        let scores: Vec<f64> = said
            .iter()
            .map(|m| f64::from(m.body.score.unwrap()))
            .collect();
        assert!(!scores.is_empty());
        scores.iter().sum::<f64>() / scores.len() as f64
    }

    #[test]
    fn a_stretch_is_the_mean_of_its_windows_stacked_products() {
        let config = SidelobeNoiseConfig {
            memory: 1,
            delay: 0,
            ..tested()
        };
        let mut stage = stage_with(config, &[at(98.0)]);
        let blocks: Vec<Vec<Complex>> = (0..16).map(|l| noisy(BLOCK, 40 + l)).collect();
        let said = run(&mut stage, 0, &blocks, Word::Learn);
        assert_eq!(said.len(), 1);
        let windows = reference_windows(&blocks, BLOCK + 1);
        let learned = stage.learned(0).unwrap();
        assert_eq!(learned.stretches(), 1);
        let want = reference_mean(&windows, 0, 16, 5, BLOCK + 1);
        assert_near(learned.covariances, &want, MICS * 5, "the stretch");
        let corner = reference_mean(&windows, 0, 16, 1, BLOCK + 1);
        let size = triangle(MICS);
        assert_near(
            &stage.corner,
            &corner[FIRST * size..(LAST + 1) * size],
            MICS,
            "the corner",
        );
    }

    #[test]
    fn folds_follow_the_recursion_and_are_counted() {
        let config = SidelobeNoiseConfig {
            stretch: 2,
            delay: 0,
            ..tested()
        };
        let mut stage = stage_with(config, &[at(98.0)]);
        let blocks: Vec<Vec<Complex>> = (0..6).map(|l| noisy(BLOCK, 70 + l)).collect();
        let windows = reference_windows(&blocks, BLOCK + 1);
        let mut phi = vec![(0.0, 0.0); (BLOCK + 1) * triangle(MICS * 5)];
        for (l, values) in blocks.iter().enumerate() {
            take(&mut stage, l, values, &[Word::Learn]);
            let i = l / 2;
            let learned = stage.learned(0).unwrap();
            if l % 2 == 0 {
                assert_eq!(learned.stretches(), i as u32, "block {l}");
                continue;
            }
            let mean = reference_mean(&windows, 2 * i, 2, 5, BLOCK + 1);
            reference_fold(&mut phi, &mean, i as u32, 4.0);
            assert_eq!(learned.stretches(), i as u32 + 1);
            assert_near(learned.covariances, &phi, MICS * 5, &format!("fold {i}"));
        }
    }

    #[test]
    fn a_source_at_the_target_scores_far_above_one_elsewhere() {
        let layout = layout();
        let len = 1 << 15;
        let here = with_noise(
            &source(&layout, &at(98.0), (0.0, 0.5), len, 1.0, 1),
            1e-3,
            7,
        );
        let there = with_noise(
            &source(&layout, &at(30.0), (0.0, 0.5), len, 1.0, 1),
            1e-3,
            7,
        );
        let (high, low) = (
            mean_score(&layout, &at(98.0), &here),
            mean_score(&layout, &at(98.0), &there),
        );
        assert!(high - low >= 20.0, "{high} against {low}");
    }

    #[test]
    fn the_score_is_its_formula() {
        let config = SidelobeNoiseConfig {
            taps: 1,
            ..tested()
        };
        let target = at(98.0);
        let mut stage = stage_with(config, &[target]);
        let bins = BLOCK + 1;
        let k0 = 40;
        let mut noise = Noise(3);
        let blocks: Vec<Vec<Complex>> = (0..16)
            .map(|_| {
                let mut values = vec![Complex::ZERO; MICS * bins];
                for m in 0..MICS {
                    values[m * bins + k0] = Complex::new(noise.next(), noise.next());
                }
                values
            })
            .collect();
        let said = run(&mut stage, 0, &blocks, Word::Gate);
        let got = f64::from(said[0].body.score.unwrap());

        let mean = reference_mean(&reference_windows(&blocks, bins), 0, 16, 1, bins);
        let size = triangle(MICS);
        let mut weights = Weights::new(&layout(), &identity(MICS), 0.1, 0).unwrap();
        weights.place(&target, &[], 0.0).unwrap();
        let (mut sum, mut count) = (0.0, 0);
        for k in FIRST..=LAST {
            weights.model(k as f64 / (2 * BLOCK) as f64);
            let q = weights.chosen().to_vec();
            let d = weights.steering_vector();
            let norm = d.iter().map(|[r, i]| r * r + i * i).sum::<f64>().sqrt();
            let e: Vec<[f64; 2]> = d.iter().map(|[r, i]| [r / norm, i / norm]).collect();
            let c = |a: usize, b: usize| -> C64 {
                if a <= b {
                    mean[k * size + packed(MICS, a, b)]
                } else {
                    conj(mean[k * size + packed(MICS, b, a)])
                }
            };
            let quadratic = |w: &[[f64; 2]]| -> f64 {
                let mut total = 0.0;
                for a in 0..MICS {
                    for b in 0..MICS {
                        let (cr, ci) = c(a, b);
                        let [ar, ai] = w[a];
                        let [br, bi] = w[b];
                        // Re( conj(w_a) C_ab w_b )
                        let (xr, xi) = (ar * cr + ai * ci, ar * ci - ai * cr);
                        total += xr * br - xi * bi;
                    }
                }
                total
            };
            let beam = quadratic(&q);
            let trace: f64 = (0..MICS).map(|m| c(m, m).0).sum();
            let blocked = (trace - quadratic(&e)) / (MICS - 1) as f64;
            if beam > 0.0 && blocked > 0.0 {
                sum += 10.0 * (beam / blocked).log10();
                count += 1;
            }
        }
        assert_eq!(count, 3, "bins {} to {} hold sound", k0 - 1, k0 + 1);
        let want = sum / count as f64;
        assert!((got - want).abs() <= 0.01, "{got} against {want}");
    }

    #[test]
    fn a_stretch_of_zeros_has_no_score_and_passes_no_gate() {
        let config = SidelobeNoiseConfig {
            taps: 1,
            stretch: 2,
            warm: 1,
            share: 1.0,
            delay: 0,
            ..tested()
        };
        let mut stage = stage_with(config, &[at(98.0)]);
        let zeros = vec![Complex::ZERO; MICS * (BLOCK + 1)];
        let said = bodies(&run(
            &mut stage,
            0,
            &[zeros.clone(), zeros.clone()],
            Word::Gate,
        ));
        assert_eq!(said.len(), 1);
        assert_eq!((said[0].score, said[0].accepted), (None, false));
        assert_eq!(stage.slots[0].count, 0);
        let noisy = [noisy(BLOCK, 1), noisy(BLOCK, 2)];
        let said = bodies(&run(&mut stage, 2, &noisy, Word::Gate));
        assert!(said[0].score.is_some() && said[0].accepted);
        assert_eq!(stage.slots[0].count, 1);
        stage.lost();
        let said = bodies(&run(&mut stage, 9, &[zeros.clone(), zeros], Word::Gate));
        assert_eq!((said[0].score, said[0].accepted), (None, false));
        assert_eq!(stage.slots[0].count, 1);
        assert_eq!(stage.learned(0).unwrap().stretches(), 1);
    }

    /// Whether the gate passes `score` against `ring`, the scores held
    /// newest last, by its definition.
    fn passes(score: f32, ring: &[f32], warm: usize, share: f32) -> bool {
        let c = ring.len();
        if c < warm {
            return false;
        }
        let mut sorted = ring.to_vec();
        sorted.sort_by(f32::total_cmp);
        let x = f64::from(share) * (c - 1) as f64;
        let (low, high) = (x.floor() as usize, x.ceil() as usize);
        let (a, b) = (f64::from(sorted[low]), f64::from(sorted[high]));
        f64::from(score) <= a + (x - x.floor()) * (b - a)
    }

    #[test]
    fn the_gate_passes_scores_at_or_under_the_rings_quantile() {
        let (ring, warm) = (5, 3);
        for share in [0.5, 0.3, 1.0] {
            let config = SidelobeNoiseConfig {
                taps: 1,
                stretch: 1,
                ring,
                warm,
                share,
                delay: 0,
                ..tested()
            };
            let mut stage = stage_with(config, &[at(98.0)]);
            let mut levels = Noise(17);
            let mut held: Vec<f32> = Vec::new();
            let mut forgot = false;
            for l in 0..60 {
                let level = 2.0 * (f64::from(levels.next()) + 1.0);
                let values = plus(
                    &lone(BLOCK, &at(98.0), level, 300 + l),
                    &noisy(BLOCK, 900 + l),
                );
                let said = bodies(&take(&mut stage, l as usize, &values, &[Word::Gate]));
                let score = said[0].score.unwrap();
                held.push(score);
                let window = &held[held.len().saturating_sub(ring)..];
                let want = passes(score, window, warm, share);
                assert_eq!(said[0].accepted, want, "share {share}, stretch {l}");
                if held.len() < warm {
                    assert!(!said[0].accepted);
                }
                if share == 1.0 && held.len() >= warm {
                    assert!(said[0].accepted);
                }
                let longer = &held[held.len().saturating_sub(ring + 1)..];
                forgot |= passes(score, longer, warm, share) != want;
            }
            if share != 1.0 {
                assert!(
                    forgot,
                    "share {share}: no decision turned on a forgotten score"
                );
            }
        }
    }

    #[test]
    fn words_refuse_accept_or_leave_it_to_the_gate() {
        use Word::{Gate, Hold, Learn};
        let config = SidelobeNoiseConfig {
            targets: 2,
            taps: 1,
            stretch: 2,
            ring: 8,
            warm: 3,
            delay: 0,
            ..tested()
        };
        let mut stage = stage_with(config, &[at(98.0), at(98.0)]);
        let loud = |l: u64| plus(&lone(BLOCK, &at(98.0), 4.0, l), &noisy(BLOCK, 500 + l));
        let quiet = |l: u64| noisy(BLOCK, 700 + l);
        let mut l = 0;
        let mut stretch =
            |stage: &mut SidelobeNoise, values: [Vec<Complex>; 2], words: [[Word; 2]; 2]| {
                let mut said = Vec::new();
                for (v, w) in values.iter().zip(words) {
                    said.extend(bodies(&take(stage, l, v, &w)));
                    l += 1;
                }
                said
            };

        // Before warm: every block Learn accepts; Learn and Gate is the gate's.
        let said = stretch(
            &mut stage,
            [loud(0), loud(1)],
            [[Learn, Learn], [Learn, Gate]],
        );
        assert_eq!((said[0].word, said[0].accepted), (Learn, true));
        assert_eq!((said[1].word, said[1].accepted), (Gate, false));
        // One block Hold refuses; the words are per slot.
        let said = stretch(
            &mut stage,
            [loud(2), loud(3)],
            [[Hold, Learn], [Gate, Learn]],
        );
        assert_eq!((said[0].word, said[0].accepted), (Hold, false));
        assert_eq!((said[1].word, said[1].accepted), (Learn, true));
        assert!(stage.slots.iter().all(|s| s.count == 2));
        let third = stretch(&mut stage, [loud(4), loud(5)], [[Gate, Gate], [Gate, Gate]]);
        // Warm, and a stretch whose score is the lowest yet: Hold still refuses.
        let said = stretch(
            &mut stage,
            [quiet(6), quiet(7)],
            [[Gate, Gate], [Hold, Gate]],
        );
        let lowest = stage.slots[0].scores[..4]
            .iter()
            .copied()
            .fold(f32::MAX, f32::min);
        assert_eq!(said[0].score, Some(lowest));
        assert_eq!((said[0].word, said[0].accepted), (Hold, false));
        assert_eq!((said[1].word, said[1].accepted), (Gate, true));
        assert!(stage.slots.iter().all(|s| s.count == 4));
        // With no delay, every acceptance is folded at once.
        let gate = u32::from(third[0].accepted);
        assert_eq!(third[0].accepted, third[1].accepted);
        assert_eq!(stage.learned(0).unwrap().stretches(), 1 + gate);
        assert_eq!(stage.learned(1).unwrap().stretches(), 2 + gate);

        // The word at an empty slot changes nothing.
        let mut one = stage_with(config, &[at(98.0)]);
        let mut other = stage_with(config, &[at(98.0)]);
        for l in 0..8u64 {
            let values = loud(l);
            let words = [[Gate, Hold], [Gate, Learn], [Learn, Gate], [Hold, Learn]];
            let w = words[l as usize % 4];
            let a = bodies(&take(&mut one, l as usize, &values, &w));
            let b = bodies(&take(&mut other, l as usize, &values, &[w[0], Gate]));
            assert_eq!(a, b);
        }
        assert_eq!(learned_bits(&one, 0), learned_bits(&other, 0));
        assert!(one.learned(1).is_none());
    }

    #[test]
    fn an_accepted_stretch_waits_its_delay_and_can_be_refused_meanwhile() {
        let config = SidelobeNoiseConfig {
            targets: 2,
            taps: 2,
            stretch: 2,
            memory: 1,
            delay: 2,
            ..tested()
        };
        let mut stage = stage_with(config, &[at(98.0), at(98.0)]);
        let blocks: Vec<Vec<Complex>> = (0..18).map(|l| noisy(BLOCK, 20 + l)).collect();
        let windows = reference_windows(&blocks, BLOCK + 1);
        let words = [Word::Learn; 2];
        let mut folded = [0u32; 2];
        let mut last = [None::<usize>; 2];
        for (l, values) in blocks.iter().enumerate() {
            if l == 12 {
                // Stretches 4 and 5 are decided and waiting.
                stage.refuse_waiting(0).unwrap();
            }
            take(&mut stage, l, values, &words);
            if l % 2 == 1 && l / 2 >= 2 {
                let departing = l / 2 - 2;
                for slot in 0..2 {
                    if !(slot == 0 && (4..=5).contains(&departing)) {
                        folded[slot] += 1;
                        last[slot] = Some(departing);
                    }
                }
            }
            for slot in 0..2 {
                let learned = stage.learned(slot).unwrap();
                assert_eq!(learned.stretches(), folded[slot], "block {l}, slot {slot}");
                if let Some(i) = last[slot] {
                    let want = reference_mean(&windows, 2 * i, 2, 2, BLOCK + 1);
                    assert_near(learned.covariances, &want, MICS * 2, &format!("block {l}"));
                }
            }
        }
        assert_eq!(folded, [5, 7]);

        let config = SidelobeNoiseConfig { delay: 0, ..config };
        let mut stage = stage_with(config, &[at(98.0)]);
        for (l, values) in blocks.iter().take(6).enumerate() {
            take(&mut stage, l, values, &words);
            if l % 2 == 1 {
                let i = l / 2;
                let before = learned_bits(&stage, 0);
                assert_eq!(before.1, i as u32 + 1);
                let want = reference_mean(&windows, 2 * i, 2, 2, BLOCK + 1);
                assert_near(
                    stage.learned(0).unwrap().covariances,
                    &want,
                    MICS * 2,
                    "delay 0",
                );
                stage.refuse_waiting(0).unwrap();
                assert_eq!(learned_bits(&stage, 0), before);
            }
        }
    }

    #[test]
    fn with_delay_zero_no_stretch_is_built_that_no_slot_scores() {
        let config = SidelobeNoiseConfig {
            delay: 0,
            ..small()
        };
        let mut stage = stage_with(config, &[]);
        let words = [Word::Learn; 2];
        let blocks: Vec<_> = (0..8).map(|l| noisy(32, 100 + l)).collect();
        for (l, values) in blocks.iter().take(4).enumerate() {
            take(&mut stage, l, values, &words);
            assert!(!stage.building, "block {l}");
            assert!(stage.departing.iter().all(|&x| x == Complex::ZERO));
        }
        // A target set at a stretch's second window is not scored on it, and
        // its windows are not built.
        take(&mut stage, 4, &blocks[4], &words);
        stage.set_target(0, Some(&at(98.0))).unwrap();
        take(&mut stage, 5, &blocks[5], &words);
        assert!(!stage.building);
        assert!(stage.departing.iter().all(|&x| x == Complex::ZERO));
        assert_eq!(stage.learned(0).unwrap().stretches(), 0);
        // The next stretch is scored, built and folded.
        take(&mut stage, 6, &blocks[6], &words);
        assert!(stage.building);
        assert!(stage.departing.iter().any(|&x| x != Complex::ZERO));
        take(&mut stage, 7, &blocks[7], &words);
        assert_eq!(stage.learned(0).unwrap().stretches(), 1);
    }

    fn add(to: &mut [Vec<f32>], from: &[Vec<f32>]) {
        for (a, b) in to.iter_mut().zip(from) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
    }

    #[test]
    fn the_gate_holds_out_a_source_at_the_target() {
        let layout = layout();
        let len = 1 << 18;
        let on = |t: usize| (t / 16000) % 2 == 1;
        let mut mics: Vec<Vec<f32>> = source(&layout, &at(98.0), (0.0, 0.5), len, 1.0, 1)
            .into_iter()
            .map(|c| {
                c.iter()
                    .enumerate()
                    .map(|(t, &x)| if on(t) { x } else { 0.0 })
                    .collect()
            })
            .collect();
        add(
            &mut mics,
            &source(&layout, &at(30.0), (0.0, 0.5), len, 1.0, 2),
        );
        for (angle, late, gain) in LATER {
            let later: Vec<Arrival> = arrivals(&layout, &at(angle))
                .iter()
                .map(|a| Arrival {
                    advance: a.advance - late,
                    gain: a.gain,
                })
                .collect();
            add(
                &mut mics,
                &arriving_wave(&later, (0.0, 0.5), len, gain * gain, 2).mics,
            );
        }
        let mics = with_noise(&mics, 1e-3, 7);
        let mut stage = stage_with(tested(), &[at(98.0)]);
        let said = run(&mut stage, 0, &spectra_of(&mics, BLOCK), Word::Gate);
        let (mut inside, mut outside) = ((0, 0), (0, 0));
        for (i, m) in said.iter().enumerate() {
            let (first, last) = (m.span.start() as usize, m.span.end() as usize - 1);
            if first / 16000 != last / 16000 {
                continue;
            }
            let tally = if on(first) {
                &mut inside
            } else if i + 1 >= 8 {
                &mut outside
            } else {
                continue;
            };
            tally.0 += usize::from(m.body.accepted);
            tally.1 += 1;
        }
        assert!(inside.1 >= 16 && outside.1 >= 16, "{inside:?} {outside:?}");
        let share = |(a, n): (usize, usize)| a as f64 / n as f64;
        assert!(share(inside) <= 0.1, "with the source: {inside:?}");
        assert!(share(outside) >= 0.6, "without it: {outside:?}");
    }

    #[test]
    fn set_target_starts_a_slot_again_or_empties_it() {
        let mut stage = stage_with(small(), &[at(98.0), at(30.0)]);
        let blocks: Vec<Vec<Complex>> = (0..9).map(|l| noisy(32, 60 + l)).collect();
        run(&mut stage, 0, &blocks, Word::Learn);
        assert!(stage.slots[0].stretches > 0 && stage.slots[0].count > 0);
        assert!(stage.slots[0].waiting.iter().any(|&w| w));

        let before = state(&stage);
        assert_eq!(
            stage.set_target(2, Some(&at(60.0))),
            Err(SidelobeNoiseError::Slot { slot: 2 })
        );
        let ray = Region::from(Cone::new([1.0, 1.0, 0.0], [1.0, 1.0, 0.0], 0.0, 0.0).unwrap());
        assert_eq!(
            stage.set_target(0, Some(&ray)),
            Err(SidelobeNoiseError::Target(ArrivalError::NotOnePlace))
        );
        assert_eq!(state(&stage), before);

        let other = format!("{:?}", stage.slots[1]);
        stage.set_target(0, Some(&at(60.0))).unwrap();
        let s = &stage.slots[0];
        assert_eq!((s.stretches, s.count), (0, 0));
        assert!(s.waiting.iter().all(|&w| !w));
        let learned = stage.learned(0).unwrap();
        assert_eq!(learned.stretches(), 0);
        assert!(learned.covariances.iter().all(|&x| x == Complex::ZERO));
        assert_eq!(stage.target(0), Some(at(60.0)));
        assert_eq!(format!("{:?}", stage.slots[1]), other);

        stage.set_target(1, None).unwrap();
        assert_eq!(stage.target(1), None);
        assert!(stage.learned(1).is_none());

        // Block 9 ends the stretch under way when slot 0 was set: it is
        // not scored for slot 0. Slot 1 is set within the next.
        let said = bodies(&take(&mut stage, 9, &noisy(32, 1), &[Word::Gate; 2]));
        assert!(said.is_empty());
        let said = bodies(&run(&mut stage, 10, &blocks[..1], Word::Gate));
        assert!(said.is_empty());
        stage.set_target(1, Some(&at(30.0))).unwrap();
        let said = bodies(&run(&mut stage, 11, &blocks[1..2], Word::Gate));
        assert_eq!(said.iter().map(|d| d.target).collect::<Vec<_>>(), [0]);
        let said = bodies(&run(&mut stage, 12, &blocks[2..4], Word::Gate));
        assert_eq!(said.iter().map(|d| d.target).collect::<Vec<_>>(), [0, 1]);
    }

    #[test]
    fn a_completed_stretch_emits_one_decision_per_target_in_slot_order() {
        let config = SidelobeNoiseConfig {
            targets: 3,
            stretch: 4,
            ..small()
        };
        let mut stage = stage_with(config, &[at(98.0)]);
        stage.set_target(2, Some(&at(30.0))).unwrap();
        for l in 0..12 {
            let said = take(&mut stage, l, &noisy(32, 80 + l as u64), &[Word::Gate; 3]);
            if l % 4 != 3 {
                assert!(said.is_empty(), "block {l}");
                continue;
            }
            let span = Span::new(32 * (l as u64 - 3), 32 * (l as u64 + 1)).unwrap();
            assert_eq!(
                said.iter()
                    .map(|m| (m.stream, m.span, m.body.target))
                    .collect::<Vec<_>>(),
                [(STREAM, span, 0), (STREAM, span, 2)]
            );
        }
    }

    #[test]
    fn values_at_the_greatest_power_accepted_keep_everything_finite() {
        let mut c = MAX_POWER.sqrt();
        while c * c > MAX_POWER {
            c = c.next_down();
        }
        while c.next_up() * c.next_up() <= MAX_POWER {
            c = c.next_up();
        }
        let refused = c.next_up();
        assert!(refused * refused > MAX_POWER);
        let bins = BLOCK + 1;
        // Block t's bin k is (-1)^(t k) c: consecutive blocks add in each
        // window, which then holds twice c.
        let value = |t: usize| -> Vec<Complex> {
            (0..MICS * bins)
                .map(|i| {
                    let k = i % bins;
                    Complex::new(if (t * k).is_multiple_of(2) { c } else { -c }, 0.0)
                })
                .collect()
        };
        let finite = |stage: &SidelobeNoise| {
            stage
                .learned(0)
                .unwrap()
                .covariances
                .iter()
                .all(|x| x.is_finite())
        };
        for memory in [1, 4] {
            for stretch in [16, 1024] {
                let config = SidelobeNoiseConfig {
                    memory,
                    stretch,
                    delay: 0,
                    ..tested()
                };
                let mut stage = stage_with(config, &[at(98.0)]);
                for t in 0..3 * stretch {
                    for m in take(&mut stage, t, &value(t), &[Word::Learn]) {
                        assert!(m.body.score.is_none_or(f32::is_finite));
                    }
                }
                assert_eq!(stage.learned(0).unwrap().stretches(), 3);
                assert!(finite(&stage), "memory {memory}, stretch {stretch}");

                let mut values = value(3 * stretch);
                values[bins + 7] = Complex::new(refused, 0.0);
                let before = state(&stage);
                let spectra = spectra(&stage, 3 * stretch, &values);
                assert_eq!(
                    stage.process(spectra, &[Word::Learn], &mut |_: Message<Decision>| {}),
                    Err(SidelobeNoiseError::OutOfRange)
                );
                assert_eq!(state(&stage), before);
            }
        }
    }

    #[test]
    fn process_refuses_in_order_and_changes_nothing() {
        use SidelobeNoiseError as E;
        let mut stage = stage_with(small(), &[at(98.0), at(30.0)]);
        take(&mut stage, 0, &noisy(32, 1), &[Word::Gate; 2]);
        let before = state(&stage);
        let mut ignore = |_: Message<Decision>| {};
        let good = noisy(32, 2);
        let mut bad = good.clone();
        bad[40] = Complex::new(f32::NAN, 0.0);
        let mut infinite = good.clone();
        infinite[41] = Complex::new(0.0, f32::INFINITY);
        // Each call breaks every rule from the one it is refused for on.
        let three = vec![Complex::new(f32::NAN, 0.0); 3 * 32];
        let short = vec![Complex::new(f32::NAN, 0.0); 4 * 32];
        let calls: [(Spectra<'_>, &[Word]); 5] = [
            (spectra_at(100, 31, &three), &[Word::Gate]),
            (spectra_at(100, 31, &short), &[Word::Gate]),
            (spectra_at(100, 32, &bad), &[Word::Gate]),
            (spectra_at(32, 32, &bad), &[Word::Gate]),
            (spectra_at(32, 32, &infinite), &[Word::Gate; 2]),
        ];
        let mut got = Vec::new();
        for (spectra, words) in calls {
            got.push(stage.process(spectra, words, &mut ignore).unwrap_err());
            assert_eq!(state(&stage), before);
        }
        assert_eq!(
            got[0],
            E::MicCount {
                expected: 4,
                got: 3
            }
        );
        assert_eq!(
            got[1],
            E::BlockLength {
                expected: 32,
                got: 31
            }
        );
        assert!(matches!(got[2], E::Span(_)), "{:?}", got[2]);
        assert_eq!(
            got[3],
            E::WordsLength {
                expected: 2,
                got: 1
            }
        );
        assert_eq!(got[4], E::OutOfRange);
        assert_eq!(
            stage.process(spectra_at(32, 32, &bad), &[Word::Gate; 2], &mut ignore),
            Err(E::OutOfRange)
        );
        stage
            .process(spectra_at(32, 32, &good), &[Word::Gate; 2], &mut ignore)
            .unwrap();
    }

    #[test]
    fn lost_drops_what_waits_and_keeps_what_was_learned() {
        let mut stage = stage_with(small(), &[at(98.0), at(30.0)]);
        let blocks: Vec<Vec<Complex>> = (0..20).map(|l| noisy(32, 120 + l)).collect();
        // Nine blocks: four stretches complete and one is under way.
        run(&mut stage, 0, &blocks[..9], Word::Learn);
        assert!(stage.slots[0].waiting.iter().any(|&w| w));
        let learned = (learned_bits(&stage, 0), learned_bits(&stage, 1));
        let rings: Vec<(Vec<u32>, usize, usize)> = stage
            .slots
            .iter()
            .map(|s| {
                (
                    s.scores.iter().map(|x| x.to_bits()).collect(),
                    s.count,
                    s.next,
                )
            })
            .collect();
        stage.lost();
        assert!(stage.slots.iter().all(|s| s.waiting.iter().all(|&w| !w)));
        assert!(stage.windows.iter().all(|&x| x == Complex::ZERO));
        assert!(stage.previous.iter().all(|&x| x == Complex::ZERO));
        assert_eq!((learned_bits(&stage, 0), learned_bits(&stage, 1)), learned);
        let after: Vec<(Vec<u32>, usize, usize)> = stage
            .slots
            .iter()
            .map(|s| {
                (
                    s.scores.iter().map(|x| x.to_bits()).collect(),
                    s.count,
                    s.next,
                )
            })
            .collect();
        assert_eq!(after, rings);

        // The next block may start anywhere, and starts a stretch; nothing
        // is folded before a stretch decided after the loss has waited.
        let said = run(&mut stage, 1000, &blocks[9..10], Word::Learn);
        assert!(said.is_empty());
        let said = run(&mut stage, 1001, &blocks[10..12], Word::Learn);
        assert_eq!(said.len(), 2);
        assert_eq!(said[0].span, Span::new(1000 * 32, 1002 * 32).unwrap());
        assert_eq!((learned_bits(&stage, 0), learned_bits(&stage, 1)), learned);
        run(&mut stage, 1003, &blocks[12..14], Word::Learn);
        assert_eq!(learned_bits(&stage, 0).1, learned.0.1 + 1);
    }

    #[test]
    fn a_clone_continues_as_the_original() {
        let mut stage = stage_with(small(), &[at(98.0), at(30.0)]);
        let blocks: Vec<Vec<Complex>> = (0..24).map(|l| noisy(32, 160 + l)).collect();
        run(&mut stage, 0, &blocks[..7], Word::Gate);
        let mut clone = stage.clone();
        let a = run(&mut stage, 7, &blocks[7..], Word::Gate);
        let b = run(&mut clone, 7, &blocks[7..], Word::Gate);
        assert_eq!(bodies(&a), bodies(&b));
        assert_eq!(state(&stage), state(&clone));
        assert_eq!(stage.timing(), Timing { lag: 0, context: 0 });
    }

    #[test]
    fn new_refuses_each_field_in_order() {
        use SidelobeNoiseError as E;
        type Spoil = fn(&mut SidelobeNoiseConfig);
        let spoils: [(Spoil, E); 11] = [
            (|c| c.block = 48, E::Block),
            (|c| c.first_bin = 0, E::Band),
            (|c| c.targets = 17, E::Targets),
            (|c| c.taps = 0, E::Taps),
            (|c| c.stretch = 1025, E::Stretch),
            (|c| c.ring = 0, E::Ring),
            (|c| c.warm = 63, E::Warm),
            (|c| c.share = 0.0, E::Share),
            (|c| c.memory = 0, E::Memory),
            (|c| c.delay = 65, E::Delay),
            (|c| c.min_white_noise_gain = 1.5, E::MinWhiteNoiseGain),
        ];
        for i in 0..spoils.len() {
            let mut config = tested();
            for (spoil, _) in &spoils[i..] {
                spoil(&mut config);
            }
            assert_eq!(
                SidelobeNoise::new(&layout(), &identity(MICS), config).err(),
                Some(spoils[i].1),
                "field {i}"
            );
        }
        let out_of_range: [(Spoil, E); 9] = [
            (|c| c.block = 8, E::Block),
            (|c| c.block = 65536, E::Block),
            (|c| c.last_bin = 256, E::Band),
            (|c| c.first_bin = 129, E::Band),
            (|c| c.targets = 0, E::Targets),
            (|c| c.taps = 17, E::Taps),
            (|c| c.share = 1.01, E::Share),
            (|c| c.share = f32::NAN, E::Share),
            (|c| c.min_white_noise_gain = 0.0, E::MinWhiteNoiseGain),
        ];
        for (spoil, want) in out_of_range {
            let mut config = tested();
            spoil(&mut config);
            assert_eq!(
                SidelobeNoise::new(&layout(), &identity(MICS), config).err(),
                Some(want)
            );
        }
        let narrow = SidelobeNoiseConfig {
            block: 16,
            first_bin: 1,
            last_bin: 8,
            ..tested()
        };
        assert_eq!(
            SidelobeNoise::new(&layout(), &identity(3), narrow).err(),
            Some(E::LayoutTooWide)
        );
        let wider = SidelobeNoiseConfig {
            block: 32,
            ..narrow
        };
        assert_eq!(
            SidelobeNoise::new(&layout(), &identity(3), wider).err(),
            Some(E::CalibrationMics {
                expected: MICS,
                got: 3
            })
        );
        assert!(SidelobeNoise::new(&layout(), &identity(MICS), wider).is_ok());
    }

    #[test]
    fn stacked_refuses_zeros_and_a_slice_of_another_length() {
        let values = vec![Complex::ZERO; 17 * triangle(6)];
        let stacked = Stacked::new(16, 3, 2, &values, 4).unwrap();
        assert_eq!(
            (
                stacked.block(),
                stacked.mics(),
                stacked.taps(),
                stacked.bins(),
                stacked.order()
            ),
            (16, 3, 2, 17, 6)
        );
        assert_eq!((stacked.covariance(16).len(), stacked.stretches()), (21, 4));
        assert_eq!(
            Stacked::new(0, 3, 2, &values, 4).err(),
            Some(StackedError::Block)
        );
        assert_eq!(
            Stacked::new(16, 0, 2, &values, 4).err(),
            Some(StackedError::Mics)
        );
        assert_eq!(
            Stacked::new(16, 3, 0, &values, 4).err(),
            Some(StackedError::Taps)
        );
        assert_eq!(
            Stacked::new(16, 3, 2, &values[1..], 4).err(),
            Some(StackedError::Covariances {
                expected: 357,
                got: 356
            })
        );
        assert_eq!(
            Stacked::new(usize::MAX, 3, 2, &values, 4).err(),
            Some(StackedError::Covariances {
                expected: usize::MAX,
                got: 357
            })
        );
    }

    #[test]
    fn on_a_square_a_source_at_the_target_scores_far_above_one_opposite() {
        let square = Layout::new(
            &[
                [-0.025, -0.025, 0.0],
                [0.025, -0.025, 0.0],
                [0.025, 0.025, 0.0],
                [-0.025, 0.025, 0.0],
            ],
            SCALE,
        )
        .unwrap();
        let towards = |degrees: f32| {
            let a = degrees * DEGREE;
            Region::from(Cone::new([0.0; 3], [a.cos(), a.sin(), 0.0], 0.0, 0.0).unwrap())
        };
        let (target, opposite) = (towards(20.0), towards(200.0));
        let len = 1 << 15;
        let here = with_noise(&source(&square, &target, (0.0, 0.5), len, 1.0, 1), 1e-3, 7);
        let there = with_noise(
            &source(&square, &opposite, (0.0, 0.5), len, 1.0, 1),
            1e-3,
            7,
        );
        let (high, low) = (
            mean_score(&square, &target, &here),
            mean_score(&square, &target, &there),
        );
        assert!(high - low >= 20.0, "{high} against {low}");
    }

    /// Every value of `values`, by bits.
    fn all_bits(values: &[Complex]) -> Vec<u64> {
        let mut out = Vec::new();
        complex_bits(values, &mut out);
        out
    }

    #[test]
    fn a_new_calibration_remakes_the_score_beam_and_keeps_what_was_learned() {
        let targets = [at(98.0), at(30.0)];
        let calibration = mismatch();
        let mut told = stage_with(small(), &targets);
        let built = calibrated(&layout(), &calibration, small(), &targets);
        let blocks: Vec<Vec<Complex>> = (0..24).map(|l| noisy(32, 700 + l)).collect();
        run(&mut told, 0, &blocks, Word::Learn);
        let before = told.clone();
        told.set_calibration(&calibration).unwrap();
        assert_eq!(told.calibration(), &calibration);
        for slot in 0..2 {
            let (now, was, want) = (&told.slots[slot], &before.slots[slot], &built.slots[slot]);
            assert_eq!((&now.q, &now.e), (&want.q, &want.e), "slot {slot}");
            assert_ne!(now.q, was.q, "slot {slot}");
            assert!(was.stretches > 0, "slot {slot} learned nothing");
            assert_eq!(
                all_bits(&now.covariances),
                all_bits(&was.covariances),
                "slot {slot}"
            );
            assert_eq!(now.stretches, was.stretches, "slot {slot}");
            assert_eq!(
                (&now.scores, now.count, now.next, &now.waiting),
                (&was.scores, was.count, was.next, &was.waiting),
                "slot {slot}"
            );
        }
        // The stored unit steering is the calibrated steering vector's
        // direction.
        let mut weights = Weights::new(&layout(), &calibration, 0.1, 0).unwrap();
        weights.place_alone(&targets[0]).unwrap();
        for (i, k) in (small().first_bin..=small().last_bin).enumerate() {
            weights.model(k as f64 / 64.0);
            let d = weights.steering_vector();
            let norm = d.iter().map(|[r, i]| r * r + i * i).sum::<f64>().sqrt();
            for (m, [re, im]) in d.iter().enumerate() {
                let [er, ei] = told.slots[0].e[i * MICS + m];
                assert!(
                    (er - re / norm).abs() < 1e-12 && (ei - im / norm).abs() < 1e-12,
                    "bin {k}, microphone {m}"
                );
            }
        }
    }

    /// Blocks of a source at 98 degrees on the line over independent values
    /// 20 dB under it, the source sounding in alternate runs of 32 blocks.
    fn alternating() -> Vec<Vec<Complex>> {
        (0..192)
            .map(|l| {
                let quiet: Vec<Complex> = noisy(BLOCK, 900 + l)
                    .iter()
                    .map(|x| Complex::new(0.1 * x.re, 0.1 * x.im))
                    .collect();
                if (l / 32) % 2 == 0 {
                    plus(&lone(BLOCK, &at(98.0), 1.0, 1100 + l), &quiet)
                } else {
                    quiet
                }
            })
            .collect()
    }

    /// The decisions of a stage at the tested setting with a target at 98
    /// degrees, told `told`, of [`alternating`] blocks with each microphone's
    /// bins multiplied by the response `error` states.
    fn decided(told: &Calibration, error: &Calibration) -> Vec<Decision> {
        let mut stage = calibrated(&layout(), told, tested(), &[at(98.0)]);
        let mut blocks = alternating();
        for values in &mut blocks {
            erred(values, BLOCK, error);
        }
        bodies(&run(&mut stage, 0, &blocks, Word::Gate))
    }

    /// Asserts that `got` are `want`'s decisions: the same words and
    /// acceptances, and each score within `within` dB. A window mixes each
    /// bin with its two neighbours, so a response multiplied into the
    /// blocks' bins reaches a window's bin as the response there only to
    /// the extent it is alike at neighbouring bins, as an advance does: the
    /// scores are near and not equal.
    fn assert_alike(got: &[Decision], want: &[Decision], within: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        assert!(want.len() >= 8, "{what}: {} decisions", want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                (g.target, g.word, g.accepted),
                (w.target, w.word, w.accepted),
                "{what}, decision {i}"
            );
        }
        let apart = most_apart(got, want);
        assert!(apart <= within, "{what}: scores {apart} dB apart at most");
    }

    /// The most two runs' scores are apart, in dB.
    fn most_apart(got: &[Decision], want: &[Decision]) -> f32 {
        got.iter()
            .zip(want)
            .map(|(g, w)| (g.score.unwrap() - w.score.unwrap()).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn a_stated_delay_is_undone_and_one_not_stated_moves_the_scores() {
        let error = gain_and_delay(&[1.0; 4], &moving(&layout(), &at(98.0), &at(30.0)));
        let baseline = decided(&identity(MICS), &identity(MICS));
        assert!(baseline.iter().any(|d| d.accepted) && baseline.iter().any(|d| !d.accepted));
        assert_alike(&decided(&error, &error), &baseline, 0.2, "stated");
        let unstated = decided(&identity(MICS), &error);
        let apart = most_apart(&unstated, &baseline);
        assert!(apart >= 10.0, "not stated: {apart} dB at most");
    }

    #[test]
    fn a_shaped_error_is_read_at_each_bins_own_frequency_and_undone() {
        let calibration = shaped(MICS, 24);
        let stage = calibrated(&layout(), &calibration, tested(), &[at(98.0)]);
        let arrivals = arrivals(&layout(), &at(98.0));
        let config = tested();
        for (i, k) in (config.first_bin..=config.last_bin).enumerate() {
            let v = k as f64 / (2 * config.block) as f64;
            // The steering of the microphones as the calibration states them
            // at this bin's own frequency, the responses over their
            // root-mean-square gain there.
            let rho = rms_gain(&calibration, v);
            let d: Vec<C64> = arrivals
                .iter()
                .enumerate()
                .map(|(m, a)| {
                    let r = calibration.at(m, v).unwrap();
                    let turn = 2.0 * PI * v * a.advance + r.phase;
                    let size = a.gain * r.gain / rho;
                    (size * turn.cos(), size * turn.sin())
                })
                .collect();
            let norm = d.iter().map(|(r, i)| r * r + i * i).sum::<f64>().sqrt();
            let slot = &stage.slots[0];
            let (mut re, mut im) = (0.0, 0.0);
            for (m, &(dr, di)) in d.iter().enumerate() {
                let [er, ei] = slot.e[i * MICS + m];
                assert!(
                    (er - dr / norm).abs() < 1e-9 && (ei - di / norm).abs() < 1e-9,
                    "bin {k}, microphone {m}"
                );
                let [qr, qi] = slot.q[i * MICS + m];
                re += qr * dr + qi * di;
                im += qr * di - qi * dr;
            }
            assert!(
                (re - 1.0).abs() < 1e-9 && im.abs() < 1e-9,
                "bin {k}: q^H d = {re} + {im}i"
            );
        }
        let baseline = decided(&identity(MICS), &identity(MICS));
        assert_alike(
            &decided(&calibration, &calibration),
            &baseline,
            0.4,
            "stated",
        );
        let unstated = decided(&identity(MICS), &calibration);
        assert_ne!(unstated, baseline);
    }

    #[test]
    fn a_gain_common_to_every_microphone_changes_no_decision_and_no_score() {
        let baseline = decided(&identity(MICS), &identity(MICS));
        for gain in [0.5, 2.0] {
            let common = common_gain(MICS, gain);
            let got = decided(&common, &common);
            assert_alike(&got, &baseline, 0.001, &format!("every gain {gain}"));
        }
    }

    #[test]
    fn forgetting_the_scores_empties_the_rings_and_keeps_what_was_learned() {
        let config = SidelobeNoiseConfig {
            targets: 1,
            ring: 8,
            warm: 3,
            ..small()
        };
        let target = at(98.0);
        let mut stage = stage_with(config, &[target]);
        let blocks: Vec<Vec<Complex>> = (0..64).map(|l| noisy(32, 1300 + l)).collect();
        // Learn up to a stretch's end, with the ring full and stretches
        // folded.
        let mut l = 0;
        loop {
            let said = take(&mut stage, l, &blocks[l], &[Word::Learn]);
            l += 1;
            if l >= 24 && !said.is_empty() {
                break;
            }
        }
        assert_eq!(stage.slots[0].count, config.ring);
        let before = stage.clone();
        assert!(before.slots[0].stretches > 0);
        stage.forget_scores();
        let learned = |s: &SidelobeNoise| {
            let mut bits = Vec::new();
            complex_bits(s.learned(0).unwrap().covariances, &mut bits);
            (bits, s.learned(0).unwrap().stretches)
        };
        assert_eq!(learned(&stage), learned(&before));
        let (now, was) = (&stage.slots[0], &before.slots[0]);
        assert_eq!((now.count, now.next), (0, 0));
        assert_eq!(now.waiting, was.waiting);
        assert_eq!(now.stretches, was.stretches);
        assert_eq!((&now.q, &now.e), (&was.q, &was.e));

        // A stretch handed `Learn` straight after the call is accepted.
        let mut learning = stage.clone();
        let first = run(&mut learning, l, &blocks[l..l + 4], Word::Learn);
        assert!(!first.is_empty() && first[0].body.accepted);

        // Under `Gate` the first `warm - 1` scored stretches are refused,
        // and every decision is a fresh ring's: a stage given its target
        // again at the same boundary decides alike.
        let mut fresh = before.clone();
        fresh.set_target(0, Some(&target)).unwrap();
        let got = bodies(&run(&mut stage, l, &blocks[l..], Word::Gate));
        let want = bodies(&run(&mut fresh, l, &blocks[l..], Word::Gate));
        assert!(got.len() > config.ring, "{} decisions", got.len());
        assert_eq!(got, want);
        for (i, decision) in got.iter().enumerate() {
            assert!(decision.score.is_some(), "decision {i}");
            if i < config.warm - 1 {
                assert!(!decision.accepted, "decision {i}");
            }
        }
        assert!(got.iter().any(|d| d.accepted));
    }

    #[test]
    fn a_calibration_of_another_shape_is_refused_changing_nothing() {
        let mut stage = calibrated(&layout(), &mismatch(), small(), &[at(98.0)]);
        let blocks: Vec<Vec<Complex>> = (0..16).map(|l| noisy(32, 730 + l)).collect();
        run(&mut stage, 0, &blocks[..8], Word::Gate);
        let mut untouched = stage.clone();
        assert_eq!(
            stage.set_calibration(&identity(3)),
            Err(SidelobeNoiseError::CalibrationMics {
                expected: MICS,
                got: 3
            })
        );
        assert_eq!(
            stage.set_calibration(&Calibration::identity(MICS, 17).unwrap()),
            Err(SidelobeNoiseError::CalibrationPoints {
                expected: 2,
                got: 17
            })
        );
        assert_eq!(stage.calibration(), &mismatch());
        let got = run(&mut stage, 8, &blocks[8..], Word::Gate);
        let want = run(&mut untouched, 8, &blocks[8..], Word::Gate);
        assert_eq!(bodies(&got), bodies(&want));
        assert_eq!(
            all_bits(&stage.slots[0].covariances),
            all_bits(&untouched.slots[0].covariances)
        );
    }
}
