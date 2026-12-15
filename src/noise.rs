//! What the noise looks like across a layout's microphones, bin by bin, for
//! each place its caller listens at, learned from the sound that did not come
//! from that place: [`NoiseStatistics`].
//!
//! A stage on the stage protocol, the `brenn_stage` crate. It takes, block by
//! block, the spectra of a layout's microphones under convention 10
//! ([`Spectra`], by the block transform of [`crate::spectrum`]), a mark per
//! bin saying which bins stand above the stream's floor
//! ([`crate::vad::Vad::marks`]) and its caller's speech decision per target.
//! For each target, a place its caller wants to listen at, it keeps per bin
//! the covariance of the microphones over the blocks and bins whose sound it
//! judges not to be the target's, and hands it out as [`Learned`], which a
//! beam that suppresses noise is designed from. It computes no transform:
//! behind [`crate::kalman_echo::KalmanCanceller`] it reads the canceller's
//! residual, and elsewhere the spectra of [`crate::spectrum::BlockTransform`].
//!
//! It works on any [`Layout`], at any target and watched [`Region`]s the
//! layout can place. It names no geometry: which places a layout can tell
//! apart at a frequency is read from the layout. It reads each region's
//! centre through [`Layout::arrivals`] and never its width;
//! [`NoiseStatistics::watched`] and [`NoiseStatistics::target`] hand regions
//! back as given, width included.
//!
//! # The algorithm
//!
//! `M` microphones; `B` frames per block; `X_m[k]` microphone `m`'s block
//! transform, bins `0..=B`; the band is bins `k_0..=k_1`, `K` of them;
//! `omega_k = pi k / B` radians per frame. [`Layout::arrivals`] gives each
//! microphone's advance `a_m(p)` in frames for a place `p`; the gains are not
//! read. A source at `p` heard at the layout's centre as `S[k]` is, while the
//! advances are small beside a block, `X_m[k] ~ S[k] g_m(p) exp(i omega_k a_m(p))`.
//!
//! **What is learned.** Per target `j` and bin `k`, a covariance
//! `Phi_j[k]`, `M` by `M`, and a count `n_j[k]` of the blocks that updated
//! it, 0 when the target is set. An update with the block's
//! `x = (X_0[k], …, X_{M-1}[k])`:
//!
//! ```text
//! n_j[k] <- n_j[k] + 1                                  (held at u32::MAX)
//! Phi_j[k] <- Phi_j[k] + ( x x^H - Phi_j[k] ) / min(n_j[k], memory)
//! ```
//!
//! The first update sets `Phi = x x^H`; up to `memory` updates it is their
//! plain mean; after that it forgets with a time constant of `memory`
//! updates. `x` is not normalised. A source at `p` alone gives
//! `Phi = |S|^2 d d^H` with `d_m = g_m(p) exp(i omega_k a_m(p))`.
//!
//! **Votes.** A band bin is *used* in a block when it is marked and no
//! microphone's value in it is zero. Each value of a used bin is reduced to
//! its phase, `u_m = X_m[k] / |X_m[k]|`, and its response at a place `p` is
//!
//! ```text
//! b(p, k) = | sum_m u_m exp(-i omega_k a_m(p)) |^2 / M^2      within [0, 1]
//! ```
//!
//! 1 for one source at `p` alone.
//!
//! **Calibration.** A [`Calibration`] states how each microphone differs
//! from an ideal one at its place, `c_m(v) = |c_m(v)| exp(i φ_m(v))` at `v`
//! cycles per frame, so that a source at `p` gives
//! `X_m[k] ~ S[k] c_m(k / 2B) g_m(p) exp(i omega_k a_m(p))`. The responses
//! read its phase alone, every steering of a watched place and of a target
//! being `exp(-i (omega_k a_m(p) + φ_m(k / 2B)))`, so that `b(p, k)` is 1 for
//! one source at `p` alone on microphones as the calibration states them. A
//! gain does not reach a verdict, since every value is reduced to its phase;
//! two calibrations that differ only in gain judge alike. The band lies
//! within bins `1..=B - 1`, so the response at the band's two ends, `v = 0`
//! and `v = 1/2`, is not read. `l_k`, below, reads no calibration: a
//! microphone's phase is on both places' steering alike and cancels. What is
//! learned is of the raw channels, in which the microphones' differences
//! already are, so it is as true under one calibration as under another;
//! [`NoiseStatistics::set_calibration`] replaces the calibration while the
//! stage runs and keeps it.
//!
//! **Apart.** How alike the layout hears two places at one bin:
//!
//! ```text
//! l_k(p, q) = | sum_m exp(i omega_k (a_m(p) - a_m(q))) |^2 / M^2   within [0, 1]
//! ```
//!
//! A watched place `g` *competes* with target `j` at bin `k` when
//! `l_k(g, t_j) <= apart`. A band bin at which some watched place competes
//! with the target is *decidable* for it. At low frequencies no place
//! competes with any other on a small layout, and a watched place the layout
//! hears as it hears the target never competes: both follow from the one
//! formula, with no band and no distance fixed by hand.
//!
//! **A bin's verdict**, for target `j` at a used, decidable bin `k`, with `c`
//! the highest response among the watched places that compete with `j` at
//! `k`:
//!
//! ```text
//! elsewhere_j(k) = c > b(t_j, k)   and  c >= min_response
//! own_j(k)       = b(t_j, k) >= c  and  b(t_j, k) >= min_response
//! ```
//!
//! A used bin that is not decidable, or whose best response is under
//! `min_response`, has no verdict. `E_j` and `O_j` count the block's
//! `elsewhere` and `own` bins.
//!
//! **The block's verdict.** `q_j` counts the blocks since the target last had
//! `O_j >= min_votes`; it starts at `hold + 1`.
//!
//! ```text
//! q_j <- 0 when O_j >= min_votes, else q_j + 1      (held at u64::MAX)
//! away_j = E_j >= min_votes  and  q_j > hold
//! all_j  = not speech_j  or  away_j
//! ```
//!
//! `speech_j` is the caller's decision for the block and the target: `false`
//! says the block holds nothing of target `j`'s talker.
//!
//! **What is updated.** Where `all_j`, every bin `0..=B`. Otherwise the band
//! bins that are not marked, and the band bins with `elsewhere_j`. In words:
//!
//! - A band bin that does not stand above the stream's floor is the floor,
//!   and is learned.
//! - A marked bin that sounds more like a place the layout can tell from the
//!   target is somebody else's, and is learned, while the talker speaks or
//!   not. This is what lets the statistics follow a source that is never
//!   silent.
//! - A marked bin that sounds like the target, or that nothing can be said
//!   of, is held out, except in a block that is learned whole: one the
//!   caller says holds nothing of the target's talker, or one that is
//!   somebody else's as a whole (below).
//! - Bins nothing can be said of (outside the band, too low for the layout to
//!   tell places apart, or with no clear arrival) are learned only in a block
//!   that is somebody else's as a whole, enough bins saying elsewhere and the
//!   target unheard for `hold` blocks, or in a block the caller says holds
//!   nothing of the target's talker.
//!
//! The rule does not need the talker to pause, nor to know what the other
//! sources are or where: a source at no watched place is learned through the
//! unmarked bins and through `speech`, and a watched place is what lets it
//! be learned while the talker speaks.
//!
//! # Where it learns the talker
//!
//! - A reflection of the talker that reaches the microphones from a place the
//!   layout can tell from the target is, to the rule and to a beam, sound
//!   from elsewhere. Learning it is what a beam towards the talker's direct
//!   sound wants.
//! - A bin in which the talker is too weak to be marked.
//! - A block the caller calls no speech for the target while its talker
//!   speaks: with [`crate::vad::Vad`]'s decision, a block with fewer than its
//!   `min_marked` bins marked, which is the weak ends of words.
//! - A target that is not where the talker is: every bin of the talker's then
//!   says elsewhere.
//! - A block that is somebody else's as a whole while the talker speaks.
//!   Every bin of it is learned: the bins where the talker wins, fewer than
//!   `min_votes` of them, and the bins nothing can be said of, which below
//!   the frequency at which the layout tells places apart are where most of
//!   a talker's power is. That is a talker at the target outvoted by a
//!   louder source at a watched place for more than `hold` blocks, and a
//!   target not yet heard since it was set: a caller that sets a target when
//!   its talker is first heard over a source that is never silent has that
//!   talker learned whole until the talker wins `min_votes` bins of a block.
//!
//!   `speech` `true` for the target does not stop it: a block that is
//!   somebody else's as a whole is learned whole whatever `speech` says, and
//!   no other argument of [`NoiseStatistics::process`] handed as documented
//!   stops it: the marks decide the votes, and `process` takes them as the
//!   detector's marks of the block. A
//!   block the caller does not hand, telling the stage with
//!   [`NoiseStatistics::lost`], is not learned: nothing of it, for any target
//!   of the stage, the other sources' bins with the talker's, and no target's
//!   count of blocks since it was heard moves. The stage says that a block
//!   was learned whole in [`Learning::all`], after it has learned it.
// TODO(noise-statistics-prior-cannot-stop-whole-block): let a caller say,
// for one target, that its talker is speaking, so that a block that is
// somebody else's as a whole is learned without the talker.
//!
//! # What it cannot do
//!
//! - **It holds out a place, not a person.** Sound from any source the layout
//!   hears as it hears the target is held out with the talker, and is learned
//!   only through the unmarked bins and the blocks called no speech.
//! - **Below the frequency at which the layout tells the watched places from
//!   the target**, it learns a source that is never silent only in blocks
//!   where the target is silent.
//! - **With no watched place that competes with a target at any band bin**,
//!   no bin ever says elsewhere and no block is somebody else's: the target
//!   learns the floor and the blocks called no speech, and nothing else.
//! - **The statistics are of blocks with no taper:** a strong narrow sound
//!   leaks into its neighbouring bins' statistics, 13 dB down at the first
//!   side lobe, as [`crate::spectrum`] states.
//! - **It follows a change in the noise with `memory` updates of each bin**,
//!   and a bin that is seldom updated follows slowly.
//! - **The watched list is fixed at construction.** A place learned of later
//!   is watched only by building the stage again, which starts every target's
//!   statistics again.
//! - **It holds the covariance of the microphones within one block and
//!   nothing across blocks:** a beam with taps over past windows reads
//!   [`crate::sidelobe_noise`]'s statistics, not these.
//!
//! # Its place among stages
//!
//! Behind the canceller it is handed each block's residual spectra and the
//! marks of a [`crate::vad::Vad`] fed the same block; elsewhere, the spectra
//! of a [`crate::spectrum::BlockTransform`]. Its caller builds it with the
//! block and band it built its detector with. Targets come from wherever the
//! caller's talkers do: the region of a track its caller's tracker keeps, a
//! prior from elsewhere, a fixed place. The watched list is every place the
//! caller knows sound may come from: the places its tracker holds tracks at
//! and the regions of known noise sources. [`crate::speech_direction::SpeechDirection`] has no list: it
//! reads places off any list, and a caller may add the places it reports.
//!
//! **`speech`** is per target because the things that know it are: a
//! tracker's word that one track was not heard, a camera's that nobody is at
//! one place, a gate that accepts a block for one direction and refuses it
//! for another. A caller with one decision for the stream, [`crate::vad::Vad`]'s
//! [`crate::vad::Reading::speech`], hands it for every target. A caller with a
//! detector that tells speech from other sound hands that, and then music
//! and a television are learned whole wherever nobody speaks over them. A
//! caller with no decision hands `true`, and then nothing outside the band is
//! learned but in blocks that are somebody else's.
//!
//! # The tested setting
//!
//! At a nominal 16 kHz: `block` 256 (16 ms); band bins `10..=128`, 312.5 to
//! 4000 Hz, as [`crate::vad::Vad`]'s; `apart` 0.5; `min_response` 0.6;
//! `min_votes` 3; `hold` 16 (a quarter of a second); `memory` 125 (2 s of
//! updates); marks from [`crate::vad::Vad`] at its tested setting and its
//! [`crate::vad::Reading::speech`] as every target's `speech`. On a line of
//! four microphones 33 mm apart, watched places thirteen directions 15° apart
//! from 0° to 180°, one target. There, for a target at 90°, the first
//! decidable bin is 38 (1188 Hz).
//!
//! # On recorded rooms
//!
//! The tested setting, read on recordings of that line in two furnished
//! rooms, the sources loudspeakers in the room: a synthesised voice reading
//! short commands, alone or with an interferer from another place. Two plays
//! of about 70 s of each recording, the block transform, the
//! [`crate::vad::Vad`] and the stage started afresh at each play, one target
//! at the voice's angle. Blocks are sorted by which source sounded in them,
//! and those of the first 5 s of a play are left out. The share of blocks
//! learned whole ([`Learning::all`]), each play's, and in brackets the mean
//! count of bins a block updated ([`Learning::updated`], of 257):
//!
//! | recording | neither | voice alone | interferer alone | both |
//! |---|---|---|---|---|
//! | voice alone at 98°, room A | 0.99 / 0.99 (256) | 0.33 / 0.33 (140) | | |
//! | voice alone at 139°, room B | 0.99 / 0.99 (256) | 0.36 / 0.36 (152) | | |
//! | voice at 98° and pink noise at its level from 32°, room A | 1.00 / 1.00 (257) | | 1.00 / 1.00 (257) | 0.80 / 0.80 (227) |
//! | voice at 98° and a second voice about 4 dB under it from 32°, room A | 0.96 / 0.98 (253) | 0.43 / 0.37 (160) | 0.48 / 0.51 (183) | 0.26 / 0.32 (145) |
//! | voice at 139° and a second voice about 5 dB under it from 66°, room B | 0.98 / 0.99 (255) | 0.47 / 0.40 (168) | 0.55 / 0.76 (207) | 0.27 / 0.32 (148) |
//! | voice at 98° and recorded music from 32°, room A | 1.00 / 1.00 (257) | | 0.87 / 0.82 (234) | 0.35 / 0.43 (159) |
//!
//! Every bin had at least 32 updates by the end of every play.
//!
//! - **What it learns of the voice.** 0.33 to 0.47 of the blocks holding the
//!   voice alone are learned whole: the blocks the detector calls no speech,
//!   which are the weak ends of words. Under pink noise at the voice's level
//!   0.80 of the blocks holding both are, since the detector marks sound well
//!   above the floor and the voice is not. This is the third item of "Where
//!   it learns the talker"; a caller that knows when the talker speaks hands
//!   that as the target's `speech` in place of the detector's decision.
//! - **What it learns of the interferer.** Pink noise, steady, is learned
//!   whole in every block it sounds alone. A second voice and music are
//!   learned whole in 0.48 to 0.87 of the blocks they sound alone, and in
//!   the rest by the bins that say elsewhere.
//!
//! **Two talkers and a louder voice.** A recording of the same line in room
//! A with commands from two places by turns, 98° and 139°, and a second
//! voice from 32° throughout, about 4.5 dB louder than them; four plays of
//! about two minutes, one target at each talker's place in one stage, the
//! detector's decision for both. Of the blocks holding the second voice
//! alone, 0.45 to 0.71 are learned whole per target and play; of those
//! holding a command, 0.30 to 0.46. With `speech` `true` for both targets,
//! 0.02 to 0.09 and 0.00 to 0.04.
//!
//! What a beam designed from these statistics does with them is in
//! [`crate::mvdr`].
//!
//! # Cost and memory
//!
//! Per block, for `G` watched places and `J` targets set: per used bin, `M`
//! square roots, `(G + J) M` complex multiply-adds and `G J` comparisons; per
//! bin updated for a target, `M (M + 1) / 2` complex multiply-adds. At most
//! `K (M + (G + J) M) + J (B + 1) M^2` a block: on the line at the tested
//! setting with one target about 11 300, 700 000 a second. At
//! [`NoiseStatistics::new`], `G M K` complex exponentials and
//! interpolations; at each [`NoiseStatistics::set_target`], `G K M` sine and
//! cosine pairs; at each [`NoiseStatistics::set_calibration`], `(G + J) M K`
//! complex exponentials and interpolations. Memory,
//! all allocated in [`NoiseStatistics::new`]: the watched places' steering,
//! `8 G M K` bytes (50 kB on the line at the tested setting); per target
//! slot, the covariances, `8 M^2 (B + 1)` bytes (33 kB), the counts,
//! `4 (B + 1)` bytes, the target's steering, `8 M K` bytes, and which places
//! compete, `G K` bytes; the calibration, `8 M P` bytes at `P` grid points.
//!
//! # Clocks
//!
//! One stream, the spectra's. A block is a span of that stream's clock in one
//! epoch; [`Learning`] messages are stamped with that stream and span and
//! name no epoch. The stage reads no rate and compares no stream key: the
//! band is in bins, `hold` in blocks, `memory` in updates, and every figure
//! in hertz or seconds here is at a nominal 16 kHz and a block of 256. The
//! layout's scale is frames of the microphones' clock per metre, as
//! [`Layout`] states it, and every microphone is on that one clock; a
//! calibration's frequencies are cycles per frame of that clock at its
//! nominal rate. Marks and every value of `speech` describe the spectra's
//! block; nothing can check that they do. Blocks are taken in order, each
//! starting where the last ended; a break, a loss or a new epoch is told
//! through [`NoiseStatistics::lost`]. [`Learned`] is on no clock.
//! [`NoiseStatistics::set_target`] and [`NoiseStatistics::set_calibration`]
//! take effect by the order of calls, at no stated index.

use crate::array::{Arrival, ArrivalError, Layout};
use crate::calibration::{Calibration, Mismatch};
use crate::likeness::{phases, steering};
use crate::region::Region;
use crate::spectrum::{Complex, Spectra};
use brenn_stage::{Cursor, Message, MessageSink, SpanError, Timing};
use std::f64::consts::PI;
use std::fmt;

/// The least block [`NoiseConfig::block`] accepts, in frames.
const MIN_BLOCK: usize = 16;

/// The longest block [`NoiseConfig::block`] accepts, in frames.
const MAX_BLOCK: usize = 32768;

/// The most target slots [`NoiseConfig::targets`] accepts.
const MAX_TARGETS: usize = 16;

/// The greatest power `|x|²` of a spectral value [`NoiseStatistics::process`]
/// accepts. Every product of two values is then at most this in magnitude,
/// every stored entry, a running mean of such products, is too, and the
/// difference of a product and an entry is at most half of `f32::MAX`: no
/// step of the update leaves `f32`'s finite range.
const MAX_POWER: f32 = f32::MAX / 4.0;

/// The most watched places [`NoiseStatistics::new`] accepts.
const MAX_WATCHED: usize = 256;

/// How [`NoiseStatistics`] learns. There is no default; the tested setting
/// is in the [module documentation](self).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseConfig {
    /// Frames per block of the stream's clock: a power of two, `16..=32768`.
    /// Spectra of another span length are refused.
    pub block: usize,
    /// The band's first bin, whose marks are read: `1 <= first_bin <= last_bin`.
    pub first_bin: usize,
    /// The band's last bin: `last_bin <= block - 1`.
    pub last_bin: usize,
    /// Slots for targets: `1..=16`.
    pub targets: usize,
    /// The likeness at or under which a watched place competes with a target
    /// at a bin: in `(0, 1)`.
    pub apart: f32,
    /// The least response a bin's verdict is cast on: in `(0, 1]`.
    pub min_response: f32,
    /// The least `own` or `elsewhere` bins of a block for the block to count
    /// as the target heard or as somebody else's: at least 1.
    pub min_votes: usize,
    /// Blocks since the target was last heard before a block can be somebody
    /// else's as a whole. Any value; at `usize::MAX` no block ever is.
    pub hold: usize,
    /// The updates over which a bin's statistics are a plain mean, and after
    /// which they forget with that time constant: at least 1.
    pub memory: u32,
}

/// One block's account of one target: the body of a [`Message`] from
/// [`NoiseStatistics::process`], stamped with the block's stream and span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Learning {
    /// The target's slot.
    pub target: usize,
    /// Bins this block updated, of `block + 1`.
    pub updated: usize,
    /// Bins whose verdict was `own`: `O_j`.
    pub own: usize,
    /// Bins whose verdict was `elsewhere`: `E_j`.
    pub elsewhere: usize,
    /// Whether every bin was updated: the caller said the block holds nothing
    /// of the target's talker, or the block was somebody else's as a whole.
    pub all: bool,
}

/// The statistics of one target, lent: per bin, the covariance of the
/// microphones and the count of blocks that updated it.
///
/// [`NoiseStatistics::learned`] lends a slot's; [`Learned::new`] builds one
/// from slices, for statistics held elsewhere, another host's or a
/// recording's.
///
/// **Clocks.** It carries no stream, span or index and is on no clock: it is
/// statistics as they stood when lent. Its `block` is a count of frames of
/// the clock of the stream it was learned from, and nothing in it can check
/// which stream that was.
#[derive(Clone, Copy, Debug)]
pub struct Learned<'a> {
    block: usize,
    mics: usize,
    covariances: &'a [Complex],
    updates: &'a [u32],
}

/// Why [`Learned::new`] refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LearnedError {
    /// A `block` of zero.
    Block,
    /// A count of microphones of zero.
    Mics,
    /// The covariances are not `(block + 1) * mics * mics` values; `expected`
    /// saturates where that product does not fit.
    Covariances { expected: usize, got: usize },
    /// The counts are not `block + 1` values.
    Updates { expected: usize, got: usize },
}

impl fmt::Display for LearnedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LearnedError::Block => write!(f, "statistics of a block of no frames"),
            LearnedError::Mics => write!(f, "statistics of no microphones"),
            LearnedError::Covariances { expected, got } => {
                write!(f, "{got} covariance values where there are {expected}")
            }
            LearnedError::Updates { expected, got } => {
                write!(f, "{got} counts where there are {expected} bins")
            }
        }
    }
}

impl std::error::Error for LearnedError {}

impl<'a> Learned<'a> {
    /// The statistics of blocks of `block` frames on `mics` microphones:
    /// `covariances`, bin after bin, each `mics * mics` values, row `m` then
    /// column `n`; and `updates`, one count per bin, `block + 1` of each.
    /// Refuses a `block` or `mics` of zero and slices of other lengths; checks
    /// no value.
    pub fn new(
        block: usize,
        mics: usize,
        covariances: &'a [Complex],
        updates: &'a [u32],
    ) -> Result<Learned<'a>, LearnedError> {
        if block == 0 {
            return Err(LearnedError::Block);
        }
        if mics == 0 {
            return Err(LearnedError::Mics);
        }
        let bins = block.checked_add(1);
        let expected = bins
            .and_then(|b| b.checked_mul(mics))
            .and_then(|n| n.checked_mul(mics));
        if expected != Some(covariances.len()) {
            return Err(LearnedError::Covariances {
                expected: expected.unwrap_or(usize::MAX),
                got: covariances.len(),
            });
        }
        let bins = bins.expect("counted above");
        if updates.len() != bins {
            return Err(LearnedError::Updates {
                expected: bins,
                got: updates.len(),
            });
        }
        Ok(Learned {
            block,
            mics,
            covariances,
            updates,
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

    /// Bins: `block + 1`.
    pub fn bins(&self) -> usize {
        self.block + 1
    }

    /// Bin `bin`'s covariance, `mics * mics` values, row `m` then column `n`.
    /// Panics on a bin not below [`Learned::bins`], as a slice does.
    pub fn covariance(&self, bin: usize) -> &'a [Complex] {
        assert!(bin < self.bins(), "bin {bin} of {}", self.bins());
        let size = self.mics * self.mics;
        &self.covariances[bin * size..(bin + 1) * size]
    }

    /// How many blocks have updated bin `bin`. Panics on a bin not below
    /// [`Learned::bins`], as a slice does.
    pub fn updates(&self, bin: usize) -> u32 {
        self.updates[bin]
    }
}

/// Why [`NoiseStatistics`] refused its configuration, a target or a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseError {
    /// [`NoiseConfig::block`] is not a power of two within `16..=32768`.
    Block,
    /// The band is not `1 <= first_bin <= last_bin <= block - 1`.
    Band,
    /// [`NoiseConfig::targets`] is not within `1..=16`.
    Targets,
    /// [`NoiseConfig::apart`] is not within `(0, 1)`.
    Apart,
    /// [`NoiseConfig::min_response`] is not within `(0, 1]`.
    MinResponse,
    /// [`NoiseConfig::min_votes`] is 0.
    MinVotes,
    /// [`NoiseConfig::memory`] is 0.
    Memory,
    /// The watched list holds `count` regions, more than 256.
    WatchedCount { count: usize },
    /// Twice the layout's reach is more than a quarter of a block.
    LayoutTooWide,
    /// A calibration of `got` microphones on a layout of `expected`.
    CalibrationMics { expected: usize, got: usize },
    /// A calibration at `got` grid points where the stage's is at
    /// `expected`.
    CalibrationPoints { expected: usize, got: usize },
    /// The layout refuses watched region `index`.
    Watched { index: usize, error: ArrivalError },
    /// A buffer cannot be counted in a `usize` or the allocator refuses it.
    Allocation,
    /// A target slot not below [`NoiseConfig::targets`].
    Slot { slot: usize },
    /// The layout refuses the target.
    Target(ArrivalError),
    /// The spectra's channels are not the layout's microphones.
    MicCount { expected: usize, got: usize },
    /// The spectra's span is not [`NoiseConfig::block`] frames.
    BlockLength { expected: usize, got: u64 },
    /// The spectra's span does not start where the last ended: indices of
    /// the stream's clock.
    Span(SpanError),
    /// The marks are not `block + 1` values.
    MarksLength { expected: usize, got: usize },
    /// The speech decisions are not one per target slot.
    SpeechLength { expected: usize, got: usize },
    /// A spectral value is not finite, or its power `|x|²` is above a
    /// quarter of `f32::MAX`, past which the statistics would not stay
    /// finite.
    OutOfRange,
}

impl fmt::Display for NoiseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use NoiseError as E;
        match self {
            E::Block => write!(
                f,
                "a block that is not a power of two of {MIN_BLOCK} to {MAX_BLOCK} frames"
            ),
            E::Band => write!(f, "the band is not within the block's bins"),
            E::Targets => write!(f, "target slots not 1 to {MAX_TARGETS}"),
            E::Apart => write!(f, "the likeness threshold is not within (0, 1)"),
            E::MinResponse => write!(f, "the least response is not within (0, 1]"),
            E::MinVotes => write!(f, "the least votes is 0"),
            E::Memory => write!(f, "a memory of no updates"),
            E::WatchedCount { count } => {
                write!(f, "{count} watched regions, more than {MAX_WATCHED}")
            }
            E::LayoutTooWide => write!(f, "the layout is too wide for the block"),
            E::CalibrationMics { expected, got } => write!(
                f,
                "a calibration of {got} microphones where there are {expected}"
            ),
            E::CalibrationPoints { expected, got } => write!(
                f,
                "a calibration at {got} grid points where the stage's is at {expected}"
            ),
            E::Watched { index, error } => write!(f, "watched region {index}: {error}"),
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
            E::MarksLength { expected, got } => {
                write!(f, "{got} marks where there are {expected} bins")
            }
            E::SpeechLength { expected, got } => {
                write!(f, "{got} speech decisions where there are {expected} slots")
            }
            E::OutOfRange => write!(
                f,
                "a spectral value is not finite or its power is above a quarter of f32::MAX"
            ),
        }
    }
}

impl std::error::Error for NoiseError {}

impl From<Mismatch> for NoiseError {
    fn from(m: Mismatch) -> Self {
        match m {
            Mismatch::Mics { expected, got } => Self::CalibrationMics { expected, got },
            Mismatch::Points { expected, got } => Self::CalibrationPoints { expected, got },
        }
    }
}

impl From<SpanError> for NoiseError {
    fn from(error: SpanError) -> NoiseError {
        NoiseError::Span(error)
    }
}

/// A band bin's verdict for one target in the block being taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    None,
    Own,
    Elsewhere,
}

/// One target slot: the target, its tables, its statistics and its count of
/// blocks since it was heard.
#[derive(Clone, Debug)]
struct Slot {
    target: Option<Region>,
    /// `exp(-i (omega_k a_m(t) + φ_m(k / 2B)))` at `i * M + m`,
    /// `i = k - k_0`.
    steering: Vec<Complex>,
    /// Whether watched place `g` competes with the target at band bin `i`, at
    /// `i * G + g`.
    competes: Vec<bool>,
    /// Whether band bin `i` is decidable.
    decidable: Vec<bool>,
    /// `Phi[k]` at `(k * M + m) * M + n`.
    covariances: Vec<Complex>,
    /// `n[k]`.
    updates: Vec<u32>,
    /// `q`.
    quiet: u64,
    /// The verdicts of the block being taken, per band bin.
    verdicts: Vec<Verdict>,
}

/// The stage's state: the layout, the watched places and their steering, and
/// a slot per target.
///
/// The state is `Clone`, and a clone continues exactly as the original.
/// Nothing is allocated after [`NoiseStatistics::new`]. It has no saved
/// form.
///
/// **Clocks.** It reads one stream's blocks, spans of that stream's clock in
/// one epoch, each starting where the last ended; it compares no stream key
/// and reads no rate. The layout's scale is frames of the microphones' clock
/// per metre. Its caller tells it of every block it will not be given with
/// [`NoiseStatistics::lost`].
#[derive(Clone, Debug)]
pub struct NoiseStatistics {
    config: NoiseConfig,
    layout: Layout,
    /// Each microphone's phase, read into every steering.
    calibration: Calibration,
    cursor: Cursor,
    watched: Vec<Region>,
    /// The watched places' advances, `a_m(g)` at `g * M + m`.
    advances: Vec<f64>,
    /// `exp(-i (omega_k a_m(g) + φ_m(k / 2B)))` at `(g * K + i) * M + m`.
    steering: Vec<Complex>,
    slots: Vec<Slot>,
    /// Working space: one region's arrivals.
    arrivals: Vec<Arrival>,
    /// Working space: a target's advances, one per microphone.
    loaded: Vec<f64>,
    /// Working space: a used bin's phases.
    units: Vec<Complex>,
    /// Working space: a used bin's response at each watched place.
    responses: Vec<f32>,
}

/// `len` copies of `value`, or [`NoiseError::Allocation`].
fn buffer<T: Clone>(len: Option<usize>, value: T) -> Result<Vec<T>, NoiseError> {
    crate::buffer::sized(len, value).ok_or(NoiseError::Allocation)
}

/// `| sum_m units[m] row[m] |^2 / M^2`.
fn response(units: &[Complex], row: &[Complex]) -> f32 {
    let mut sum = Complex::ZERO;
    for (u, t) in units.iter().zip(row) {
        sum = sum.add(u.mul(*t));
    }
    let mics = units.len() as f32;
    sum.norm_sqr() / (mics * mics)
}

impl NoiseStatistics {
    /// A stage on `layout`, its microphones as `calibration` states them,
    /// watching `watched`, learning as `config` says, every target slot empty
    /// and nothing consumed. The layout and the calibration are cloned and
    /// nothing is borrowed. An empty watched list is taken. A caller with no
    /// calibration to state hands [`Calibration::identity`]`(layout.mics(), 2)`;
    /// one that will hand [`NoiseStatistics::set_calibration`] a calibration at
    /// more grid points builds the stage with one at that many.
    ///
    /// Refuses, in this order: each configuration field out of its range, in
    /// the order of the fields; a watched list of more than 256 regions; a
    /// layout whose reach, doubled, is more than a quarter of the block,
    /// since sound that reaches one microphone inside a block and another
    /// outside it is not in both transforms; a calibration of other
    /// microphones than the layout's; a watched region the layout refuses; a
    /// buffer the allocator refuses.
    pub fn new(
        layout: &Layout,
        calibration: &Calibration,
        watched: &[Region],
        config: NoiseConfig,
    ) -> Result<NoiseStatistics, NoiseError> {
        use NoiseError as E;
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
        if !(c.apart > 0.0 && c.apart < 1.0) {
            return Err(E::Apart);
        }
        if !(c.min_response > 0.0 && c.min_response <= 1.0) {
            return Err(E::MinResponse);
        }
        if c.min_votes == 0 {
            return Err(E::MinVotes);
        }
        if c.memory == 0 {
            return Err(E::Memory);
        }
        if watched.len() > MAX_WATCHED {
            return Err(E::WatchedCount {
                count: watched.len(),
            });
        }
        if !layout.fits_block(c.block) {
            return Err(E::LayoutTooWide);
        }
        let mics = layout.mics();
        calibration.of_mics(mics)?;
        let unit = Arrival {
            advance: 0.0,
            gain: 1.0,
        };
        let mut arrivals = buffer(Some(mics), unit)?;
        let places = watched.len();
        let mut advances = buffer(places.checked_mul(mics), 0.0)?;
        for (index, region) in watched.iter().enumerate() {
            layout
                .arrivals(region, &mut arrivals)
                .map_err(|error| E::Watched { index, error })?;
            for (m, a) in arrivals.iter().enumerate() {
                advances[index * mics + m] = a.advance;
            }
        }
        let band = c.last_bin - c.first_bin + 1;
        let bins = c.block + 1;
        let table = buffer(
            places.checked_mul(band).and_then(|n| n.checked_mul(mics)),
            Complex::ZERO,
        )?;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(c.targets)
            .map_err(|_| E::Allocation)?;
        for _ in 0..c.targets {
            slots.push(Slot {
                target: None,
                steering: buffer(band.checked_mul(mics), Complex::ZERO)?,
                competes: buffer(band.checked_mul(places), false)?,
                decidable: buffer(Some(band), false)?,
                covariances: buffer(
                    bins.checked_mul(mics).and_then(|n| n.checked_mul(mics)),
                    Complex::ZERO,
                )?,
                updates: buffer(Some(bins), 0)?,
                quiet: 0,
                verdicts: buffer(Some(band), Verdict::None)?,
            });
        }
        let mut list = Vec::new();
        list.try_reserve_exact(places).map_err(|_| E::Allocation)?;
        list.extend_from_slice(watched);
        let mut stage = NoiseStatistics {
            config,
            layout: layout.clone(),
            calibration: calibration.clone(),
            cursor: Cursor::new(),
            watched: list,
            advances,
            steering: table,
            slots,
            arrivals,
            loaded: buffer(Some(mics), 0.0)?,
            units: buffer(Some(mics), Complex::ZERO)?,
            responses: buffer(Some(places), 0.0)?,
        };
        stage.steer_watched();
        Ok(stage)
    }

    /// The watched places, in the order given.
    pub fn watched(&self) -> &[Region] {
        &self.watched
    }

    /// The target in slot `slot`, `None` where the slot is empty. Panics on a
    /// slot not below [`NoiseConfig::targets`], as a slice does.
    pub fn target(&self, slot: usize) -> Option<Region> {
        self.slots[slot].target
    }

    /// Puts `target` in slot `slot`, or empties the slot with `None`.
    ///
    /// A target's statistics start empty: every count is 0, and the blocks
    /// since it was heard are `hold + 1`. Setting a slot that holds a target,
    /// to the same region or another, starts it again: a caller sets a slot
    /// when the place changes, not at every reading, or its beam never leaves
    /// the model it starts on. It computes the target's steering and which
    /// watched places compete with it at each band bin, `G K M` sine and
    /// cosine pairs. Refuses a slot not below [`NoiseConfig::targets`] and a
    /// region the layout refuses, changing nothing. Allocates nothing. It
    /// takes effect at the next block, by the order of calls.
    pub fn set_target(&mut self, slot: usize, target: Option<&Region>) -> Result<(), NoiseError> {
        if slot >= self.config.targets {
            return Err(NoiseError::Slot { slot });
        }
        let Some(target) = target else {
            self.slots[slot].target = None;
            return Ok(());
        };
        self.load(target).map_err(NoiseError::Target)?;
        let NoiseConfig {
            block,
            first_bin,
            last_bin,
            hold,
            apart,
            ..
        } = self.config;
        let mics = self.layout.mics();
        let places = self.watched.len();
        let band = last_bin - first_bin + 1;
        let apart = f64::from(apart);
        self.slots[slot].target = Some(*target);
        self.steer_target(slot);
        let s = &mut self.slots[slot];
        for i in 0..band {
            let omega = PI * (first_bin + i) as f64 / block as f64;
            let mut decidable = false;
            for g in 0..places {
                let (mut re, mut im) = (0.0, 0.0);
                for (m, &a) in self.loaded.iter().enumerate() {
                    let (sin, cos) = (omega * (self.advances[g * mics + m] - a)).sin_cos();
                    re += cos;
                    im += sin;
                }
                let likeness = (re * re + im * im) / (mics * mics) as f64;
                let competes = likeness <= apart;
                s.competes[i * places + g] = competes;
                decidable |= competes;
            }
            s.decidable[i] = decidable;
        }
        s.covariances.fill(Complex::ZERO);
        s.updates.fill(0);
        s.quiet = (hold as u64).saturating_add(1);
        Ok(())
    }

    /// The calibration every steering is made with.
    pub fn calibration(&self) -> &Calibration {
        &self.calibration
    }

    /// Replaces the calibration and remakes the watched places' steering and
    /// each target's, from the regions held; allocates nothing. Every
    /// target's covariances, counts, blocks since it was heard and verdicts
    /// are kept, as are which watched places compete with it and where it is
    /// decidable: the statistics are of the raw channels and are as true
    /// after the call as before it, and the likeness between places reads no
    /// calibration. Blocks after it are judged under the new calibration. It
    /// takes effect at the next block, by the order of calls. `(G + J) M K`
    /// complex exponentials and interpolations for `J` targets held.
    ///
    /// Refuses, changing nothing, a calibration of other microphones than the
    /// layout's and one at other grid points than the stage's.
    pub fn set_calibration(&mut self, calibration: &Calibration) -> Result<(), NoiseError> {
        self.calibration.replace(calibration)?;
        self.steer_watched();
        for slot in 0..self.slots.len() {
            let Some(target) = self.slots[slot].target else {
                continue;
            };
            self.load(&target)
                .expect("a target the layout placed when it was set");
            self.steer_target(slot);
        }
        Ok(())
    }

    /// Writes `region`'s advances into the working `loaded`.
    fn load(&mut self, region: &Region) -> Result<(), ArrivalError> {
        self.layout.arrivals(region, &mut self.arrivals)?;
        for (advance, a) in self.loaded.iter_mut().zip(&self.arrivals) {
            *advance = a.advance;
        }
        Ok(())
    }

    /// Writes the steering of the watched places held.
    fn steer_watched(&mut self) {
        let NoiseConfig {
            block,
            first_bin,
            last_bin,
            ..
        } = self.config;
        let mics = self.layout.mics();
        let size = (last_bin - first_bin + 1) * mics;
        for g in 0..self.watched.len() {
            steering(
                &self.advances[g * mics..(g + 1) * mics],
                &self.calibration,
                block,
                first_bin,
                last_bin,
                &mut self.steering[g * size..(g + 1) * size],
            );
        }
    }

    /// Writes slot `slot`'s steering, its target's advances in `loaded`.
    fn steer_target(&mut self, slot: usize) {
        let NoiseConfig {
            block,
            first_bin,
            last_bin,
            ..
        } = self.config;
        steering(
            &self.loaded,
            &self.calibration,
            block,
            first_bin,
            last_bin,
            &mut self.slots[slot].steering,
        );
    }

    /// Lag 0 and context 0, frames of the spectra's stream's clock: a block
    /// is learned when it is handed. The statistics never become independent
    /// of their start; what was learned `u` updates of a bin ago weighs
    /// `(1 - 1 / memory)^u` once the bin has had `memory` updates.
    pub fn timing(&self) -> Timing {
        Timing { lag: 0, context: 0 }
    }

    /// Takes one block: `spectra` of the layout's microphones, channel `m`
    /// microphone `m`; `marks`, `block + 1` values as
    /// [`crate::vad::Vad::marks`] returns them, of this block, of which only
    /// the band's are read; and `speech`, one value per target slot, the
    /// caller's decision for the block, `true` where it has none and `false`
    /// where the block holds nothing of that slot's talker. The value of an
    /// empty slot is not read.
    ///
    /// Runs the rule of the [module documentation](self) for every slot that
    /// holds a target and emits one [`Learning`] per such slot, in slot
    /// order, stamped with the spectra's stream and span: at most
    /// [`NoiseConfig::targets`] messages a call.
    ///
    /// The spectra's span is of their stream's clock in one epoch, and starts
    /// where the last one ended unless it is the first since construction or
    /// [`NoiseStatistics::lost`]. Marks and `speech` describe the spectra's
    /// block; nothing can check that they do.
    ///
    /// Refuses, in this order and before anything changes: channels other
    /// than the layout's microphones; a span of other than `block` frames; a
    /// span that does not start where the last ended; marks of another
    /// length; `speech` of other than one value per slot; a value in any bin
    /// that is not finite or whose power `|x|²` is above a quarter of
    /// `f32::MAX`, since every bin may be learned and the statistics of such
    /// a value would not stay finite.
    pub fn process(
        &mut self,
        spectra: Spectra<'_>,
        marks: &[bool],
        speech: &[bool],
        messages: &mut impl MessageSink<Message<Learning>>,
    ) -> Result<(), NoiseError> {
        use NoiseError as E;
        let mics = self.layout.mics();
        if spectra.channels() != mics {
            return Err(E::MicCount {
                expected: mics,
                got: spectra.channels(),
            });
        }
        let span = spectra.span();
        let NoiseConfig {
            block,
            first_bin,
            last_bin,
            targets,
            min_response,
            min_votes,
            hold,
            memory,
            ..
        } = self.config;
        if span.len() != block as u64 {
            return Err(E::BlockLength {
                expected: block,
                got: span.len(),
            });
        }
        self.cursor.check(span)?;
        if marks.len() != block + 1 {
            return Err(E::MarksLength {
                expected: block + 1,
                got: marks.len(),
            });
        }
        if speech.len() != targets {
            return Err(E::SpeechLength {
                expected: targets,
                got: speech.len(),
            });
        }
        if !(0..mics).all(|c| spectra.channel(c).iter().all(|x| x.norm_sqr() <= MAX_POWER)) {
            return Err(E::OutOfRange);
        }

        let places = self.watched.len();
        let band = last_bin - first_bin + 1;
        for i in 0..band {
            let k = first_bin + i;
            let used = marks[k] && phases(&spectra, k, &mut self.units);
            if !used {
                for s in &mut self.slots {
                    s.verdicts[i] = Verdict::None;
                }
                continue;
            }
            for g in 0..places {
                let at = (g * band + i) * mics;
                self.responses[g] = response(&self.units, &self.steering[at..at + mics]);
            }
            for s in self.slots.iter_mut().filter(|s| s.target.is_some()) {
                s.verdicts[i] = Verdict::None;
                if !s.decidable[i] {
                    continue;
                }
                let own = response(&self.units, &s.steering[i * mics..(i + 1) * mics]);
                let competes = &s.competes[i * places..(i + 1) * places];
                let best = self
                    .responses
                    .iter()
                    .zip(competes)
                    .filter(|&(_, &c)| c)
                    .map(|(&r, _)| r)
                    .fold(f32::NEG_INFINITY, f32::max);
                if best > own && best >= min_response {
                    s.verdicts[i] = Verdict::Elsewhere;
                } else if own >= best && own >= min_response {
                    s.verdicts[i] = Verdict::Own;
                }
            }
        }

        let stream = spectra.stream();
        for (j, s) in self.slots.iter_mut().enumerate() {
            if s.target.is_none() {
                continue;
            }
            let count = |v: Verdict| s.verdicts.iter().filter(|&&x| x == v).count();
            let (own, elsewhere) = (count(Verdict::Own), count(Verdict::Elsewhere));
            s.quiet = if own >= min_votes {
                0
            } else {
                s.quiet.saturating_add(1)
            };
            let away = elsewhere >= min_votes && s.quiet > hold as u64;
            let all = !speech[j] || away;
            let mut updated = 0;
            for (k, &marked) in marks.iter().enumerate() {
                let learn = all
                    || ((first_bin..=last_bin).contains(&k)
                        && (!marked || s.verdicts[k - first_bin] == Verdict::Elsewhere));
                if learn {
                    update(s, &spectra, k, memory);
                    updated += 1;
                }
            }
            messages.emit(Message {
                stream,
                span,
                body: Learning {
                    target: j,
                    updated,
                    own,
                    elsewhere,
                    all,
                },
            });
        }
        self.cursor.advance(span);
        Ok(())
    }

    /// The statistics of slot `slot` as they stand, lent; `None` for an
    /// empty slot. Panics on a slot not below [`NoiseConfig::targets`], as a
    /// slice does.
    pub fn learned(&self, slot: usize) -> Option<Learned<'_>> {
        let s = &self.slots[slot];
        s.target?;
        Some(Learned {
            block: self.config.block,
            mics: self.layout.mics(),
            covariances: &s.covariances,
            updates: &s.updates,
        })
    }

    /// States a discontinuity: blocks after the last one consumed that the
    /// stage will not be given, a loss of known length, a break or a new
    /// epoch alike. It takes no index and emits nothing. The next spectra may
    /// start at any index. The statistics, the counts and each target's
    /// blocks since it was heard are kept: they are of the room and count
    /// blocks consumed, not frames elapsed.
    pub fn lost(&mut self) {
        self.cursor.lost();
    }
}

/// Updates bin `k` of slot `s` with the block's values there. The upper
/// triangle is computed and the lower written as its conjugate, so each
/// covariance is Hermitian in its stored form with a real diagonal.
fn update(s: &mut Slot, spectra: &Spectra<'_>, k: usize, memory: u32) {
    let mics = spectra.channels();
    let n = s.updates[k].saturating_add(1);
    s.updates[k] = n;
    let divisor = n.min(memory) as f32;
    let base = k * mics * mics;
    for m in 0..mics {
        let xm = spectra.channel(m)[k];
        let at = base + m * mics + m;
        let d = s.covariances[at].re;
        s.covariances[at] = Complex::new(d + (xm.norm_sqr() - d) / divisor, 0.0);
        for n in m + 1..mics {
            let xx = xm.mul(spectra.channel(n)[k].conj());
            let at = base + m * mics + n;
            let p = s.covariances[at];
            let next = Complex::new(
                p.re + (xx.re - p.re) / divisor,
                p.im + (xx.im - p.im) / divisor,
            );
            s.covariances[at] = next;
            s.covariances[base + n * mics + m] = next.conj();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::region::Cone;
    use crate::test_signals::{
        Noise, SCALE, arrivals, at, delayed, erred, gain_and_delay, identity, in_plane, moving,
        shaped, test_array,
    };
    use brenn_stage::{Span, StreamKey};

    const STREAM: StreamKey = StreamKey(9);
    const BLOCK: usize = 256;
    const BINS: usize = BLOCK + 1;
    const FIRST: usize = 10;
    const LAST: usize = 128;
    const BAND: usize = LAST - FIRST + 1;
    const MICS: usize = 4;

    fn layout() -> Layout {
        test_array().layout(SCALE).unwrap()
    }

    fn watched() -> Vec<Region> {
        (0..13).map(|i| at(i as f32 * 15.0)).collect()
    }

    fn config() -> NoiseConfig {
        NoiseConfig {
            block: BLOCK,
            first_bin: FIRST,
            last_bin: LAST,
            targets: 1,
            apart: 0.5,
            min_response: 0.6,
            min_votes: 3,
            hold: 16,
            memory: 125,
        }
    }

    /// A stage at `config` on the line and its thirteen places, `targets` in
    /// slots from 0.
    fn stage_with(config: NoiseConfig, targets: &[Region]) -> NoiseStatistics {
        let mut stage =
            NoiseStatistics::new(&layout(), &identity(MICS), &watched(), config).unwrap();
        for (slot, target) in targets.iter().enumerate() {
            stage.set_target(slot, Some(target)).unwrap();
        }
        stage
    }

    /// The tested setting, one target at 90°.
    fn stage() -> NoiseStatistics {
        stage_with(config(), &[at(90.0)])
    }

    /// The spectra of one source alone at `region` on `layout`: bin `k` of
    /// microphone `m` is `S[k] g_m exp(i omega_k a_m)`, `S[k]` of unit
    /// magnitude and a phase from `seed`.
    fn lone(layout: &Layout, region: &Region, seed: u64) -> Vec<Complex> {
        let arrivals = arrivals(layout, region);
        let mut noise = Noise(seed);
        let phases: Vec<f64> = (0..BINS).map(|_| PI * f64::from(noise.next())).collect();
        arrivals
            .iter()
            .flat_map(|a| {
                phases.iter().enumerate().map(move |(k, phase)| {
                    let turn = phase + PI * k as f64 / BLOCK as f64 * a.advance;
                    Complex::new((a.gain * turn.cos()) as f32, (a.gain * turn.sin()) as f32)
                })
            })
            .collect()
    }

    /// Independent values in every microphone and bin, each part uniform in
    /// `[-1, 1)`.
    fn noisy(seed: u64) -> Vec<Complex> {
        let mut noise = Noise(seed);
        (0..MICS * BINS)
            .map(|_| Complex::new(noise.next(), noise.next()))
            .collect()
    }

    fn band_marks() -> Vec<bool> {
        (0..BINS).map(|k| (FIRST..=LAST).contains(&k)).collect()
    }

    /// Hands `values` to `stage` as block `l` of the stream and returns the
    /// bodies of what it emitted, checking each message's stamp.
    fn take(
        stage: &mut NoiseStatistics,
        l: usize,
        values: &[Complex],
        marks: &[bool],
        speech: &[bool],
    ) -> Vec<Learning> {
        let span = Span::from_len((l * BLOCK) as u64, BLOCK as u64).unwrap();
        let spectra = Spectra::new(STREAM, span, values.len() / BINS, values).unwrap();
        let mut said = Vec::new();
        stage
            .process(spectra, marks, speech, &mut |m: Message<Learning>| {
                assert_eq!((m.stream, m.span), (STREAM, span));
                said.push(m.body);
            })
            .unwrap();
        said
    }

    /// One target's statistics as bits, covariances then counts.
    fn snapshot(stage: &NoiseStatistics, slot: usize) -> (Vec<u32>, Vec<u32>) {
        let learned = stage.learned(slot).unwrap();
        let covariances = (0..learned.bins())
            .flat_map(|k| learned.covariance(k).iter())
            .flat_map(|x| [x.re.to_bits(), x.im.to_bits()])
            .collect();
        let updates = (0..learned.bins()).map(|k| learned.updates(k)).collect();
        (covariances, updates)
    }

    fn decidable(stage: &NoiseStatistics, slot: usize) -> Vec<usize> {
        (0..BAND)
            .filter(|&i| stage.slots[slot].decidable[i])
            .map(|i| FIRST + i)
            .collect()
    }

    fn updated_bins(stage: &NoiseStatistics, slot: usize) -> Vec<usize> {
        let learned = stage.learned(slot).unwrap();
        (0..BINS).filter(|&k| learned.updates(k) > 0).collect()
    }

    #[test]
    fn an_update_is_the_running_mean_and_stays_hermitian() {
        let mut stage = stage();
        let memory = 125usize;
        let mut want = vec![(0.0f64, 0.0f64); BINS * MICS * MICS];
        for l in 0..memory + 10 {
            let values = noisy(100 + l as u64);
            let said = take(&mut stage, l, &values, &vec![false; BINS], &[false]);
            assert_eq!(
                said,
                [Learning {
                    target: 0,
                    updated: BINS,
                    own: 0,
                    elsewhere: 0,
                    all: true
                }]
            );
            let divisor = (l + 1).min(memory) as f64;
            for k in 0..BINS {
                for m in 0..MICS {
                    for n in 0..MICS {
                        let (a, b) = (values[m * BINS + k], values[n * BINS + k]);
                        let (ar, ai, br, bi) = (
                            f64::from(a.re),
                            f64::from(a.im),
                            f64::from(b.re),
                            f64::from(b.im),
                        );
                        let xx = (ar * br + ai * bi, ai * br - ar * bi);
                        let w = &mut want[(k * MICS + m) * MICS + n];
                        w.0 += (xx.0 - w.0) / divisor;
                        w.1 += (xx.1 - w.1) / divisor;
                    }
                }
            }
            if [0, 1, 2, memory + 9].contains(&l) {
                let learned = stage.learned(0).unwrap();
                for k in 0..BINS {
                    assert_eq!(learned.updates(k), l as u32 + 1);
                    let got = learned.covariance(k);
                    let want = &want[k * MICS * MICS..(k + 1) * MICS * MICS];
                    let size = (0..MICS).map(|m| want[m * MICS + m].0).fold(0.0, f64::max);
                    for (g, w) in got.iter().zip(want) {
                        let error = (f64::from(g.re) - w.0).hypot(f64::from(g.im) - w.1);
                        assert!(error <= 1e-5 * size, "block {l}, bin {k}: {g:?} {w:?}");
                    }
                    for m in 0..MICS {
                        let d = got[m * MICS + m];
                        assert!(d.im == 0.0 && d.re >= 0.0, "{d:?}");
                        for n in m + 1..MICS {
                            let (x, y) = (got[m * MICS + n], got[n * MICS + m].conj());
                            assert_eq!(
                                (x.re.to_bits(), x.im.to_bits()),
                                (y.re.to_bits(), y.im.to_bits())
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn values_at_the_greatest_power_accepted_keep_the_statistics_finite() {
        let mut stage = stage();
        let s = MAX_POWER.sqrt();
        assert!(s * s <= MAX_POWER);
        // Blocks in turn of every microphone at `s` and of the microphones at
        // `s` and `-s` alternately: each cross term swings from the greatest
        // power to its negative.
        for l in 0..8 {
            let values: Vec<Complex> = (0..MICS * BINS)
                .map(|i| {
                    let sign = if l % 2 == 1 && (i / BINS) % 2 == 1 {
                        -1.0
                    } else {
                        1.0
                    };
                    Complex::new(0.0, sign * s)
                })
                .collect();
            take(&mut stage, l, &values, &vec![false; BINS], &[false]);
            let learned = stage.learned(0).unwrap();
            for k in 0..BINS {
                assert!(
                    learned
                        .covariance(k)
                        .iter()
                        .all(|x| x.re.is_finite() && x.im.is_finite()),
                    "block {l}, bin {k}"
                );
            }
        }
    }

    #[test]
    fn unmarked_band_bins_are_the_floor_and_nothing_outside_the_band_is() {
        let mut stage = stage();
        let said = take(&mut stage, 0, &noisy(3), &vec![false; BINS], &[true]);
        assert_eq!(
            said,
            [Learning {
                target: 0,
                updated: BAND,
                own: 0,
                elsewhere: 0,
                all: false
            }]
        );
        assert_eq!(updated_bins(&stage, 0), (FIRST..=LAST).collect::<Vec<_>>());
    }

    #[test]
    fn a_source_at_the_target_is_held_out() {
        let mut stage = stage();
        let said = take(
            &mut stage,
            0,
            &lone(&layout(), &at(90.0), 5),
            &band_marks(),
            &[true],
        );
        let decidable = decidable(&stage, 0).len();
        assert!(decidable > 0);
        assert_eq!(
            said,
            [Learning {
                target: 0,
                updated: 0,
                own: decidable,
                elsewhere: 0,
                all: false
            }]
        );
        assert!(updated_bins(&stage, 0).is_empty());
    }

    #[test]
    fn a_source_elsewhere_is_learned_in_the_bins_that_can_tell_it_from_the_target() {
        let layout = layout();
        let decided = decidable(&stage(), 0);

        let mut fresh = stage();
        let said = take(
            &mut fresh,
            0,
            &lone(&layout, &at(0.0), 7),
            &band_marks(),
            &[true],
        );
        assert!(said[0].all, "a target unheard since it was set: {said:?}");
        assert_eq!(said[0].updated, BINS);

        let mut stage = stage();
        take(
            &mut stage,
            0,
            &lone(&layout, &at(90.0), 6),
            &band_marks(),
            &[true],
        );
        for l in 1..=16 {
            let said = take(
                &mut stage,
                l,
                &lone(&layout, &at(0.0), 7 + l as u64),
                &band_marks(),
                &[true],
            );
            assert_eq!(
                said,
                [Learning {
                    target: 0,
                    updated: decided.len(),
                    own: 0,
                    elsewhere: decided.len(),
                    all: false
                }],
                "block {l}"
            );
        }
        assert_eq!(updated_bins(&stage, 0), decided);
        let learned = stage.learned(0).unwrap();
        assert!(decided.iter().all(|&k| learned.updates(k) == 16));
    }

    #[test]
    fn the_competing_table_is_the_likeness_at_each_bin() {
        let layout = layout();
        let list = watched();
        let stage = stage();
        let mut target = [Arrival {
            advance: 0.0,
            gain: 1.0,
        }; MICS];
        layout.arrivals(&at(90.0), &mut target).unwrap();
        let mut checked = 0;
        for (g, place) in list.iter().enumerate() {
            let mut arrivals = target;
            layout.arrivals(place, &mut arrivals).unwrap();
            for i in 0..BAND {
                let omega = PI * (FIRST + i) as f64 / BLOCK as f64;
                let (re, im) = arrivals
                    .iter()
                    .zip(&target)
                    .fold((0.0, 0.0), |(re, im), (a, t)| {
                        let (s, c) = (omega * (a.advance - t.advance)).sin_cos();
                        (re + c, im + s)
                    });
                let likeness = (re * re + im * im) / (MICS * MICS) as f64;
                if (likeness - 0.5).abs() > 1e-3 {
                    assert_eq!(stage.slots[0].competes[i * list.len() + g], likeness <= 0.5);
                    checked += 1;
                }
            }
        }
        assert!(checked > 13 * BAND - 13);
        assert_eq!(decidable(&stage, 0)[0], 38);

        for (g, place) in list.iter().enumerate() {
            let mut stage = self::stage();
            take(
                &mut stage,
                0,
                &lone(&layout, place, 20 + g as u64),
                &band_marks(),
                &[true],
            );
            let s = &stage.slots[0];
            for i in 0..BAND {
                if !s.decidable[i] {
                    assert_eq!(s.verdicts[i], Verdict::None, "place {g}, bin {}", FIRST + i);
                } else if s.competes[i * list.len() + g] {
                    assert_eq!(
                        s.verdicts[i],
                        Verdict::Elsewhere,
                        "place {g}, bin {}",
                        FIRST + i
                    );
                }
            }
        }
    }

    #[test]
    fn a_block_is_somebody_elses_hold_blocks_after_the_target_was_last_heard() {
        let layout = layout();
        let target = |seed| lone(&layout, &at(90.0), seed);
        let other = |seed| lone(&layout, &at(0.0), seed);
        let marks = band_marks();
        let mut stage = stage();
        let mut l = 0;
        for _ in 0..10 {
            take(&mut stage, l, &target(l as u64), &marks, &[true]);
            l += 1;
        }
        let mut alls = Vec::new();
        for _ in 0..20 {
            alls.push(take(&mut stage, l, &other(l as u64), &marks, &[true])[0].all);
            l += 1;
        }
        let want: Vec<bool> = (1..=20).map(|q| q > 16).collect();
        assert_eq!(alls, want);
        let learned = stage.learned(0).unwrap();
        assert_eq!(learned.updates(0), 4);
        assert_eq!(learned.updates(BLOCK), 4);

        take(&mut stage, l, &target(l as u64), &marks, &[true]);
        l += 1;
        let mut alls = Vec::new();
        for _ in 0..20 {
            alls.push(take(&mut stage, l, &other(l as u64), &marks, &[true])[0].all);
            l += 1;
        }
        assert_eq!(alls, want);

        // `lost` keeps the count of blocks since the target was heard: six
        // blocks from elsewhere before it, and ten after it, make 16.
        take(&mut stage, l, &target(l as u64), &marks, &[true]);
        l += 1;
        for _ in 0..6 {
            take(&mut stage, l, &other(l as u64), &marks, &[true]);
            l += 1;
        }
        stage.lost();
        l += 1000;
        let mut alls = Vec::new();
        for _ in 0..20 {
            alls.push(take(&mut stage, l, &other(l as u64), &marks, &[true])[0].all);
            l += 1;
        }
        let after: Vec<bool> = (1..=20).map(|q| 6 + q > 16).collect();
        assert_eq!(alls, after);

        let mut strict = stage_with(
            NoiseConfig {
                min_votes: 200,
                ..config()
            },
            &[at(90.0)],
        );
        for l in 0..40 {
            assert!(!take(&mut strict, l, &other(l as u64), &marks, &[true])[0].all);
        }
    }

    #[test]
    fn an_outvoted_talker_is_learned_whole_hold_blocks_after_it_was_last_heard() {
        let layout = layout();
        let decided = decidable(&stage(), 0);
        let wins = [decided[10], decided[40]];
        let marks = band_marks();
        // A louder source at 0° in every bin but two decidable ones, where
        // the talker at the target is: the target's own verdicts are two,
        // under `min_votes`.
        let outvoted = |seed: u64| {
            let mut values = lone(&layout, &at(0.0), seed);
            let talker = lone(&layout, &at(90.0), seed + 1000);
            for m in 0..MICS {
                for &k in &wins {
                    values[m * BINS + k] = talker[m * BINS + k];
                }
            }
            values
        };
        let mut stage = stage();
        take(&mut stage, 0, &lone(&layout, &at(90.0), 1), &marks, &[true]);
        // `speech` is `true` in every block: it does not keep a block that
        // is somebody else's as a whole from being learned whole.
        for l in 1..=20 {
            let said = take(&mut stage, l, &outvoted(l as u64), &marks, &[true]);
            let learned = stage.learned(0).unwrap();
            let away = l > 16;
            assert_eq!(said[0].own, wins.len(), "block {l}");
            assert_eq!(said[0].all, away, "block {l}");
            assert_eq!(said[0].updated, if away { BINS } else { decided.len() - 2 });
            for &k in &wins {
                assert_eq!(
                    learned.updates(k),
                    (l as u32).saturating_sub(16),
                    "block {l}"
                );
            }
            assert_eq!(learned.updates(FIRST), (l as u32).saturating_sub(16));
        }
    }

    #[test]
    fn a_block_without_the_talker_is_learned_whole() {
        let mut stage = stage();
        let said = take(
            &mut stage,
            0,
            &lone(&layout(), &at(90.0), 5),
            &vec![true; BINS],
            &[false],
        );
        assert!(said[0].all);
        assert_eq!(said[0].updated, BINS);
        assert_eq!(updated_bins(&stage, 0), (0..BINS).collect::<Vec<_>>());
    }

    #[test]
    fn speech_is_read_per_slot_and_not_at_an_empty_one() {
        let values = lone(&layout(), &at(90.0), 5);
        let config = NoiseConfig {
            targets: 3,
            ..config()
        };
        let mut runs = Vec::new();
        for empty in [true, false] {
            let mut stage = stage_with(config, &[at(90.0), at(90.0)]);
            let said = take(&mut stage, 0, &values, &band_marks(), &[true, false, empty]);
            assert_eq!(said.len(), 2);
            assert_eq!((said[0].target, said[0].updated), (0, 0));
            assert_eq!(
                (said[1].target, said[1].updated, said[1].all),
                (1, BINS, true)
            );
            runs.push((snapshot(&stage, 0), snapshot(&stage, 1)));
        }
        assert_eq!(runs[0], runs[1]);
    }

    #[test]
    fn each_of_two_targets_learns_the_other() {
        let layout = layout();
        let config = NoiseConfig {
            targets: 2,
            ..config()
        };
        let mut stage = stage_with(config, &[at(0.0), at(90.0)]);
        let marks = band_marks();
        take(
            &mut stage,
            0,
            &lone(&layout, &at(0.0), 1),
            &marks,
            &[true, true],
        );
        take(
            &mut stage,
            1,
            &lone(&layout, &at(90.0), 2),
            &marks,
            &[true, true],
        );
        let said = take(
            &mut stage,
            2,
            &lone(&layout, &at(0.0), 3),
            &marks,
            &[true, true],
        );
        assert_eq!(said[0].updated, 0);
        assert!(said[0].own > 0);
        assert!(said[1].elsewhere > 0 && said[1].updated == said[1].elsewhere);
        let said = take(
            &mut stage,
            3,
            &lone(&layout, &at(90.0), 4),
            &marks,
            &[true, true],
        );
        assert_eq!(said[1].updated, 0);
        assert!(said[1].own > 0);
        assert!(said[0].elsewhere > 0 && said[0].updated == said[0].elsewhere);
    }

    #[test]
    fn with_nothing_watched_only_the_floor_and_blocks_without_the_talker_are_learned() {
        let layout = layout();
        let mut stage = NoiseStatistics::new(&layout, &identity(MICS), &[], config()).unwrap();
        stage.set_target(0, Some(&at(90.0))).unwrap();
        assert!(stage.watched().is_empty());
        let marks = band_marks();
        for l in 0..30 {
            let said = take(
                &mut stage,
                l,
                &lone(&layout, &at(0.0), l as u64),
                &marks,
                &[true],
            );
            assert_eq!(
                said,
                [Learning {
                    target: 0,
                    updated: 0,
                    own: 0,
                    elsewhere: 0,
                    all: false
                }]
            );
        }
        let said = take(&mut stage, 30, &noisy(1), &vec![false; BINS], &[true]);
        assert_eq!(said[0].updated, BAND);
        let said = take(&mut stage, 31, &noisy(2), &marks, &[false]);
        assert_eq!(said[0].updated, BINS);
    }

    #[test]
    fn set_target_starts_a_slot_again_or_empties_it_and_refuses_changing_nothing() {
        let layout = layout();
        let config = NoiseConfig {
            targets: 2,
            ..config()
        };
        let mut stage = stage_with(config, &[at(90.0), at(45.0)]);
        for l in 0..5 {
            take(
                &mut stage,
                l,
                &noisy(l as u64),
                &vec![false; BINS],
                &[false, false],
            );
        }
        let before = (snapshot(&stage, 0), snapshot(&stage, 1));
        assert_eq!(
            stage.set_target(2, Some(&at(30.0))),
            Err(NoiseError::Slot { slot: 2 })
        );
        let ray = Region::from(Cone::new([1.0, 1.0, 0.0], [1.0, 1.0, 0.0], 0.0, 0.0).unwrap());
        assert_eq!(
            stage.set_target(0, Some(&ray)),
            Err(NoiseError::Target(ArrivalError::NotOnePlace))
        );
        assert_eq!((snapshot(&stage, 0), snapshot(&stage, 1)), before);
        assert_eq!(stage.target(0), Some(at(90.0)));

        stage.set_target(0, Some(&at(90.0))).unwrap();
        let (covariances, updates) = snapshot(&stage, 0);
        assert!(updates.iter().all(|&n| n == 0));
        assert!(covariances.iter().all(|&x| x == 0));
        assert_eq!(snapshot(&stage, 1), before.1);
        let said = take(
            &mut stage,
            5,
            &lone(&layout, &at(0.0), 9),
            &band_marks(),
            &[true, true],
        );
        assert!(said[0].all, "a slot set again has not heard its target");

        stage.set_target(1, None).unwrap();
        assert!(stage.learned(1).is_none());
        assert_eq!(stage.target(1), None);
        let said = take(&mut stage, 6, &noisy(9), &band_marks(), &[true, true]);
        assert_eq!(said.len(), 1);
        assert_eq!(said[0].target, 0);
    }

    #[test]
    fn one_message_per_target_in_slot_order_counting_the_bins_changed() {
        let config = NoiseConfig {
            targets: 3,
            ..config()
        };
        let mut stage =
            NoiseStatistics::new(&layout(), &identity(MICS), &watched(), config).unwrap();
        assert!(take(&mut stage, 0, &noisy(1), &band_marks(), &[true; 3]).is_empty());
        stage.set_target(2, Some(&at(30.0))).unwrap();
        stage.set_target(0, Some(&at(120.0))).unwrap();
        let mut marks = vec![false; BINS];
        for k in (FIRST..=LAST).step_by(3) {
            marks[k] = true;
        }
        let said = take(&mut stage, 1, &noisy(2), &marks, &[true; 3]);
        assert_eq!(said.iter().map(|s| s.target).collect::<Vec<_>>(), [0, 2]);
        for (s, slot) in said.iter().zip([0, 2]) {
            assert_eq!(s.updated, updated_bins(&stage, slot).len());
        }
    }

    #[test]
    fn refusals_change_nothing_lost_keeps_the_statistics_and_a_clone_continues() {
        use NoiseError as E;
        let layout = layout();
        let blocks: Vec<Vec<Complex>> = (0..12)
            .map(|l| {
                let mut values = lone(&layout, &at(if l % 3 == 0 { 90.0 } else { 15.0 }), l);
                for (v, n) in values.iter_mut().zip(noisy(50 + l)) {
                    *v = v.add(n.scale(0.05));
                }
                values
            })
            .collect();
        let marks = band_marks();
        let run = |stage: &mut NoiseStatistics, range: std::ops::Range<usize>| {
            for l in range {
                take(stage, l, &blocks[l], &marks, &[true]);
            }
        };
        let mut whole = stage();
        run(&mut whole, 0..12);

        let mut tried = stage();
        run(&mut tried, 0..6);
        let before = snapshot(&tried, 0);
        let span = Span::from_len((6 * BLOCK) as u64, BLOCK as u64).unwrap();
        let mut ignore = |_: Message<Learning>| panic!("a refused block emits nothing");
        let three = Spectra::new(STREAM, span, 3, &blocks[6][..3 * BINS]).unwrap();
        assert_eq!(
            tried.process(three, &marks, &[true], &mut ignore),
            Err(E::MicCount {
                expected: 4,
                got: 3
            })
        );
        let short = Spectra::new(
            STREAM,
            Span::from_len(span.start(), 128).unwrap(),
            4,
            &blocks[6][..4 * 129],
        )
        .unwrap();
        assert_eq!(
            tried.process(short, &marks, &[true], &mut ignore),
            Err(E::BlockLength {
                expected: 256,
                got: 128
            })
        );
        let skipped = Spectra::new(
            STREAM,
            Span::from_len((7 * BLOCK) as u64, BLOCK as u64).unwrap(),
            4,
            &blocks[6],
        )
        .unwrap();
        assert!(matches!(
            tried.process(skipped, &marks, &[true], &mut ignore),
            Err(E::Span(_))
        ));
        let spectra = Spectra::new(STREAM, span, 4, &blocks[6]).unwrap();
        assert_eq!(
            tried.process(spectra, &marks[..BLOCK], &[true], &mut ignore),
            Err(E::MarksLength {
                expected: 257,
                got: 256
            })
        );
        assert_eq!(
            tried.process(spectra, &marks, &[true, true], &mut ignore),
            Err(E::SpeechLength {
                expected: 1,
                got: 2
            })
        );
        let mut nan = blocks[6].clone();
        nan[3 * BINS].re = f32::INFINITY;
        let nan = Spectra::new(STREAM, span, 4, &nan).unwrap();
        assert_eq!(
            tried.process(nan, &marks, &[true], &mut ignore),
            Err(E::OutOfRange)
        );
        // Finite, but its power overflows `f32`.
        let mut loud = blocks[6].clone();
        loud[2 * BINS + 70].im = 1.3e19;
        let loud = Spectra::new(STREAM, span, 4, &loud).unwrap();
        assert_eq!(
            tried.process(loud, &marks, &[true], &mut ignore),
            Err(E::OutOfRange)
        );
        assert_eq!(snapshot(&tried, 0), before);

        let mut clone = tried.clone();
        run(&mut tried, 6..12);
        run(&mut clone, 6..12);
        assert_eq!(snapshot(&tried, 0), snapshot(&whole, 0));
        assert_eq!(snapshot(&clone, 0), snapshot(&whole, 0));

        let kept = snapshot(&tried, 0);
        tried.lost();
        assert_eq!(snapshot(&tried, 0), kept);
        take(&mut tried, 1000, &blocks[0], &marks, &[true]);
        assert_eq!(tried.timing(), Timing { lag: 0, context: 0 });
    }

    #[test]
    fn new_refuses_each_field_and_list_out_of_range() {
        use NoiseError as E;
        type Change<'a> = &'a dyn Fn(&mut NoiseConfig);
        let list = watched();
        let new = |change: Change<'_>| {
            let mut c = config();
            change(&mut c);
            NoiseStatistics::new(&layout(), &identity(MICS), &list, c).err()
        };
        let cases: [(Change<'_>, E); 16] = [
            (&|c| c.block = 8, E::Block),
            (&|c| c.block = 300, E::Block),
            (&|c| c.block = 65536, E::Block),
            (&|c| c.first_bin = 0, E::Band),
            (&|c| c.last_bin = 256, E::Band),
            (&|c| c.first_bin = 129, E::Band),
            (&|c| c.targets = 0, E::Targets),
            (&|c| c.targets = 17, E::Targets),
            (&|c| c.apart = 0.0, E::Apart),
            (&|c| c.apart = 1.0, E::Apart),
            (&|c| c.apart = f32::NAN, E::Apart),
            (&|c| c.min_response = 0.0, E::MinResponse),
            (&|c| c.min_response = 1.01, E::MinResponse),
            (&|c| c.min_votes = 0, E::MinVotes),
            (&|c| c.memory = 0, E::Memory),
            (
                &|c| {
                    c.block = 8;
                    c.memory = 0;
                },
                E::Block,
            ),
        ];
        for (change, error) in cases {
            assert_eq!(new(change), Some(error));
        }
        assert_eq!(new(&|c| c.hold = usize::MAX), None, "any hold is taken");
        let many: Vec<Region> = (0..257).map(|i| at(i as f32 * 0.5)).collect();
        assert_eq!(
            NoiseStatistics::new(&layout(), &identity(MICS), &many, config()).err(),
            Some(E::WatchedCount { count: 257 })
        );
        let ray = Region::from(Cone::new([1.0, 1.0, 0.0], [1.0, 1.0, 0.0], 0.0, 0.0).unwrap());
        let mut bad = list.clone();
        bad[2] = ray;
        assert_eq!(
            NoiseStatistics::new(&layout(), &identity(MICS), &bad, config()).err(),
            Some(E::Watched {
                index: 2,
                error: ArrivalError::NotOnePlace
            })
        );
        let short = |block| NoiseConfig {
            block,
            first_bin: 1,
            last_bin: 8,
            ..config()
        };
        assert_eq!(
            NoiseStatistics::new(&layout(), &identity(MICS), &list, short(16)).err(),
            Some(E::LayoutTooWide)
        );
        assert!(NoiseStatistics::new(&layout(), &identity(MICS), &list, short(32)).is_ok());
    }

    #[test]
    fn learned_refuses_a_shape_it_cannot_be() {
        let covariances = vec![Complex::ZERO; 17 * 4];
        let updates = vec![0u32; 17];
        assert!(Learned::new(16, 2, &covariances, &updates).is_ok());
        assert_eq!(
            Learned::new(0, 2, &covariances, &updates).err(),
            Some(LearnedError::Block)
        );
        assert_eq!(
            Learned::new(16, 0, &covariances, &updates).err(),
            Some(LearnedError::Mics)
        );
        assert_eq!(
            Learned::new(16, 3, &covariances, &updates).err(),
            Some(LearnedError::Covariances {
                expected: 153,
                got: 68
            })
        );
        assert_eq!(
            Learned::new(16, 2, &covariances, &updates[..16]).err(),
            Some(LearnedError::Updates {
                expected: 17,
                got: 16
            })
        );
        let learned = Learned::new(16, 2, &covariances, &updates).unwrap();
        assert_eq!(
            (learned.block(), learned.mics(), learned.bins()),
            (16, 2, 17)
        );
        assert_eq!(learned.covariance(16).len(), 4);
    }

    #[test]
    fn on_a_square_a_source_opposite_the_target_is_learned_and_one_at_it_held_out() {
        let d = 0.025;
        let square = Layout::new(
            &[[-d, -d, 0.0], [d, -d, 0.0], [d, d, 0.0], [-d, d, 0.0]],
            SCALE,
        )
        .unwrap();
        let circle: Vec<Region> = (0..12).map(|i| in_plane(i as f32 * 30.0)).collect();
        let mut stage = NoiseStatistics::new(&square, &identity(MICS), &circle, config()).unwrap();
        stage.set_target(0, Some(&circle[0])).unwrap();
        let marks = band_marks();
        let said = take(
            &mut stage,
            0,
            &lone(&square, &circle[0], 1),
            &marks,
            &[true],
        );
        assert_eq!(said[0].updated, 0);
        assert!(said[0].own >= 3);
        let said = take(
            &mut stage,
            1,
            &lone(&square, &circle[6], 2),
            &marks,
            &[true],
        );
        assert!(!said[0].all);
        assert!(said[0].elsewhere >= 3);
        assert_eq!(said[0].updated, said[0].elsewhere);
    }

    /// The tested setting on the line built with `calibration`, one target
    /// at 90°.
    fn calibrated(calibration: &Calibration) -> NoiseStatistics {
        let mut stage = NoiseStatistics::new(&layout(), calibration, &watched(), config()).unwrap();
        stage.set_target(0, Some(&at(90.0))).unwrap();
        stage
    }

    /// One source alone at 90° on the line, as microphones that differ as
    /// `error` states would give it.
    fn erred_at_ninety(error: &Calibration, seed: u64) -> Vec<Complex> {
        let mut values = lone(&layout(), &at(90.0), seed);
        erred(&mut values, BLOCK, error);
        values
    }

    /// Delays that make a source at 90°, uncalibrated, arrive as one at 0°.
    fn to_zero() -> Vec<f64> {
        moving(&layout(), &at(90.0), &at(0.0))
    }

    /// What a stage built with `stated` says of the first block of a source
    /// at 90° erred by `error`.
    fn judged(stated: &Calibration, error: &Calibration) -> (Vec<Learning>, NoiseStatistics) {
        let mut stage = calibrated(stated);
        let said = take(
            &mut stage,
            0,
            &erred_at_ninety(error, 5),
            &band_marks(),
            &[true],
        );
        (said, stage)
    }

    #[test]
    fn a_stated_delay_is_undone_and_one_not_stated_is_learned() {
        let error = gain_and_delay(&[1.0; 4], &to_zero());
        let (baseline, _) = judged(&identity(MICS), &identity(MICS));
        let own = decidable(&stage(), 0).len();
        assert_eq!(
            baseline,
            [Learning {
                target: 0,
                updated: 0,
                own,
                elsewhere: 0,
                all: false
            }]
        );
        let (stated, stage) = judged(&error, &error);
        assert_eq!(stated, baseline);
        assert!(updated_bins(&stage, 0).is_empty());
        let (unstated, stage) = judged(&identity(MICS), &error);
        assert_eq!(unstated[0].own, 0, "{unstated:?}");
        assert!(unstated[0].elsewhere >= 3, "{unstated:?}");
        assert!(!updated_bins(&stage, 0).is_empty());
    }

    #[test]
    fn a_stated_gain_changes_no_verdict() {
        let louder = gain_and_delay(&[1.0, 0.5, 2.0, 0.8], &[0.0; 4]);
        let (baseline, _) = judged(&identity(MICS), &identity(MICS));
        assert_eq!(judged(&louder, &louder).0, baseline);
        assert_eq!(judged(&identity(MICS), &louder).0, baseline);
        let (louder, plain) = (calibrated(&louder), stage());
        assert_eq!(louder.steering, plain.steering);
        assert_eq!(louder.slots[0].steering, plain.slots[0].steering);
    }

    #[test]
    fn a_shaped_error_stated_between_grid_points_is_undone() {
        // The shaped error at 24 points, read between them at every bin, on
        // top of the delays that move the source to 0°.
        let error = delayed(&shaped(MICS, 24), &to_zero());
        let (baseline, _) = judged(&identity(MICS), &identity(MICS));
        assert_eq!(judged(&error, &error).0, baseline);
        let (unstated, _) = judged(&identity(MICS), &error);
        assert_ne!(unstated, baseline);
        assert!(unstated[0].elsewhere >= 3, "{unstated:?}");
    }

    #[test]
    fn a_new_calibration_keeps_what_was_learned_and_judges_the_blocks_after_it() {
        let error = gain_and_delay(&[1.0; 4], &to_zero());
        let mut stage = stage();
        take(&mut stage, 0, &noisy(31), &band_marks(), &[false]);
        for l in 1..6 {
            take(
                &mut stage,
                l,
                &lone(&layout(), &at(0.0), 31 + l as u64),
                &band_marks(),
                &[true],
            );
        }
        let learned = snapshot(&stage, 0);
        let kept = |s: &NoiseStatistics| {
            let slot = &s.slots[0];
            (
                slot.competes.clone(),
                slot.decidable.clone(),
                slot.quiet,
                slot.verdicts.clone(),
            )
        };
        let before = kept(&stage);
        stage.set_calibration(&error).unwrap();
        assert_eq!(stage.calibration(), &error);
        assert_eq!(snapshot(&stage, 0), learned);
        assert_eq!(kept(&stage), before);
        let fresh = calibrated(&error);
        assert_eq!(stage.steering, fresh.steering);
        assert_eq!(stage.slots[0].steering, fresh.slots[0].steering);

        let said = take(
            &mut stage,
            6,
            &erred_at_ninety(&error, 37),
            &band_marks(),
            &[true],
        );
        let own = decidable(&stage, 0).len();
        assert_eq!(
            said,
            [Learning {
                target: 0,
                updated: 0,
                own,
                elsewhere: 0,
                all: false
            }]
        );
        assert_eq!(snapshot(&stage, 0), learned);
    }

    #[test]
    fn a_calibration_of_another_shape_is_refused_changing_nothing() {
        use NoiseError as E;
        assert_eq!(
            NoiseStatistics::new(&layout(), &identity(3), &watched(), config()).err(),
            Some(E::CalibrationMics {
                expected: 4,
                got: 3
            })
        );
        let mut stage = stage();
        take(&mut stage, 0, &noisy(41), &band_marks(), &[false]);
        let mut clone = stage.clone();
        assert_eq!(
            stage.set_calibration(&identity(3)),
            Err(E::CalibrationMics {
                expected: 4,
                got: 3
            })
        );
        assert_eq!(
            stage.set_calibration(&Calibration::identity(MICS, 3).unwrap()),
            Err(E::CalibrationPoints {
                expected: 2,
                got: 3
            })
        );
        assert_eq!(stage.calibration(), clone.calibration());
        let values = lone(&layout(), &at(0.0), 43);
        assert_eq!(
            take(&mut stage, 1, &values, &band_marks(), &[true]),
            take(&mut clone, 1, &values, &band_marks(), &[true])
        );
        assert_eq!(snapshot(&stage, 0), snapshot(&clone, 0));
    }
}
