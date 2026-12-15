//! Beams towards regions that cancel, through taps over the current and
//! past windows, what of the noise does not come from the region:
//! [`SidelobeBeams`], a sidelobe canceller for any layout of microphones.
//! It reads each region's centre, and each known place's, through
//! [`crate::array::Layout::arrivals`] and never its width, and
//! [`SidelobeBeams::regions`] hands each back as given, width included.
//!
//! One stage on the stage protocol, the `brenn_stage` crate. Each beam is a
//! fixed path, the superdirective beam towards its [`Region`], minus what
//! taps over the stacked windows can predict of that path's output from the
//! sound that does not arrive as the region's would. The taps are solved
//! from statistics of the stacked windows ([`Stacked`], from
//! [`crate::sidelobe_noise::SidelobeNoise`] or built from figures held
//! elsewhere). With nothing learned a beam is its fixed path. It learns
//! nothing itself, and is as good as the statistics it is handed. Channels
//! are the layout's microphones, microphone `m` being channel `m`.
//!
//! # The algorithm
//!
//! `M` microphones; `B` frames per block; `T` taps, the current window and
//! `T - 1` past ones; `D = M T`. Bin `k` is `v = k / 2B` cycles per frame.
//! For a region the layout gives each microphone an advance `a_m` in
//! frames and a gain `g_m` ([`Layout::arrivals`]), the [`Calibration`] gives
//! it a response `c_m(v)`, a gain and a phase ([`Calibration::at`]), read
//! over the microphones' root-mean-square gain
//! `ρ(v) = sqrt((1 / M) Σ_m |c_m(v)|^2)` as `r_m(v) = c_m(v) / ρ(v)`, and the
//! steering vector is `d_m = r_m(v) g_m exp(+2 pi i v a_m)`. A gain common to
//! every microphone changes nothing, and a beam's output is the source as a
//! microphone of the array's root-mean-square response would record it.
//!
//! **The calibration.** Everything is said of the raw channels: the fixed
//! path's model field is `r_m conj(r_n) sinc(2 v t_mn)` with the known places
//! steered as the region is, and `e` below is the calibrated `d`'s
//! direction, so what is blocked is what arrives as the region's sound would
//! on the microphones as the calibration states them. The statistics are of
//! the raw channels and are read as they are. The weights are designed and
//! applied at every bin `0..=B`, and the output's bins `0` and `B` are taken
//! at their real parts, so at `v = 0` and `v = 1/2` the beam realises the
//! real part of what the calibration makes of the weights. Its frequencies
//! are cycles per frame of the microphones' clock at its nominal rate.
//! [`SidelobeBeams::set_calibration`] computes no weights: the stage keeps
//! no statistics, so the calibration is what each beam's next
//! [`SidelobeBeams::set_beam`] reads.
//!
//! **Windows.** The stage cuts its input into blocks of `B` frames on a grid
//! anchored at the first span after construction or [`SidelobeBeams::lost`],
//! makes each block's transform as [`crate::spectrum`] defines it, and from
//! two consecutive blocks' spectra the window of the two under the Hann
//! taper `h[n] = 1/2 - 1/2 cos(pi n / B)`, `n = 0..2B`, by the same code
//! [`crate::sidelobe_noise::SidelobeNoise`] makes its windows with. Entry
//! `j M + m` of the stacked vector `x(t)[k]` is microphone `m` of window
//! `t - j`. A block before the anchor, and a window before it, are zeros.
//!
//! **The fixed path.** `q[k]` are the superdirective beam's weights at `v`,
//! designed against the diffuse field plus a source of `known_power` at each
//! known place, at the least loading `1e-4` raised until the white noise gain
//! meets `min_white_noise_gain * L`, `L` the level towards the region as
//! [`crate::superdirective`] states it, the matched weights where no loading
//! does; `q^H d = 1`, with `d` from the responses over `ρ`. They are the
//! weights of
//! [`crate::mvdr::MvdrBeams`] with nothing learned, applied to windows and
//! not realised as a filter.
//!
//! **The taps.** Per bin, with `Phi` the statistics' covariance of order
//! `D`, `e = d / |d|`:
//!
//! ```text
//! P  = I_M - e e^H                  removes what arrives as the region's sound would
//! P~ = diag(P, …, P)                the same on each of the T windows
//! E q = (q, 0, …, 0)                the fixed path: q on the current window
//!
//! A = P~ Phi P~
//! delta = max(loading tr(A) / ((M - 1) T), f32::EPSILON tr(Phi))
//! r = P~ Phi E q
//! v = (A + delta I)^-1 r
//! w = E q - v
//! ```
//!
//! `v` minimises `(E q - v)^H Phi (E q - v) + delta |v|^2` over the `v` that
//! reach nothing of the region, and lies there: so `w_0^H d = 1` on the
//! current window and `w_j^H d = 0` on each past one. The solution does not
//! depend on a basis of the blocked space, and none is computed. `A + delta I`
//! is factored by a complex Cholesky in `f64`. The loading is never under
//! `f32::EPSILON` of the bin's whole power, so statistics that are a
//! covariance rounded to `f32`, no part of a value of which is under
//! `f32::MIN_POSITIVE` in size unless it is zero, factor whatever their
//! blocked part. That floor is the greater of the two only where the blocked
//! part is under `(M - 1) T f32::EPSILON / loading` of the whole, 37.5 dB
//! under at the tested setting. A bin takes the fixed path
//! alone where the statistics are not used: none were handed, they have
//! folded fewer than `settled` stretches, or `tr(A)` is not above zero.
//!
//! **The output.** Per window `t`, `Y(t)[k] = sum_a conj(w_a[k]) x_a(t)[k]`;
//! `y_t` is its real `2B`-point inverse transform, bins `0` and `B` taken at
//! their real parts, over blocks `t - 1` and `t`; block `b` of the output is
//! `y_b[B + i] + y_{b+1}[i]`, `i = 0..B`. No second taper: the analysis
//! tapers of the two windows that cover a block sum to 1, so a fixed path
//! that is a pure delay gives the input delayed.
//!
//! **Indices.** Output frame `n` of a beam is what the layout's centre would
//! hear of a source at its region at frame `n`, at the level of the
//! microphone nearest it. Block `b` is written once block `b + 1` is
//! consumed, the first block written being the anchor's: **timing** `lag`
//! is `2B - 1` and `context` is `T B`, the frames of input an output frame
//! may depend on before it.
//!
//! # Refreshing
//!
//! [`SidelobeBeams::set_beam`] computes a beam's weights from what it is
//! handed and applies them from the next window made. The two windows that
//! cover a block then carry the old weights and the new, and the block is
//! their sum under the tapers: a change is spread over one block, with no
//! step and no need of [`SidelobeBeams::lost`]. Nothing checks that the
//! statistics were learned for the beam's region, on its layout, or on
//! this stage's block grid: statistics of another place hold this place's
//! talker.
//!
//! **A beam over a past span** `[s, e)` of microphones glue has retained: a
//! fresh state, or any state after [`SidelobeBeams::lost`];
//! [`SidelobeBeams::set_beam`] with the statistics of the caller's choice;
//! [`SidelobeBeams::process`] over `[s - T B, e)` and then
//! [`SidelobeBeams::lost`]; the frames `[s, e)` of what is written. The first
//! `T B` frames written are from windows that reach before the span.
//!
//! # The tested setting
//!
//! `block` 256, `taps` 5, `loading` 0.01, `settled` 4,
//! `min_white_noise_gain` 0.1, `known_places` 4, `known_power` 1, on
//! statistics learned at [`crate::sidelobe_noise`]'s tested setting. On four
//! microphones 1.54 frames apart, `lag` 511 frames, 32 ms at a nominal
//! 16 kHz.
//!
//! # On recorded rooms
//!
//! The tested setting, read on recordings of a line of four microphones
//! 33 mm apart in two furnished rooms, the sources loudspeakers in the room:
//! a synthesised voice reading short commands, each a wake phrase and a
//! command, alone or with an interferer from another place. Two plays of
//! about 70 s of each recording, the block transform, the statistics stage
//! and the beam started afresh at each play, one target and one beam at the
//! voice's angle. Each beam's power over 312.5 to 4000 Hz, over the blocks
//! in which neither source, the voice alone, the interferer alone or both
//! sounded, after the first 5 s of a play, against that of a
//! [`crate::superdirective::SuperdirectiveBeams`] at the same angle
//! (`half_width` 64, least white noise gain 0.1), in dB.
//!
//! **At the wake**, each command's start taken for a wake: `Hold` for the
//! stretches that hold a command; at each command, when the stretch `delay`
//! after the last stretch wholly before it completes,
//! [`crate::sidelobe_noise::SidelobeNoise::learned`] to
//! [`SidelobeBeams::set_beam`] and then
//! [`crate::sidelobe_noise::SidelobeNoise::refuse_waiting`]; the weights
//! applied from 19 blocks before the command to the next command's, by a
//! second run over the retained microphones. Each play's levels:
//!
//! | recording | neither | voice alone | interferer alone | both |
//! |---|---|---|---|---|
//! | voice alone at 98°, room A | −1.5 / −1.5 | −0.5 / −0.5 | | |
//! | voice alone at 139°, room B | −1.8 / −1.8 | +1.0 / +1.0 | | |
//! | voice at 98° and pink noise at its level from 32°, room A | −0.2 / −0.5 | | −3.9 / −4.1 | −0.7 / −0.8 |
//! | voice at 98° and a second voice about 4 dB under it from 32°, room A | 0.0 / −0.6 | +0.1 / −0.2 | −3.0 / −2.0 | −0.5 / −0.4 |
//! | voice at 139° and a second voice about 5 dB under it from 66°, room B | −0.4 / −1.0 | +0.9 / +0.9 | −3.2 / −2.2 | +0.2 / +0.6 |
//! | voice at 98° and recorded music from 32°, room A | −0.3 / −0.2 | | −5.2 / −5.5 | −1.9 / −1.6 |
//!
//! **Heard through a transcriber.** Each command, cut from one raw
//! microphone and from each beam with 32 ms either side, went to Whisper's
//! small model at temperature 0, and the words were compared with English
//! normalisation. "No word" is [`crate::sidelobe_noise::Word::Gate`]
//! throughout and the weights designed again every 32 blocks; "learns
//! everything" is that with every stretch accepted and `delay` 0. Word
//! errors of 256 words per recording:
//!
//! | recording | raw microphone | superdirective | 1 tap, at the wake | 5 taps, at the wake | 5 taps, no word | learns everything |
//! |---|---|---|---|---|---|---|
//! | voice alone, room A | 5 | 2 | 4 | 3 | 7 | 97 |
//! | voice alone, room B | 10 | 9 | 2 | 7 | 9 | 91 |
//! | voice and pink noise | 232 | 54 | 38 | 12 | 14 | 89 |
//! | voice and a second voice, room A | 403 | 77 | 43 | 8 | 23 | 134 |
//! | voice and a second voice, room B | 275 | 62 | 27 | 12 | 23 | 114 |
//! | voice and recorded music | 59 | 25 | 17 | 8 | 9 | 116 |
//! | all six | 984 | 229 | 131 | 50 | 85 | 641 |
//!
//! - **With an interferer**, at five taps at the wake, 40 errors of 1024
//!   words against the superdirective beam's 218; the interferer alone came
//!   out 2.0 to 5.5 dB under the superdirective beam's.
//! - **With the voice alone**, 10 errors of 512 against 11. Over every
//!   recording, the voice alone came out between 0.5 dB under and 1.0 dB
//!   over the superdirective beam's.
//! - **With no word from the caller**, 85 errors against 229: the gate and
//!   the delay alone keep enough of the voice out.
//! - **What statistics of the talker cost.** Learning everything on the
//!   recordings of the voice alone gives statistics of that voice alone, and
//!   a beam at it takes it 2.6 to 4.4 dB down and garbles 91 and 97 words of
//!   256. With the gate and no word, the voice alone came out 1.2 dB under
//!   at the worst.
//! - **The weights.** On these recordings the least `1 / sum |w|^2` of any
//!   bin of any beam set at the wake or with no word was 0.0024, and 0.0015
//!   learning everything, against the fixed path's floor of 0.1.
//! - **A target 8° off.** The voice alone at 98°, room A, with the target
//!   and the beam at 90°: the voice alone 0.5 dB under the superdirective
//!   beam at 98°, as with both at 98°; 2 word errors of 128 against 1.
//!
//! **A harder recording, with a wake detector's word only.** A recording of
//! the same line in a furnished room, of commands at 98° and a second voice
//! from 32° throughout, four plays of about two minutes, run as a caller
//! with a wake detector and nothing else: `Gate` throughout; when the
//! stretch that holds a command's wake phrase's end completes, `learned` to
//! `set_beam`, `refuse_waiting` and `Hold` to the command's end; the weights
//! applied from 19 blocks before the command to the next command's. Word
//! errors of the commands, 128 words a play:
//!
//! | play | superdirective | [`crate::mvdr::MvdrBeams`] | 1 tap | 5 taps | 5 taps, every stretch accepted |
//! |---|---|---|---|---|---|
//! | the voice speaks other sentences 1.5 s before each command | 45 | 42 | 38 | 4 | 41 |
//! | the voice speaks without a break between commands | 17 | 23 | 27 | 20 | 68 |
//! | gaps of varied length | 37 | 36 | 20 | 4 | 195 |
//! | the voice speaks only the commands | 21 | 25 | 14 | 2 | 1 |
//! | all four, of 512 | 120 | 126 | 99 | 30 | 305 |
//!
//! The play on which the voice speaks without a break is where the gate
//! fails: the statistics then hold that voice, the beam loses 1.5 dB of it,
//! and it reads 20 errors against the superdirective beam's 17. A caller's
//! `Hold` is the remedy; no word but the wake's was given here. Without the
//! gate it reads 41, 68 and 195 errors on the three plays on which the
//! voice speaks between commands.
//!
//! **Beside [`crate::mvdr::MvdrBeams`].** At one tap this beam is an MVDR
//! beam on windows of two blocks under a taper; `MvdrBeams` is an MVDR beam
//! on single blocks realised as a short filter per microphone. On the twelve
//! plays above, each on its own statistics stage at its tested setting and
//! `MvdrBeams` designed again every 32 blocks, the canceller at one tap at
//! the wake took the interferer alone 1.1 to 2.6 dB under the superdirective
//! beam's, where `MvdrBeams` read between 0.6 dB under and 0.3 dB over, and
//! read 131 word errors of 1536 against 195. On statistics taken in one
//! batch from the blocks of a play's first half in which the interferer
//! sounded alone, and read over its second half, the interferer alone in dB
//! against the superdirective beam:
//!
//! | recording | `MvdrBeams` | this beam, 1 tap |
//! |---|---|---|
//! | voice and a second voice, room A | −0.2 | −1.3 |
//! | voice and a second voice, room B | 0.0 | −1.8 |
//! | voice and recorded music, room A | −0.4 | −2.2 |
//!
//! The canceller at one tap took the interferer further down on every
//! recording, on learned statistics and on these. Per second for one beam
//! at a nominal 16 kHz: `MvdrBeams`' filters, 8.6 million multiply-adds;
//! this beam at one tap, 64 thousand complex multiply-adds, and 62.5 blocks
//! each of four transforms and one inverse transform of 512 points (at five
//! taps, 0.32 million complex multiply-adds). Choose this beam to take an
//! interferer down. Choose `MvdrBeams` for what only it does: a lag of 67
//! frames against this beam's 511 at the tested setting, and statistics
//! ([`crate::noise::NoiseStatistics`]) that learn a place bin by bin while
//! the talker speaks, from the detector's marks and a list of watched
//! places, in 16 complex values a bin and target on four microphones.
//!
//! # Limits
//!
//! - It passes its region at gain 1 through the current window and nothing
//!   of it through past ones, as far as the layout's model of the region
//!   holds. What does not arrive as the model says, the talker's
//!   reflections, is cancelled where the statistics hold it: it is as good as
//!   its statistics, and as its region.
//! - Its white noise gain is not bounded below the fixed path's. Noise
//!   independent in each microphone is amplified in the bins where the taps
//!   grow; `loading` is what a caller raises against it. It moves the taps
//!   only where its share is the greater of the two terms of `delta`, which a
//!   greater `loading` makes true further down. Where the blocked part is
//!   under that, the taps are set by the floor and are not small: they can
//!   be hundreds of times the fixed path's norm where the blocked part is
//!   60 dB under the whole, and fall from there with the blocked part.
//!   Statistics built from a model and not from sound should hold the noise
//!   of the microphones they will be run on: statistics that say the
//!   microphones have none are answered with taps that amplify it.
//! - More taps cost where a source reaches the microphones from one direction
//!   only, since there is more to estimate from the same stretches.
//! - A known place is in the fixed path only: the taps do not read it.
//! - Its output depends on where the stream was cut into blocks, in what
//!   remains of the noise and not in what passes the fixed path. On
//!   generated signals, a talker at the region and an interferer with
//!   eight later arrivals, two grids 37 to 128 frames apart give outputs
//!   that differ by a signal 45 to 48 dB under the output with the fixed
//!   path alone, and 17 to 22 dB under it with weights learned from the
//!   interferer: about the level of what the taps leave of the interferer,
//!   which is as low on either grid and is not the same waveform.
//! - At one tap it is an MVDR beam on windows of two blocks under a taper.
//!
//! # Cost and memory
//!
//! - Per block: `M` transforms of `2B` points; per beam `(B + 1) D` complex
//!   multiply-adds and one inverse transform of `2B` points. At the tested
//!   setting 5 140 multiply-adds a block for one beam, 0.32 million a second
//!   at a nominal 16 kHz.
//! - [`SidelobeBeams::set_beam`]: per bin, the fixed path (the superdirective
//!   beam's loading rule at order `M`), the projection of a `D` by `D`
//!   matrix, one factoring of order `D` and one solve: of the order of
//!   `D^3 / 3 + 6 D^2` complex multiply-adds, about 1.3 million for the 257
//!   bins at the tested setting. It grows as `(M T)^3`; it is not per-frame
//!   work.
//! - Memory, allocated in [`SidelobeBeams::new`] and never after: per
//!   microphone a block of frames and `T + 1` blocks of `B + 1` complex
//!   values; per beam `(B + 1) D` complex weights and `B` frames; the design's
//!   working space, a `D` by `D` matrix and a few vectors in `f64` and
//!   `(B + 1) D` complex weights; the calibration, `8 M P` bytes at `P` grid
//!   points.
//!
//! # Clocks
//!
//! One input stream, so one clock: every microphone channel is a channel of
//! it. The layout's frames per metre is frames of that clock at its nominal
//! rate, per metre, copied at construction. The output is on that clock and
//! epoch, frame `n` the layout centre's frame `n`. `lag`, `context` and
//! `block` are frames of that clock; the stage reads no rate. The block grid
//! is anchored at the first span after construction or
//! [`SidelobeBeams::lost`], and the frames before the anchor are taken as
//! zero. The statistics handed to [`SidelobeBeams::set_beam`] are on no
//! clock: they are taken as learned from windows of two blocks of `block`
//! frames of the microphones' stream, and nothing can check that they were,
//! nor that their blocks lay on this stage's grid. `set_beam` takes effect
//! by the order of calls, at the next window, at no stated index.
//! [`SidelobeBeams::lost`] is for any frames the stage will not be given, a
//! loss of known length or a break alike, and takes no index.

use crate::array::{ArrivalError, Layout};
use crate::beam_design::{Placing, Weights, cholesky, substitute};
use crate::calibration::{Calibration, Mismatch};
use crate::complex64::{add, conj, sub, times};
use crate::fft::Fft;
use crate::region::Region;
use crate::sidelobe_noise::Stacked;
use crate::spectrum::{Complex, block_transform};
use crate::stage_io::{all_finite, copy_from};
use crate::windows::{packed, window};
use brenn_stage::{
    Cursor, FrameSink, FrameSource, Span, SpanError, Timing, check_held, check_room, write_with,
};
use std::fmt;

/// The range of [`SidelobeConfig::block`].
const MIN_BLOCK: usize = 16;
const MAX_BLOCK: usize = 32768;
/// The most [`SidelobeConfig::taps`].
const MAX_TAPS: usize = 16;
/// The range of [`SidelobeConfig::loading`].
const MIN_LOADING: f32 = 1e-4;
const MAX_LOADING: f32 = 100.0;
/// The most [`SidelobeConfig::known_places`].
const MAX_KNOWN_PLACES: usize = 16;
/// The greatest [`SidelobeConfig::known_power`].
const MAX_KNOWN_POWER: f32 = 100.0;

/// How [`SidelobeBeams`] designs its beams. There is no default; the tested
/// setting is in the [module documentation](self).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SidelobeConfig {
    /// `B`, frames per block of the microphones' clock: a power of two,
    /// `16..=32768`.
    pub block: usize,
    /// `T`, the current window and the `T - 1` before it: `1..=16`.
    pub taps: usize,
    /// The taps' loading against the blocked sound's mean power, and never
    /// under `f32::EPSILON` of the statistics' whole power: within
    /// `[1e-4, 100]`.
    pub loading: f32,
    /// The least count of stretches at which statistics are used: at least
    /// 1.
    pub settled: u32,
    /// The floor on the fixed path's white noise gain, relative to the level
    /// towards the region as [`crate::superdirective`] states it: within
    /// `(0, 1]`.
    pub min_white_noise_gain: f32,
    /// The most known noise places one [`SidelobeBeams::set_beam`] may name:
    /// `0..=16`.
    pub known_places: usize,
    /// The power of each known noise place in the fixed path's model field,
    /// against the diffuse field's 1: within `[0, 100]`.
    pub known_power: f32,
}

/// Why [`SidelobeBeams`] refused its configuration, an operation or its
/// input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SidelobeError {
    /// No region was given.
    NoRegions,
    /// [`SidelobeConfig::block`] is not a power of two within `16..=32768`.
    Block,
    /// [`SidelobeConfig::taps`] is not within `1..=16`.
    Taps,
    /// [`SidelobeConfig::loading`] is not within `[1e-4, 100]`.
    Loading,
    /// [`SidelobeConfig::settled`] is 0.
    Settled,
    /// [`SidelobeConfig::min_white_noise_gain`] is not within `(0, 1]`.
    MinWhiteNoiseGain,
    /// [`SidelobeConfig::known_places`] is more than 16.
    KnownPlaces,
    /// [`SidelobeConfig::known_power`] is not within `[0, 100]`.
    KnownPower,
    /// Twice the layout's reach is more than a quarter of a block.
    LayoutTooWide,
    /// A calibration of `got` microphones on a layout of `expected`.
    CalibrationMics { expected: usize, got: usize },
    /// A calibration at `got` grid points where the stage's is at
    /// `expected`.
    CalibrationPoints { expected: usize, got: usize },
    /// The layout refused the region of beam `beam`.
    Region { beam: usize, error: ArrivalError },
    /// A buffer cannot be counted in a `usize` or the allocator refuses it.
    Allocation,
    /// Beam `beam` was named where there are `beams`.
    BeamOutOfRange { beam: usize, beams: usize },
    /// `given` known places where at most `most` may be named.
    TooManyKnown { given: usize, most: usize },
    /// The layout refused known place `index`.
    Known { index: usize, error: ArrivalError },
    /// Statistics of blocks of `got` frames where the beams' are `expected`.
    StatisticsBlock { expected: usize, got: usize },
    /// Statistics of `got` microphones where the layout has `expected`.
    StatisticsMics { expected: usize, got: usize },
    /// Statistics of `got` taps where the beams have `expected`.
    StatisticsTaps { expected: usize, got: usize },
    /// Bin `bin` of the statistics, which is used, holds a value that is not
    /// finite or a power below zero, or does not factor once loaded.
    Statistics { bin: usize },
    /// The microphones have `got` channels where the layout has `expected`.
    MicCount { expected: usize, got: usize },
    /// The output has `got` channels where the stage writes `expected`.
    OutputCount { expected: usize, got: usize },
    /// A span does not continue, the microphones do not hold it, or the
    /// output has no room for the frames to be written: indices of the
    /// microphones' clock.
    Span(SpanError),
    /// A microphone sample is NaN or infinite.
    NonFinite,
}

impl fmt::Display for SidelobeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use SidelobeError as E;
        match self {
            E::NoRegions => write!(f, "no region was given"),
            E::Block => write!(
                f,
                "a block that is not a power of two of {MIN_BLOCK} to {MAX_BLOCK} frames"
            ),
            E::Taps => write!(f, "taps not 1 to {MAX_TAPS}"),
            E::Loading => write!(
                f,
                "the loading is not within [{MIN_LOADING}, {MAX_LOADING}]"
            ),
            E::Settled => write!(f, "statistics settled at no stretches"),
            E::MinWhiteNoiseGain => write!(f, "the white noise gain floor is not within (0, 1]"),
            E::KnownPlaces => write!(f, "more than {MAX_KNOWN_PLACES} known places"),
            E::KnownPower => write!(
                f,
                "the known places' power is not within [0, {MAX_KNOWN_POWER}]"
            ),
            E::LayoutTooWide => write!(f, "the layout is too wide for the block"),
            E::CalibrationMics { expected, got } => write!(
                f,
                "a calibration of {got} microphones where there are {expected}"
            ),
            E::CalibrationPoints { expected, got } => write!(
                f,
                "a calibration at {got} grid points where the stage's is at {expected}"
            ),
            E::Region { beam, error } => write!(f, "beam {beam}'s region: {error}"),
            E::Allocation => write!(f, "the beams' buffers cannot be allocated"),
            E::BeamOutOfRange { beam, beams } => write!(f, "beam {beam} where there are {beams}"),
            E::TooManyKnown { given, most } => {
                write!(f, "{given} known places where at most {most} may be named")
            }
            E::Known { index, error } => write!(f, "known place {index}: {error}"),
            E::StatisticsBlock { expected, got } => write!(
                f,
                "statistics of blocks of {got} frames where the beams' are {expected}"
            ),
            E::StatisticsMics { expected, got } => write!(
                f,
                "statistics of {got} microphones where the layout has {expected}"
            ),
            E::StatisticsTaps { expected, got } => {
                write!(
                    f,
                    "statistics of {got} taps where the beams have {expected}"
                )
            }
            E::Statistics { bin } => write!(
                f,
                "bin {bin} of the statistics is not finite, holds a power below zero or does not factor"
            ),
            E::MicCount { expected, got } => write!(
                f,
                "{got} microphone channels where the layout has {expected}"
            ),
            E::OutputCount { expected, got } => {
                write!(f, "{got} output channels where there are {expected}")
            }
            E::Span(error) => error.fmt(f),
            E::NonFinite => write!(f, "a sample is not finite"),
        }
    }
}

impl std::error::Error for SidelobeError {}

impl From<Mismatch> for SidelobeError {
    fn from(m: Mismatch) -> Self {
        match m {
            Mismatch::Mics { expected, got } => Self::CalibrationMics { expected, got },
            Mismatch::Points { expected, got } => Self::CalibrationPoints { expected, got },
        }
    }
}

impl From<SpanError> for SidelobeError {
    fn from(error: SpanError) -> SidelobeError {
        SidelobeError::Span(error)
    }
}

/// Sidelobe cancellers towards regions, consumed in spans of the
/// microphones' frames. The algorithm, the tested setting, the limits, the
/// cost and the clocks are in the [module documentation](self).
///
/// **State.** Each beam's weights, kept until [`SidelobeBeams::set_beam`]
/// computes them again; the stage keeps no statistics and no known places.
/// A clone continues as the original would. Nothing is allocated after
/// [`SidelobeBeams::new`]. It has no saved form. It emits no message.
#[derive(Clone, Debug)]
pub struct SidelobeBeams {
    config: SidelobeConfig,
    mics: usize,
    regions: Vec<Region>,
    design: Weights,
    fft: Fft,
    cursor: Cursor,
    /// The first frame of the grid, and the frames consumed since.
    anchor: u64,
    consumed: u64,
    /// The block being filled, microphone `m` at `m * B`.
    lines: Vec<f32>,
    /// The last whole block's spectra, microphone `m` at `m * (B + 1)`.
    previous: Vec<Complex>,
    /// One channel's block spectrum.
    spectrum: Vec<Complex>,
    /// The last `T` windows, window `t` at `(t % T) * M (B + 1)`, microphone
    /// `m` then bin `k` within.
    windows: Vec<Complex>,
    /// A `2B`-point transform's working space.
    scratch: Vec<Complex>,
    /// Per beam, at `b * D (B + 1)`, its weights: entry `a` of the stack at
    /// bin `k` at `a * (B + 1) + k`.
    weights: Vec<Complex>,
    /// Per beam, at `b * B`, the second half of its last window's output.
    tails: Vec<f32>,
    /// [`SidelobeBeams::set_beam`]'s working space: the weights being
    /// computed, laid out as one beam's; the `D` by `D` matrix, row after
    /// row; the right-hand side; the fixed path's weights and the unit
    /// steering vector at one bin.
    pending: Vec<Complex>,
    matrix: Vec<[f64; 2]>,
    rhs: Vec<[f64; 2]>,
    fixed: Vec<[f64; 2]>,
    unit: Vec<[f64; 2]>,
}

/// `len` copies of `value`, or [`SidelobeError::Allocation`].
fn buffer<T: Clone>(len: Option<usize>, value: T) -> Result<Vec<T>, SidelobeError> {
    crate::buffer::sized(len, value).ok_or(SidelobeError::Allocation)
}

impl SidelobeBeams {
    /// One beam per region of `regions`, in that order, over `layout`'s
    /// microphones as `calibration` states them, each with nothing learned
    /// and no known place: its fixed path. Nothing consumed. `layout` and
    /// `calibration` are copied. A caller with no calibration to state hands
    /// [`Calibration::identity`]`(layout.mics(), 2)`; one that will hand
    /// [`SidelobeBeams::set_calibration`] a calibration at `P` points builds
    /// the stage with one at `P`.
    ///
    /// Refuses, in this order: an empty `regions`; each configuration field
    /// out of its range, in the order of the fields; a layout whose reach,
    /// doubled, is more than a quarter of the block; a calibration of other
    /// microphones than the layout's; a region [`Layout::arrivals`]
    /// refuses, reported with the beam's index; a buffer the allocator
    /// refuses or whose size does not fit a `usize`. The fixed path's
    /// working space is allocated before the regions are placed with it, so
    /// an allocator that refuses it is reported first.
    pub fn new(
        layout: &Layout,
        calibration: &Calibration,
        regions: &[Region],
        config: SidelobeConfig,
    ) -> Result<SidelobeBeams, SidelobeError> {
        use SidelobeError as E;
        if regions.is_empty() {
            return Err(E::NoRegions);
        }
        let c = &config;
        if !(c.block.is_power_of_two() && (MIN_BLOCK..=MAX_BLOCK).contains(&c.block)) {
            return Err(E::Block);
        }
        if !(1..=MAX_TAPS).contains(&c.taps) {
            return Err(E::Taps);
        }
        if !(MIN_LOADING..=MAX_LOADING).contains(&c.loading) {
            return Err(E::Loading);
        }
        if c.settled == 0 {
            return Err(E::Settled);
        }
        if !(c.min_white_noise_gain > 0.0 && c.min_white_noise_gain <= 1.0) {
            return Err(E::MinWhiteNoiseGain);
        }
        if c.known_places > MAX_KNOWN_PLACES {
            return Err(E::KnownPlaces);
        }
        if !(0.0..=MAX_KNOWN_POWER).contains(&c.known_power) {
            return Err(E::KnownPower);
        }
        if !layout.fits_block(c.block) {
            return Err(E::LayoutTooWide);
        }
        calibration.of_mics(layout.mics())?;
        let mut design = Weights::new(layout, calibration, c.min_white_noise_gain, c.known_places)
            .ok_or(E::Allocation)?;
        for (beam, region) in regions.iter().enumerate() {
            design
                .place_alone(region)
                .map_err(|error| E::Region { beam, error })?;
        }
        let (mics, block, beams) = (layout.mics(), c.block, regions.len());
        let bins = block + 1;
        let order = mics * c.taps;
        let per_beam = order.checked_mul(bins);
        let mut kept = Vec::new();
        kept.try_reserve_exact(beams).map_err(|_| E::Allocation)?;
        kept.extend_from_slice(regions);
        let mut stage = SidelobeBeams {
            config,
            mics,
            regions: kept,
            design,
            fft: Fft::try_new(2 * block).ok_or(E::Allocation)?,
            cursor: Cursor::new(),
            anchor: 0,
            consumed: 0,
            lines: buffer(mics.checked_mul(block), 0.0)?,
            previous: buffer(mics.checked_mul(bins), Complex::ZERO)?,
            spectrum: buffer(Some(bins), Complex::ZERO)?,
            windows: buffer(order.checked_mul(bins), Complex::ZERO)?,
            scratch: buffer(Some(2 * block), Complex::ZERO)?,
            weights: buffer(per_beam.and_then(|n| n.checked_mul(beams)), Complex::ZERO)?,
            tails: buffer(block.checked_mul(beams), 0.0)?,
            pending: buffer(per_beam, Complex::ZERO)?,
            matrix: buffer(order.checked_mul(order), [0.0; 2])?,
            rhs: buffer(Some(order), [0.0; 2])?,
            fixed: buffer(Some(mics), [0.0; 2])?,
            unit: buffer(Some(mics), [0.0; 2])?,
        };
        for (beam, region) in regions.iter().enumerate() {
            stage
                .set_beam(beam, region, None, &[])
                .expect("a placed region with nothing learned is designed");
        }
        Ok(stage)
    }

    /// The count of beams.
    pub fn beams(&self) -> usize {
        self.regions.len()
    }

    /// Each beam's region, in the order of the beams, in the layout's
    /// frame.
    pub fn regions(&self) -> &[Region] {
        &self.regions
    }

    /// `lag`, `2B - 1`, and `context`, `T B`, frames of the microphones'
    /// clock, as the [module documentation](self) states them.
    pub fn timing(&self) -> Timing {
        let block = self.config.block as u64;
        Timing {
            lag: 2 * block - 1,
            context: self.config.taps as u64 * block,
        }
    }

    /// Computes beam `beam`'s weights for `region`, in the layout's frame,
    /// from the statistics `noise` and the places `known` holds noise
    /// sources at, and applies them from the next window made. `None` is
    /// nothing learned: the fixed path alone, with a null towards each known
    /// place. The fixed path is designed against the model field with the
    /// known places; the taps are then solved in every bin where the
    /// statistics are used, which is every bin where they have folded at
    /// least [`SidelobeConfig::settled`] stretches and the blocked part of
    /// their covariance has a trace above zero. Each call is a whole design
    /// from what it is handed. A caller that sets a beam at a talker does not
    /// name that talker's place in `known`.
    ///
    /// Refuses, in this order and changing nothing: a `beam` not below
    /// [`SidelobeBeams::beams`]; a region [`Layout::arrivals`] refuses;
    /// more known places than [`SidelobeConfig::known_places`]; a known place
    /// the layout refuses, with its index; statistics of another block,
    /// another count of microphones or another count of taps; and
    /// statistics a bin of which, being used, holds a value that is not
    /// finite or a power (an entry of the diagonal) below zero, or does not
    /// factor once loaded. Allocates nothing. It takes
    /// effect by the order of calls, at no stated index.
    pub fn set_beam(
        &mut self,
        beam: usize,
        region: &Region,
        noise: Option<Stacked<'_>>,
        known: &[Region],
    ) -> Result<(), SidelobeError> {
        use SidelobeError as E;
        let beams = self.beams();
        if beam >= beams {
            return Err(E::BeamOutOfRange { beam, beams });
        }
        self.design
            .place(region, known, f64::from(self.config.known_power))
            .map_err(|refusal| match refusal {
                Placing::Region(error) => E::Region { beam, error },
                Placing::TooManyKnown { given, most } => E::TooManyKnown { given, most },
                Placing::Known { index, error } => E::Known { index, error },
            })?;
        if let Some(noise) = noise {
            let SidelobeConfig { block, taps, .. } = self.config;
            if noise.block() != block {
                return Err(E::StatisticsBlock {
                    expected: block,
                    got: noise.block(),
                });
            }
            if noise.mics() != self.mics {
                return Err(E::StatisticsMics {
                    expected: self.mics,
                    got: noise.mics(),
                });
            }
            if noise.taps() != taps {
                return Err(E::StatisticsTaps {
                    expected: taps,
                    got: noise.taps(),
                });
            }
        }
        let used = noise.filter(|n| n.stretches() >= self.config.settled);
        let bins = self.config.block + 1;
        for k in 0..bins {
            self.bin(k, used)?;
        }
        let size = self.pending.len();
        self.weights[beam * size..(beam + 1) * size].copy_from_slice(&self.pending);
        self.regions[beam] = *region;
        Ok(())
    }

    /// The calibration the next [`SidelobeBeams::set_beam`] designs with. A
    /// beam not designed since the last [`SidelobeBeams::set_calibration`]
    /// runs as designed under the calibration before it.
    pub fn calibration(&self) -> &Calibration {
        self.design.calibration()
    }

    /// Replaces the calibration each beam's next [`SidelobeBeams::set_beam`]
    /// designs with, and changes no weight: the stage keeps no statistics
    /// and no known places, so it cannot design a beam again by itself, and
    /// each beam runs as designed under the calibration before it until its
    /// own next [`SidelobeBeams::set_beam`]. The windows and tails are kept.
    /// Allocates nothing. Refuses, changing nothing, a calibration of other
    /// microphones than the layout's and one at other grid points than the
    /// stage's. It takes effect by the order of calls, at no stated index.
    pub fn set_calibration(&mut self, calibration: &Calibration) -> Result<(), SidelobeError> {
        self.design.set_calibration(calibration)?;
        Ok(())
    }

    /// Consumes `span` of `mics`, one channel per microphone of the layout,
    /// continuing from the last span consumed, and writes to `out`, one
    /// channel per beam in the order of the regions, every block whose
    /// next block is now consumed. Returns the span written: it starts where
    /// the last one ended, or at the anchor; a call that writes nothing
    /// returns the empty span at the frame it would write next. A span of no
    /// frames returns at once, having checked and changed nothing.
    ///
    /// Refuses, in this order and before anything changes: microphones of
    /// other than the layout's count of channels, an output of other than
    /// [`SidelobeBeams::beams`] channels, a span that does not start where
    /// the last one ended (unless it is the first since construction or
    /// [`SidelobeBeams::lost`]), a source that does not hold the span, an
    /// output without room for the frames to be written, and a sample in the
    /// span that is not finite.
    pub fn process(
        &mut self,
        mics: &(impl FrameSource<f32> + ?Sized),
        span: Span,
        out: &mut (impl FrameSink<f32> + ?Sized),
    ) -> Result<Span, SidelobeError> {
        use SidelobeError as E;
        if span.is_empty() {
            let next = self.next_written(span.start());
            return Ok(Span::new(next, next).expect("an empty span"));
        }
        if mics.channels() != self.mics {
            return Err(E::MicCount {
                expected: self.mics,
                got: mics.channels(),
            });
        }
        if out.channels() != self.beams() {
            return Err(E::OutputCount {
                expected: self.beams(),
                got: out.channels(),
            });
        }
        self.cursor.check(span)?;
        check_held(mics, span)?;
        let block = self.config.block as u64;
        let consumed = if self.cursor.anchored() {
            self.consumed
        } else {
            0
        };
        let before = (consumed / block).saturating_sub(1);
        let after = ((consumed + span.len()) / block).saturating_sub(1);
        let written = Span::from_len(self.next_written(span.start()), (after - before) * block)
            .expect("the frames written end within the span");
        check_room(out, written)?;
        if !all_finite(mics, self.mics, span) {
            return Err(E::NonFinite);
        }

        if !self.cursor.anchored() {
            self.anchor = span.start();
            self.consumed = 0;
        }
        let block = self.config.block;
        let mut at = span.start();
        while at < span.end() {
            let fill = (self.consumed % block as u64) as usize;
            let take = ((block - fill) as u64).min(span.end() - at);
            let piece = Span::from_len(at, take).expect("a piece within the span");
            for m in 0..self.mics {
                let line = &mut self.lines[m * block..(m + 1) * block];
                copy_from(mics, m, piece, &mut line[fill..fill + take as usize]);
            }
            self.consumed += take;
            at += take;
            if self.consumed.is_multiple_of(block as u64) {
                self.complete(out, u64::MAX);
            }
        }
        self.cursor.advance(span);
        Ok(written)
    }

    /// States a discontinuity: frames after the last frame consumed that the
    /// stage will not be given, a loss of known length or a break alike. It
    /// takes no index. The frames waiting, at most `2B - 1`, are written to
    /// `out` at their own indices with the frames that never came taken as
    /// zero, and belong to the side before the discontinuity; their span is
    /// returned, empty when none waited. Every window and tail is cleared and
    /// the next span consumed anchors the stage at whatever index it starts.
    /// The weights are kept. Called twice, or before anything is consumed, it
    /// writes nothing.
    ///
    /// Refuses an output of other than [`SidelobeBeams::beams`] channels, and
    /// an output without room for the waiting frames, before anything
    /// changes.
    pub fn lost(
        &mut self,
        out: &mut (impl FrameSink<f32> + ?Sized),
    ) -> Result<Span, SidelobeError> {
        if out.channels() != self.beams() {
            return Err(SidelobeError::OutputCount {
                expected: self.beams(),
                got: out.channels(),
            });
        }
        let end = self.cursor.end();
        let written =
            Span::new(self.next_written(end), end).expect("the waiting frames end the input");
        check_room(out, written)?;
        let block = self.config.block;
        while self.next_written(end) < end {
            let fill = (self.consumed % block as u64) as usize;
            for m in 0..self.mics {
                self.lines[m * block + fill..(m + 1) * block].fill(0.0);
            }
            self.consumed += (block - fill) as u64;
            self.complete(out, end);
        }
        self.previous.fill(Complex::ZERO);
        self.windows.fill(Complex::ZERO);
        self.tails.fill(0.0);
        self.consumed = 0;
        self.cursor.lost();
        Ok(written)
    }

    /// The frame written next: the first frame waiting when anchored, else
    /// `start`, where the next span anchors.
    fn next_written(&self, start: u64) -> u64 {
        if self.cursor.anchored() {
            let blocks = self.consumed / self.config.block as u64;
            self.anchor + blocks.saturating_sub(1) * self.config.block as u64
        } else {
            start
        }
    }

    /// Takes the block just filled, the `consumed / B - 1`th since the
    /// anchor: its spectra, its window, and per beam the window's output,
    /// writing the block before it, as much of it as lies before `limit`.
    fn complete(&mut self, out: &mut (impl FrameSink<f32> + ?Sized), limit: u64) {
        let SidelobeConfig { block, taps, .. } = self.config;
        let (mics, bins) = (self.mics, block + 1);
        let t = self.consumed / block as u64 - 1;
        let size = mics * bins;
        let slot = (t % taps as u64) as usize * size;
        for m in 0..mics {
            block_transform(
                &self.fft,
                &mut self.scratch,
                &self.lines[m * block..(m + 1) * block],
                &mut self.spectrum,
            );
            let previous = &mut self.previous[m * bins..(m + 1) * bins];
            window(
                previous,
                &self.spectrum,
                &mut self.windows[slot + m * bins..slot + (m + 1) * bins],
            );
            previous.copy_from_slice(&self.spectrum);
        }
        let order = mics * taps;
        let per_beam = order * bins;
        for b in 0..self.beams() {
            let weights = &self.weights[b * per_beam..(b + 1) * per_beam];
            let y = &mut self.scratch[..bins];
            y.fill(Complex::ZERO);
            for j in 0..taps.min(t as usize + 1) {
                let at = ((t - j as u64) % taps as u64) as usize * size;
                for m in 0..mics {
                    let w = &weights[(j * mics + m) * bins..(j * mics + m + 1) * bins];
                    let x = &self.windows[at + m * bins..at + (m + 1) * bins];
                    for ((y, w), x) in y.iter_mut().zip(w).zip(x) {
                        *y = y.add(w.conj().mul(*x));
                    }
                }
            }
            self.scratch[0].im = 0.0;
            self.scratch[block].im = 0.0;
            for k in 1..block {
                self.scratch[2 * block - k] = self.scratch[k].conj();
            }
            self.fft.inverse(&mut self.scratch);
            let tail = &mut self.tails[b * block..(b + 1) * block];
            if t >= 1 {
                let start = self.anchor + (t - 1) * block as u64;
                let len = (block as u64).min(limit - start);
                let span = Span::from_len(start, len).expect("a block within the input");
                let scratch = &self.scratch;
                write_with(out, b, span, |i| tail[i] + scratch[i].re);
            }
            for (x, y) in tail.iter_mut().zip(&self.scratch[block..]) {
                *x = y.re;
            }
        }
    }

    /// The weights at bin `k` into `pending`: the fixed path for the
    /// region and known places held, and where `noise` is handed the taps
    /// from its bin `k`.
    fn bin(&mut self, k: usize, noise: Option<Stacked<'_>>) -> Result<(), SidelobeError> {
        let SidelobeConfig { block, taps, .. } = self.config;
        let (mics, bins) = (self.mics, block + 1);
        self.design.model(k as f64 / (2 * block) as f64);
        self.fixed.copy_from_slice(self.design.chosen());
        self.design.unit_steering(&mut self.unit);
        let order = mics * taps;
        let put = |pending: &mut [Complex], a: usize, [re, im]: [f64; 2]| {
            pending[a * bins + k] = Complex::new(re as f32, im as f32);
        };
        for a in 0..order {
            let w = if a < mics { self.fixed[a] } else { [0.0; 2] };
            put(&mut self.pending, a, w);
        }
        let Some(noise) = noise else {
            return Ok(());
        };
        if !self.taps(noise.covariance(k)) {
            return Err(SidelobeError::Statistics { bin: k });
        }
        for a in 0..order {
            let [vr, vi] = self.rhs[a];
            let [qr, qi] = if a < mics { self.fixed[a] } else { [0.0; 2] };
            let w = [qr - vr, qi - vi];
            if !((w[0] as f32).is_finite() && (w[1] as f32).is_finite()) {
                return Err(SidelobeError::Statistics { bin: k });
            }
            put(&mut self.pending, a, w);
        }
        Ok(())
    }

    /// Solves the taps `v` into `rhs` for the covariance `covariance`, the
    /// upper triangle of order `D`, with the fixed path in `fixed` and the
    /// unit steering vector in `unit`. Leaves `rhs` zero where `tr(A)` is not
    /// above zero; returns `false` where a value is not finite, a power on
    /// the diagonal is below zero or the loaded matrix does not factor.
    fn taps(&mut self, covariance: &[Complex]) -> bool {
        let (mics, taps) = (self.mics, self.config.taps);
        let order = mics * taps;
        let matrix = &mut self.matrix;
        let mut power = 0.0;
        for a in 0..order {
            for b in a..order {
                let x = covariance[packed(order, a, b)];
                if !x.is_finite() || (a == b && x.re < 0.0) {
                    return false;
                }
                let (re, im) = (f64::from(x.re), f64::from(x.im));
                if a == b {
                    power += re;
                    matrix[a * order + a] = [re, 0.0];
                } else {
                    matrix[a * order + b] = [re, im];
                    matrix[b * order + a] = [re, -im];
                }
            }
        }
        // r = P~ Phi E q.
        for (a, r) in self.rhs.iter_mut().enumerate() {
            let row = &matrix[a * order..a * order + mics];
            *r = row
                .iter()
                .zip(&self.fixed)
                .fold([0.0; 2], |sum, (&x, &q)| add(sum, times(x, q)));
        }
        for block in self.rhs.chunks_exact_mut(mics) {
            project(block, &self.unit);
        }
        // A = P~ Phi P~: each row's blocks, then each column's.
        for row in matrix.chunks_exact_mut(order) {
            for block in row.chunks_exact_mut(mics) {
                // A row times P is the projection of its conjugate.
                for x in block.iter_mut() {
                    *x = conj(*x);
                }
                project(block, &self.unit);
                for x in block.iter_mut() {
                    *x = conj(*x);
                }
            }
        }
        for c in 0..order {
            for j in 0..taps {
                let mut s = [0.0; 2];
                for (r, &e) in self.unit.iter().enumerate() {
                    s = add(s, times(conj(e), matrix[(j * mics + r) * order + c]));
                }
                for (r, &e) in self.unit.iter().enumerate() {
                    let x = &mut matrix[(j * mics + r) * order + c];
                    *x = sub(*x, times(e, s));
                }
            }
        }
        let trace: f64 = (0..order).map(|a| matrix[a * order + a][0]).sum();
        // Every value read is finite, so the trace is not NaN.
        if trace <= 0.0 {
            self.rhs.fill([0.0; 2]);
            return true;
        }
        // The loading is never under f32::EPSILON of the bin's whole power:
        // statistics within half that, in spectral norm, of a covariance then
        // factor whatever their blocked part, rounding to f32 included.
        let delta = (f64::from(self.config.loading) * trace / ((mics - 1) * taps) as f64)
            .max(f64::from(f32::EPSILON) * power);
        for a in 0..order {
            matrix[a * order + a][0] += delta;
        }
        if !cholesky(matrix, order) {
            return false;
        }
        substitute(matrix, order, &mut self.rhs);
        true
    }
}

/// `x - e (e^H x)` in place: what of `x` does not lie along the unit `e`.
fn project(x: &mut [[f64; 2]], e: &[[f64; 2]]) {
    let s = x
        .iter()
        .zip(e)
        .fold([0.0; 2], |s, (&x, &e)| add(s, times(conj(e), x)));
    for (x, &e) in x.iter_mut().zip(e) {
        *x = sub(*x, times(e, s));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::Arrival;
    use crate::region::Cone;
    use crate::sidelobe_noise::{SidelobeNoise, SidelobeNoiseConfig, Word};
    use crate::spectrum::{BlockTransform, BlockTransformConfig, Spectra};
    use crate::superdirective::{SuperdirectiveBeams, SuperdirectiveConfig};
    use crate::test_signals::{
        LATER, MISMATCH_DELAYS, MISMATCH_GAINS, Noise, SCALE, STREAM, arrivals, arriving_wave, at,
        bits, gain_and_delay, identity, in_plane, late, mismatch, mismatch_delays, power_db,
        run_stage, test_array, tested_sidelobe_noise_config, views, white, with_noise,
    };
    use crate::windows::triangle;
    use brenn_stage::{Message, Planar, PlanarMut};
    use std::f64::consts::PI;

    const BLOCK: usize = 256;
    const TESTED: SidelobeConfig = SidelobeConfig {
        block: BLOCK,
        taps: 5,
        loading: 0.01,
        settled: 4,
        min_white_noise_gain: 0.1,
        known_places: 4,
        known_power: 1.0,
    };
    /// 312.5 to 4000 Hz at a nominal 16 kHz, in cycles per frame.
    const BAND: (f64, f64) = (10.0 / 512.0, 128.0 / 512.0);

    fn line() -> Layout {
        test_array().layout(SCALE).unwrap()
    }

    /// Three microphones at the corners of a triangle in the plane `z = 0`.
    fn triangle_layout() -> Layout {
        Layout::new(
            &[[-0.02, -0.01, 0.0], [0.02, -0.01, 0.0], [0.0, 0.025, 0.0]],
            SCALE,
        )
        .unwrap()
    }

    /// What `beams` writes for `mics` consumed as one span from frame 0.
    fn render(beams: &mut SidelobeBeams, mics: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (outputs, lag, len) = (beams.beams(), beams.timing().lag, mics[0].len() as u64);
        let (first, out) = run_stage(
            outputs,
            lag,
            mics,
            (0, len),
            (len, u64::MAX),
            |s, span, o| beams.process(s, span, o),
        );
        assert_eq!(first, 0);
        out
    }

    /// Beam `beam`'s weight on entry `a` of the stack at bin `k`.
    fn weight(beams: &SidelobeBeams, beam: usize, a: usize, k: usize) -> Complex {
        let bins = beams.config.block + 1;
        let per_beam = beams.mics * beams.config.taps * bins;
        beams.weights[beam * per_beam + a * bins + k]
    }

    /// The superdirective weights and steering vector for `region` at bin
    /// `k` of blocks of [`BLOCK`], with `known` places at `TESTED`'s power.
    fn fixed(layout: &Layout, region: &Region, known: &[Region], k: usize) -> Weights {
        calibrated_fixed(layout, &identity(layout.mics()), region, known, k)
    }

    /// [`fixed`] with the microphones as `calibration` states them.
    fn calibrated_fixed(
        layout: &Layout,
        calibration: &Calibration,
        region: &Region,
        known: &[Region],
        k: usize,
    ) -> Weights {
        let mut design = Weights::new(layout, calibration, 0.1, 4).unwrap();
        design.place(region, known, 1.0).unwrap();
        design.model(k as f64 / (2 * BLOCK) as f64);
        design
    }

    /// Statistics on `mics` microphones and `taps` taps written in code:
    /// per bin `G G^H + I / 2`, `G` of order `D` with parts uniform in
    /// `[-1, 1)`, packed.
    fn by_hand(mics: usize, taps: usize, seed: u64) -> Vec<Complex> {
        let order = mics * taps;
        let mut noise = Noise(seed);
        let mut out = Vec::new();
        for _ in 0..=BLOCK {
            let g: Vec<[f64; 2]> = (0..order * order)
                .map(|_| [f64::from(noise.next()), f64::from(noise.next())])
                .collect();
            for a in 0..order {
                for b in a..order {
                    let mut x = (0..order).fold([0.0; 2], |s, c| {
                        add(s, times(g[a * order + c], conj(g[b * order + c])))
                    });
                    if a == b {
                        x = [x[0] + 0.5, 0.0];
                    }
                    out.push(Complex::new(x[0] as f32, x[1] as f32));
                }
            }
        }
        out
    }

    /// Statistics learned from `mics` for a target at `target`: blocks of
    /// [`BLOCK`] through a block transform, every block handed
    /// [`Word::Learn`], no delay, otherwise the statistics' tested setting.
    fn learn(layout: &Layout, target: &Region, taps: usize, mics: &[Vec<f32>]) -> SidelobeNoise {
        statistics(layout, target, taps, Word::Learn, 0, mics)
    }

    /// Statistics learned from `mics` for a target at `target`: blocks of
    /// [`BLOCK`] through a block transform, every block handed `word`, with
    /// `delay`, otherwise the statistics' tested setting.
    fn statistics(
        layout: &Layout,
        target: &Region,
        taps: usize,
        word: Word,
        delay: usize,
        mics: &[Vec<f32>],
    ) -> SidelobeNoise {
        let config = SidelobeNoiseConfig {
            taps,
            delay,
            ..tested_sidelobe_noise_config()
        };
        let mut stage = SidelobeNoise::new(layout, &identity(layout.mics()), config).unwrap();
        stage.set_target(0, Some(target)).unwrap();
        let mut transform = BlockTransform::new(BlockTransformConfig {
            channels: layout.mics(),
            block: BLOCK,
        })
        .unwrap();
        let views = views(mics);
        let source = Planar::new(STREAM, 0, &views).unwrap();
        let end = (mics[0].len() / BLOCK * BLOCK) as u64;
        transform
            .process(&source, Span::new(0, end).unwrap(), &mut |s: Spectra<
                '_,
            >| {
                stage.process(s, &[word], &mut |_: Message<_>| {}).unwrap();
            })
            .unwrap();
        stage
    }

    /// A flat source in [`BAND`] at `region`, 2^16 frames: what the
    /// layout's centre hears and each microphone's copy.
    fn wave(layout: &Layout, region: &Region, seed: u64) -> (Vec<f32>, Vec<Vec<f32>>) {
        let wave = arriving_wave(&arrivals(layout, region), BAND, 1 << 16, 1.0, seed);
        (wave.centre, wave.mics)
    }

    /// The power of `out` over frames `2048..len`, in dB.
    fn level(out: &[f32], len: usize) -> f64 {
        power_db(&out[2048..len])
    }

    #[test]
    fn with_nothing_learned_the_weights_are_the_fixed_path() {
        for calibration in [identity(4), mismatch()] {
            nothing_learned_is_the_fixed_path(&calibration);
        }
    }

    /// The weights of beams built with `calibration` are the fixed path's,
    /// designed under it, after `new` and after any `set_beam` with nothing
    /// learned.
    fn nothing_learned_is_the_fixed_path(calibration: &Calibration) {
        let layout = line();
        let regions = [at(30.0), at(98.0)];
        let mut beams = SidelobeBeams::new(&layout, calibration, &regions, TESTED).unwrap();
        let order = 4 * TESTED.taps;
        let check = |beams: &SidelobeBeams, known: &[Region], what: &str| {
            for (b, region) in regions.iter().enumerate() {
                for k in 0..=BLOCK {
                    let design = calibrated_fixed(&layout, calibration, region, known, k);
                    for a in 0..order {
                        let want = if a < 4 {
                            let [re, im] = design.chosen()[a];
                            Complex::new(re as f32, im as f32)
                        } else {
                            Complex::ZERO
                        };
                        let got = weight(beams, b, a, k);
                        assert_eq!(
                            (got.re.to_bits(), got.im.to_bits()),
                            (want.re.to_bits(), want.im.to_bits()),
                            "{what}: beam {b}, entry {a}, bin {k}"
                        );
                    }
                }
            }
        };
        check(&beams, &[], "after new");
        for (b, region) in regions.iter().enumerate() {
            beams.set_beam(b, region, None, &[]).unwrap();
        }
        check(&beams, &[], "after set_beam with nothing");
        let statistics = by_hand(4, TESTED.taps, 3);
        let unsettled = Stacked::new(BLOCK, 4, TESTED.taps, &statistics, TESTED.settled - 1);
        let zeros = vec![Complex::ZERO; (BLOCK + 1) * triangle(order)];
        let empty = Stacked::new(BLOCK, 4, TESTED.taps, &zeros, TESTED.settled);
        for (noise, what) in [(unsettled, "unsettled"), (empty, "zeros")] {
            for (b, region) in regions.iter().enumerate() {
                beams
                    .set_beam(b, region, Some(noise.unwrap()), &[at(150.0)])
                    .unwrap();
            }
            check(&beams, &[at(150.0)], what);
        }
    }

    #[test]
    fn statistics_with_a_power_below_zero_are_refused_changing_nothing() {
        let layout = line();
        let order = 4 * TESTED.taps;
        let per_bin = triangle(order);
        let valid = by_hand(4, TESTED.taps, 5);
        let mut beams =
            SidelobeBeams::new(&layout, &identity(layout.mics()), &[at(30.0)], TESTED).unwrap();
        let noise = |values| Stacked::new(BLOCK, 4, TESTED.taps, values, TESTED.settled).unwrap();
        beams
            .set_beam(0, &at(30.0), Some(noise(&valid)), &[])
            .unwrap();
        let all_bits = |beams: &SidelobeBeams| -> Vec<(u32, u32)> {
            beams
                .weights
                .iter()
                .map(|w| (w.re.to_bits(), w.im.to_bits()))
                .collect()
        };
        let before = all_bits(&beams);
        // One entry of bin 40's diagonal below zero, the rest of the bin's
        // trace keeping the blocked part's above zero.
        let mut one = valid.clone();
        one[40 * per_bin + packed(order, 3, 3)].re = -1e-3;
        // Every value negated, as by a sign error in transit.
        let negated: Vec<Complex> = valid.iter().map(|x| Complex::new(-x.re, -x.im)).collect();
        for (values, bin, what) in [(&one, 40, "one entry"), (&negated, 0, "negated")] {
            assert!(
                matches!(
                    beams.set_beam(0, &at(98.0), Some(noise(values)), &[at(150.0)]),
                    Err(SidelobeError::Statistics { bin: b }) if b == bin
                ),
                "{what}"
            );
            assert_eq!(all_bits(&beams), before, "{what}: the weights changed");
            assert_eq!(beams.regions()[0], at(30.0), "{what}: the region changed");
        }
        // The fixed path placed for the refused call is placed again.
        let mut fresh =
            SidelobeBeams::new(&layout, &identity(layout.mics()), &[at(30.0)], TESTED).unwrap();
        fresh
            .set_beam(0, &at(30.0), Some(noise(&valid)), &[])
            .unwrap();
        beams
            .set_beam(0, &at(30.0), Some(noise(&valid)), &[])
            .unwrap();
        assert_eq!(all_bits(&beams), all_bits(&fresh));
    }

    /// Statistics in which every sound arrives as `region`'s would: per
    /// bin `I_T ⊗ d d^H`, `d` the layout's steering vector, computed in
    /// `f64` and each value rounded to `f32`, packed.
    fn along(layout: &Layout, region: &Region) -> Vec<Complex> {
        let (mics, taps) = (layout.mics(), TESTED.taps);
        let order = mics * taps;
        let mut out = vec![Complex::ZERO; (BLOCK + 1) * triangle(order)];
        for k in 0..=BLOCK {
            let design = fixed(layout, region, &[], k);
            let d = design.steering_vector();
            let bin = &mut out[k * triangle(order)..(k + 1) * triangle(order)];
            for a in 0..order {
                for b in a..order {
                    if a / mics == b / mics {
                        let [re, im] = times(d[a % mics], conj(d[b % mics]));
                        bin[packed(order, a, b)] = Complex::new(re as f32, im as f32);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn statistics_with_no_blocked_part_give_about_the_fixed_path() {
        let layout = line();
        let order = 4 * TESTED.taps;
        let regions = [at(30.0), at(60.0), at(98.0)];
        let statistics: Vec<Vec<Complex>> = regions.iter().map(|l| along(&layout, l)).collect();
        let mut beams = Vec::new();
        let mut results = Vec::new();
        for (region, values) in regions.iter().zip(&statistics) {
            let noise = Stacked::new(BLOCK, 4, TESTED.taps, values, TESTED.settled).unwrap();
            let mut b =
                SidelobeBeams::new(&layout, &identity(layout.mics()), &[*region], TESTED).unwrap();
            results.push(b.set_beam(0, region, Some(noise), &[]));
            beams.push(b);
        }
        assert!(results.iter().all(Result::is_ok), "{results:?}");
        for ((b, region), degrees) in beams.iter().zip(&regions).zip([30, 60, 98]) {
            let mut reference =
                SidelobeBeams::new(&layout, &identity(layout.mics()), &[*region], TESTED).unwrap();
            reference.set_beam(0, region, None, &[]).unwrap();
            let mut most: f64 = 0.0;
            for k in 0..=BLOCK {
                let (mut apart, mut norm) = (0.0, 0.0);
                for a in 0..order {
                    let (w, w0) = (weight(b, 0, a, k), weight(&reference, 0, a, k));
                    let (re, im) = (w.re - w0.re, w.im - w0.im);
                    apart += f64::from(re).powi(2) + f64::from(im).powi(2);
                    norm += f64::from(w0.norm_sqr());
                }
                most = most.max((apart / norm).sqrt());
            }
            assert!(
                most <= 0.1,
                "{degrees} degrees: the taps at {most:.4} of the fixed path's norm"
            );
            assert_location_passes(b, &layout, region, &format!("{degrees} degrees"));
        }
    }

    #[test]
    fn statistics_that_do_not_factor_once_loaded_are_refused_changing_nothing() {
        let layout = line();
        let order = 4 * TESTED.taps;
        let per_bin = triangle(order);
        let mut identity = vec![Complex::ZERO; (BLOCK + 1) * per_bin];
        for k in 0..=BLOCK {
            for a in 0..order {
                identity[k * per_bin + packed(order, a, a)] = Complex::new(1.0, 0.0);
            }
        }
        // Bin 40's first window has eigenvalues 5, -3, 1 and 1: powers of 1,
        // Hermitian, and not a covariance. At a region that is a direction
        // the blocked part's trace is between 13 and 17 and its least
        // eigenvalue at most -1, far below any loading.
        let mut broken = identity.clone();
        broken[40 * per_bin + packed(order, 0, 1)] = Complex::new(4.0, 0.0);
        let valid = by_hand(4, TESTED.taps, 5);
        let noise = |values| Stacked::new(BLOCK, 4, TESTED.taps, values, TESTED.settled).unwrap();
        let calibration = crate::test_signals::identity(layout.mics());
        let mut beams = SidelobeBeams::new(&layout, &calibration, &[at(30.0)], TESTED).unwrap();
        beams
            .set_beam(0, &at(30.0), Some(noise(&valid)), &[])
            .unwrap();
        let before: Vec<(u32, u32)> = beams
            .weights
            .iter()
            .map(|w| (w.re.to_bits(), w.im.to_bits()))
            .collect();
        for degrees in [30.0, 60.0, 98.0] {
            assert_eq!(
                beams.set_beam(0, &at(degrees), Some(noise(&broken)), &[]),
                Err(SidelobeError::Statistics { bin: 40 }),
                "{degrees} degrees"
            );
            let after: Vec<(u32, u32)> = beams
                .weights
                .iter()
                .map(|w| (w.re.to_bits(), w.im.to_bits()))
                .collect();
            assert_eq!(after, before, "{degrees} degrees: the weights changed");
            assert_eq!(beams.regions()[0], at(30.0), "{degrees} degrees");
        }
        beams
            .set_beam(0, &at(98.0), Some(noise(&identity)), &[])
            .unwrap();
    }

    #[test]
    fn with_nothing_learned_it_reads_as_the_superdirective_beam() {
        let layout = line();
        let config = SuperdirectiveConfig {
            half_width: 64,
            min_white_noise_gain: 0.1,
        };
        let (centre, talker) = wave(&layout, &at(98.0), 21);
        let (_, interferer) = wave(&layout, &at(30.0), 22);
        let len = centre.len() - 2 * BLOCK;
        for (mics, what) in [(&talker, "the region"), (&interferer, "30 degrees")] {
            let mut reference =
                SuperdirectiveBeams::new(&layout, &identity(4), &[at(98.0)], config).unwrap();
            let lag = reference.timing().lag;
            let n = mics[0].len() as u64;
            let (_, want) = run_stage(1, lag, mics, (0, n), (n, u64::MAX), |s, span, o| {
                reference.process(s, span, o)
            });
            let mut beams =
                SidelobeBeams::new(&layout, &identity(layout.mics()), &[at(98.0)], TESTED).unwrap();
            let got = render(&mut beams, mics);
            let apart = level(&got[0], len) - level(&want[0], len);
            assert!(apart.abs() <= 0.2, "{what}: {apart:.3} dB apart");
        }
        let mut beams =
            SidelobeBeams::new(&layout, &identity(layout.mics()), &[at(98.0)], TESTED).unwrap();
        let passed = level(&render(&mut beams, &talker)[0], len) - level(&centre, len);
        assert!(passed.abs() <= 0.1, "the region at {passed:.3} dB");
    }

    #[test]
    fn a_stated_delay_or_gain_is_undone_with_nothing_learned() {
        let layout = line();
        let (centre, talker) = wave(&layout, &at(98.0), 23);
        let len = centre.len() - 2 * BLOCK;
        let out = |calibration: &Calibration, mics: &[Vec<f32>]| {
            let mut beams = SidelobeBeams::new(&layout, calibration, &[at(98.0)], TESTED).unwrap();
            level(&render(&mut beams, mics)[0], len)
        };
        let baseline = out(&identity(4), &talker);
        let late_talker = late(&talker, &[1.0; 4], &MISMATCH_DELAYS);
        let stated = out(&gain_and_delay(&[1.0; 4], &mismatch_delays()), &late_talker) - baseline;
        let unstated = out(&identity(4), &late_talker) - baseline;
        assert!(stated.abs() <= 0.2, "stated: {stated:.3} dB apart");
        assert!(unstated.abs() > 0.2, "not stated: {unstated:.3} dB apart");
        let gains = MISMATCH_GAINS;
        let passed = out(
            &gain_and_delay(&gains, &[0.0; 4]),
            &late(&talker, &gains, &[0; 4]),
        ) - level(&centre, len);
        assert!(passed.abs() <= 0.1, "the region at {passed:.3} dB");
    }

    /// Solves `a x = b` for `a` of order `n`, row after row, by elimination
    /// with partial pivoting.
    fn eliminate(n: usize, mut a: Vec<[f64; 2]>, mut b: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
        let size = |x: [f64; 2]| x[0].hypot(x[1]);
        let divide = |x: [f64; 2], y: [f64; 2]| {
            let s = y[0] * y[0] + y[1] * y[1];
            let [re, im] = times(x, conj(y));
            [re / s, im / s]
        };
        for c in 0..n {
            let p = (c..n)
                .max_by(|&i, &j| size(a[i * n + c]).total_cmp(&size(a[j * n + c])))
                .unwrap();
            for j in 0..n {
                a.swap(c * n + j, p * n + j);
            }
            b.swap(c, p);
            for r in c + 1..n {
                let f = divide(a[r * n + c], a[c * n + c]);
                for j in c..n {
                    a[r * n + j] = sub(a[r * n + j], times(f, a[c * n + j]));
                }
                b[r] = sub(b[r], times(f, b[c]));
            }
        }
        for r in (0..n).rev() {
            let mut s = b[r];
            for j in r + 1..n {
                s = sub(s, times(a[r * n + j], b[j]));
            }
            b[r] = divide(s, a[r * n + r]);
        }
        b
    }

    #[test]
    fn the_taps_are_the_solve_through_an_orthonormal_basis() {
        let layout = triangle_layout();
        let (mics, taps) = (3, 2);
        let order = mics * taps;
        let config = SidelobeConfig { taps, ..TESTED };
        let region = in_plane(70.0);
        let statistics = by_hand(mics, taps, 9);
        let noise = Stacked::new(BLOCK, mics, taps, &statistics, TESTED.settled).unwrap();
        let mut beams =
            SidelobeBeams::new(&layout, &identity(layout.mics()), &[region], config).unwrap();
        beams.set_beam(0, &region, Some(noise), &[]).unwrap();
        for k in [1, 40, 128, 200, BLOCK] {
            let design = fixed(&layout, &region, &[], k);
            let q = design.chosen();
            let d = design.steering_vector();
            let norm = d
                .iter()
                .map(|x| x[0] * x[0] + x[1] * x[1])
                .sum::<f64>()
                .sqrt();
            let e: Vec<[f64; 2]> = d.iter().map(|x| [x[0] / norm, x[1] / norm]).collect();
            // An orthonormal basis of what e does not reach: Gram-Schmidt on
            // the columns of I - e e^H, keeping mics - 1.
            let mut basis: Vec<Vec<[f64; 2]>> = Vec::new();
            for c in 0..mics {
                let mut v: Vec<[f64; 2]> = (0..mics)
                    .map(|r| {
                        let p = times(e[r], conj(e[c]));
                        if r == c {
                            [1.0 - p[0], -p[1]]
                        } else {
                            [-p[0], -p[1]]
                        }
                    })
                    .collect();
                for u in &basis {
                    let s = u
                        .iter()
                        .zip(&v)
                        .fold([0.0; 2], |s, (&u, &v)| add(s, times(conj(u), v)));
                    for (v, &u) in v.iter_mut().zip(u) {
                        *v = sub(*v, times(u, s));
                    }
                }
                let n = v
                    .iter()
                    .map(|x| x[0] * x[0] + x[1] * x[1])
                    .sum::<f64>()
                    .sqrt();
                if n > 1e-6 && basis.len() < mics - 1 {
                    basis.push(v.iter().map(|x| [x[0] / n, x[1] / n]).collect());
                }
            }
            // B~, D by (M - 1) T, block-diagonal.
            let width = (mics - 1) * taps;
            let mut big = vec![[0.0; 2]; order * width];
            for j in 0..taps {
                for (i, u) in basis.iter().enumerate() {
                    for (m, &x) in u.iter().enumerate() {
                        big[(j * mics + m) * width + j * (mics - 1) + i] = x;
                    }
                }
            }
            let packed_bin = noise.covariance(k);
            let phi = |a: usize, b: usize| {
                let x = if a <= b {
                    packed_bin[packed(order, a, b)]
                } else {
                    packed_bin[packed(order, b, a)].conj()
                };
                [f64::from(x.re), f64::from(x.im)]
            };
            // Phi B~ and Phi E q.
            let phi_b: Vec<[f64; 2]> = (0..order * width)
                .map(|i| {
                    let (r, c) = (i / width, i % width);
                    (0..order).fold([0.0; 2], |s, a| {
                        add(s, times(phi(r, a), big[a * width + c]))
                    })
                })
                .collect();
            let phi_q: Vec<[f64; 2]> = (0..order)
                .map(|r| (0..mics).fold([0.0; 2], |s, m| add(s, times(phi(r, m), q[m]))))
                .collect();
            let adjoint = |rows: &dyn Fn(usize) -> [f64; 2], c: usize| {
                (0..order).fold([0.0; 2], |s, a| {
                    add(s, times(conj(big[a * width + c]), rows(a)))
                })
            };
            let mut u: Vec<[f64; 2]> = (0..width * width)
                .map(|i| adjoint(&|a| phi_b[a * width + i % width], i / width))
                .collect();
            let rhs: Vec<[f64; 2]> = (0..width).map(|c| adjoint(&|a| phi_q[a], c)).collect();
            let trace: f64 = (0..width).map(|i| u[i * width + i][0]).sum();
            let power: f64 = (0..order).map(|a| phi(a, a)[0]).sum();
            let delta = (f64::from(TESTED.loading) * trace / ((mics - 1) * taps) as f64)
                .max(f64::from(f32::EPSILON) * power);
            for i in 0..width {
                u[i * width + i][0] += delta;
            }
            let g = eliminate(width, u, rhs);
            for a in 0..order {
                let v = (0..width).fold([0.0; 2], |s, c| add(s, times(big[a * width + c], g[c])));
                let fixed = if a < mics { q[a] } else { [0.0; 2] };
                let want = sub(fixed, v);
                let got = weight(&beams, 0, a, k);
                let error = (f64::from(got.re) - want[0]).hypot(f64::from(got.im) - want[1]);
                assert!(
                    error <= 1e-5,
                    "bin {k}, entry {a}: {got:?} against {want:?}"
                );
            }
        }
    }

    #[test]
    fn learned_weights_pass_the_location_through_the_current_window_only() {
        let layout = line();
        let (_, interferer) = wave(&layout, &at(30.0), 31);
        let heard = with_noise(&interferer, 1e-3, 32);
        let heard: Vec<Vec<f32>> = heard.iter().map(|c| c[..1 << 15].to_vec()).collect();
        for taps in [1, 5] {
            let statistics = learn(&layout, &at(98.0), taps, &heard);
            let noise = statistics.learned(0).unwrap();
            assert!(noise.stretches() >= TESTED.settled);
            let config = SidelobeConfig { taps, ..TESTED };
            let mut beams =
                SidelobeBeams::new(&layout, &identity(layout.mics()), &[at(98.0)], config).unwrap();
            beams.set_beam(0, &at(98.0), Some(noise), &[]).unwrap();
            assert_constraint(&beams, &layout, &at(98.0), &format!("taps {taps}"));
        }
    }

    /// Beam 0's weights pass `region` at gain 1 through the current window
    /// and not at all through a past one, within `1e-4` at every bin, and
    /// more than half the bins have moved off the fixed path.
    fn assert_constraint(beams: &SidelobeBeams, layout: &Layout, region: &Region, what: &str) {
        assert_location_passes(beams, layout, region, what);
        let mut moved = 0;
        for k in 0..=BLOCK {
            let design = fixed(layout, region, &[], k);
            let [qr, qi] = design.chosen()[0];
            let w = weight(beams, 0, 0, k);
            moved += usize::from((f64::from(w.re) - qr).hypot(f64::from(w.im) - qi) > 1e-3);
        }
        assert!(moved > BLOCK / 2, "{what}: {moved} bins moved");
    }

    /// Beam 0's weights pass `region` at gain 1 through the current window
    /// and not at all through a past one, within `1e-4` at every bin.
    fn assert_location_passes(beams: &SidelobeBeams, layout: &Layout, region: &Region, what: &str) {
        let (mics, taps) = (layout.mics(), beams.config.taps);
        for k in 0..=BLOCK {
            let design = fixed(layout, region, &[], k);
            let d = design.steering_vector();
            for j in 0..taps {
                let response = (0..mics).fold([0.0; 2], |s, m| {
                    let w = weight(beams, 0, j * mics + m, k);
                    add(s, times([f64::from(w.re), -f64::from(w.im)], d[m]))
                });
                let want = if j == 0 { 1.0 } else { 0.0 };
                let error = (response[0] - want).hypot(response[1]);
                assert!(error <= 1e-4, "{what}, bin {k}, window {j}: {response:?}");
            }
        }
    }

    /// Beams on the line at 98 degrees with weights from statistics written
    /// in code, and microphones of noise.
    fn learned_beams() -> (SidelobeBeams, Vec<Vec<f32>>) {
        let layout = line();
        let statistics = by_hand(4, TESTED.taps, 41);
        let noise = Stacked::new(BLOCK, 4, TESTED.taps, &statistics, TESTED.settled).unwrap();
        let mut beams = SidelobeBeams::new(
            &layout,
            &identity(layout.mics()),
            &[at(98.0), at(40.0)],
            TESTED,
        )
        .unwrap();
        beams.set_beam(0, &at(98.0), Some(noise), &[]).unwrap();
        let mics = (0..4).map(|m| white(5000, 0.1, 43 + m)).collect();
        (beams, mics)
    }

    #[test]
    fn how_calls_cut_the_frames_changes_nothing() {
        let (beams, mics) = learned_beams();
        let n = mics[0].len() as u64;
        let mut whole = beams.clone();
        let want = render(&mut whole, &mics);
        for (step, most) in [(1000, 37), (97, 13), (256, 256), (1, 1000)] {
            let mut cut = beams.clone();
            let lag = cut.timing().lag;
            let (first, got) = run_stage(2, lag, &mics, (0, n), (step, most), |s, span, o| {
                cut.process(s, span, o)
            });
            assert_eq!(first, 0);
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(bits(g), bits(w), "steps of {step}, pieces of {most}");
            }
        }
    }

    #[test]
    fn a_clone_continues_as_the_original() {
        let (mut beams, mics) = learned_beams();
        let n = mics[0].len() as u64;
        let lag = beams.timing().lag;
        run_stage(2, lag, &mics, (0, 1700), (1700, u64::MAX), |s, span, o| {
            beams.process(s, span, o)
        });
        let mut copy = beams.clone();
        let rest = |stage: &mut SidelobeBeams| {
            run_stage(2, lag, &mics, (1700, n), (n, u64::MAX), |s, span, o| {
                stage.process(s, span, o)
            })
        };
        let (cloned, original) = (rest(&mut copy), rest(&mut beams));
        // Six whole blocks consumed, five written.
        assert_eq!((cloned.0, original.0), (1280, 1280));
        for (a, b) in cloned.1.iter().zip(&original.1) {
            assert_eq!(bits(a), bits(b));
        }
    }

    /// What `beams` writes for `mics[from..to)` and then `lost`, into an
    /// output from frame `from` to `to + 2B`: the spans written and the
    /// output.
    fn then_lost(
        beams: &mut SidelobeBeams,
        mics: &[Vec<f32>],
        from: u64,
        to: u64,
    ) -> (Span, Span, Span, Vec<Vec<f32>>) {
        let views = views(mics);
        let source = Planar::new(STREAM, 0, &views).unwrap();
        let len = (to - from) as usize + 2 * BLOCK;
        let mut out = vec![vec![0.0f32; len]; beams.beams()];
        let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        let mut sink = PlanarMut::new(from, &mut slices).unwrap();
        let written = beams
            .process(&source, Span::new(from, to).unwrap(), &mut sink)
            .unwrap();
        let flushed = beams.lost(&mut sink).unwrap();
        let again = beams.lost(&mut sink).unwrap();
        (written, flushed, again, out)
    }

    #[test]
    fn lost_writes_the_frames_waiting_as_if_zeros_followed() {
        let (beams, mics) = learned_beams();
        for (from, to) in [(0, 1000), (0, 1024), (0, 100), (300, 1324)] {
            let mut stage = beams.clone();
            let (written, flushed, again, out) = then_lost(&mut stage, &mics, from, to);
            let blocks = (to - from) / BLOCK as u64;
            let ends = from + blocks.saturating_sub(1) * BLOCK as u64;
            assert_eq!(
                (written.start(), written.end()),
                (from, ends),
                "{from}..{to}"
            );
            assert_eq!((flushed.start(), flushed.end()), (ends, to), "{from}..{to}");
            assert!(flushed.len() < 2 * BLOCK as u64);
            assert_eq!((again.start(), again.end()), (to, to), "{from}..{to} twice");
            // The same frames followed by zeros, from a clone.
            let padded: Vec<Vec<f32>> = mics
                .iter()
                .map(|c| {
                    let mut c = c[..to as usize].to_vec();
                    c.resize(to as usize + 2 * BLOCK, 0.0);
                    c
                })
                .collect();
            let mut zeros = beams.clone();
            let (_, _, _, want) = then_lost(&mut zeros, &padded, from, to + 2 * BLOCK as u64);
            let range = 0..(to - from) as usize;
            for (g, w) in out.iter().zip(&want) {
                assert_eq!(
                    bits(&g[range.clone()]),
                    bits(&w[range.clone()]),
                    "{from}..{to}"
                );
            }
            // After lost the next span anchors anywhere, as a fresh state.
            let mut fresh = beams.clone();
            let (_, _, _, want) = then_lost(&mut fresh, &mics, 2000, 3000);
            let (_, _, _, got) = then_lost(&mut stage, &mics, 2000, 3000);
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(bits(g), bits(w), "{from}..{to}, then 2000..3000");
            }
        }
        let mut untouched = beams.clone();
        let mut out = vec![vec![0.0f32; 4]; 2];
        let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        let mut sink = PlanarMut::new(0, &mut slices).unwrap();
        assert!(
            untouched.lost(&mut sink).unwrap().is_empty(),
            "before anything"
        );
    }

    #[test]
    fn timing_is_two_blocks_less_one_and_the_taps() {
        let beams = SidelobeBeams::new(&line(), &identity(4), &[at(98.0)], TESTED).unwrap();
        let timing = beams.timing();
        assert_eq!((timing.lag, timing.context), (511, 1280));
    }

    /// The generated chain's length in frames: every source is periodic in
    /// it.
    const CHAIN: usize = 1 << 18;

    /// A source of flat spectrum and random phase, power 1, periodic in
    /// [`CHAIN`] frames.
    fn flat(seed: u64) -> Vec<f32> {
        arriving_wave(&[], (0.0, 0.5), CHAIN, 1.0, seed).centre
    }

    /// `signal`, periodic in its length, a power of two, as heard through
    /// `arrivals`: microphone `m`'s copy is the signal advanced by its
    /// advance, exactly for the signal taken as periodic, at its gain.
    fn arrive(signal: &[f32], arrivals: &[Arrival]) -> Vec<Vec<f32>> {
        let len = signal.len();
        let fft = Fft::new(len);
        let mut spectrum: Vec<Complex> = signal.iter().map(|&x| Complex::new(x, 0.0)).collect();
        fft.forward(&mut spectrum);
        let turned = |k: usize, Arrival { advance, gain }: Arrival| {
            let (sin, cos) = (2.0 * PI * k as f64 * advance / len as f64).sin_cos();
            let (re, im) = (f64::from(spectrum[k].re), f64::from(spectrum[k].im));
            [gain * (re * cos - im * sin), gain * (re * sin + im * cos)]
        };
        arrivals
            .iter()
            .map(|&a| {
                let mut copy = vec![Complex::ZERO; len];
                copy[0] = Complex::new(turned(0, a)[0] as f32, 0.0);
                copy[len / 2] = Complex::new(turned(len / 2, a)[0] as f32, 0.0);
                for k in 1..len / 2 {
                    let [re, im] = turned(k, a);
                    copy[k] = Complex::new(re as f32, im as f32);
                    copy[len - k] = copy[k].conj();
                }
                fft.inverse(&mut copy);
                copy.iter().map(|x| x.re).collect()
            })
            .collect()
    }

    fn add_to(to: &mut [Vec<f32>], from: &[Vec<f32>]) {
        for (a, b) in to.iter_mut().zip(from) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
    }

    /// The generated chain: a talker at the target that sounds in odd
    /// seconds of 16000 frames, an interferer with its `later` arrivals,
    /// sounding throughout or in bursts of `bursts` frames every other
    /// `bursts`, and noise 30 dB under each, independent in each microphone.
    struct Chain {
        /// What the layout's centre hears of the talker, and its microphones.
        talker_centre: Vec<f32>,
        talker: Vec<Vec<f32>>,
        /// What the centre hears of the interferer's first arrival, and its
        /// microphones, every arrival summed.
        interferer_centre: Vec<f32>,
        interferer: Vec<Vec<f32>>,
        /// Both and the noise.
        mics: Vec<Vec<f32>>,
    }

    fn chain(
        layout: &Layout,
        target: &Region,
        interferer: &Region,
        later: &[(f32, f64, f64)],
        bursts: Option<usize>,
    ) -> Chain {
        let talker_centre: Vec<f32> = flat(1)
            .iter()
            .enumerate()
            .map(|(t, &x)| if (t / 16000) % 2 == 1 { x } else { 0.0 })
            .collect();
        let interferer_centre: Vec<f32> = flat(2)
            .iter()
            .enumerate()
            .map(|(t, &x)| match bursts {
                Some(b) if (t / b) % 2 == 1 => 0.0,
                _ => x,
            })
            .collect();
        let talker = arrive(&talker_centre, &arrivals(layout, target));
        let mut heard = arrive(&interferer_centre, &arrivals(layout, interferer));
        for &(angle, late, gain) in later {
            let late: Vec<Arrival> = arrivals(layout, &at(angle))
                .iter()
                .map(|a| Arrival {
                    advance: a.advance - late,
                    gain: a.gain * gain,
                })
                .collect();
            add_to(&mut heard, &arrive(&interferer_centre, &late));
        }
        let mut mics = talker.clone();
        add_to(&mut mics, &heard);
        Chain {
            talker_centre,
            talker,
            interferer_centre,
            interferer: heard,
            mics: with_noise(&mics, 1e-3, 7),
        }
    }

    /// The power of `signal`, a power of two long and taken as periodic, in
    /// [`BAND`], in dB.
    fn band_db(signal: &[f32]) -> f64 {
        let len = signal.len();
        let mut spectrum: Vec<Complex> = signal.iter().map(|&x| Complex::new(x, 0.0)).collect();
        Fft::new(len).forward(&mut spectrum);
        let (low, high) = (
            (BAND.0 * len as f64) as usize,
            (BAND.1 * len as f64) as usize,
        );
        let power: f64 = spectrum[low..=high]
            .iter()
            .map(|x| f64::from(x.re).powi(2) + f64::from(x.im).powi(2))
            .sum();
        10.0 * power.log10()
    }

    /// Beam 0's level in [`BAND`] for `mics`, periodic in their length,
    /// against `centre`'s, in dB: the microphones taken twice and two blocks
    /// more, and the second period of what is written.
    fn through(beams: &SidelobeBeams, mics: &[Vec<f32>], centre: &[f32]) -> f64 {
        let len = mics[0].len();
        let longer: Vec<Vec<f32>> = mics
            .iter()
            .map(|c| c.iter().chain(c).chain(&c[..2 * BLOCK]).copied().collect())
            .collect();
        let out = render(&mut beams.clone(), &longer);
        band_db(&out[0][len..2 * len]) - band_db(centre)
    }

    /// A beam at `target` with the fixed path alone, where `taps` is `None`,
    /// or with `taps` and the statistics a tested statistics stage lends
    /// after the chain's last block, handed no word: the talker's level and
    /// the interferer's, each against its centre.
    fn chain_levels(
        layout: &Layout,
        target: &Region,
        chain: &Chain,
        taps: Option<usize>,
    ) -> (f64, f64) {
        let config = SidelobeConfig {
            taps: taps.unwrap_or(1),
            ..TESTED
        };
        let mut beams =
            SidelobeBeams::new(layout, &identity(layout.mics()), &[*target], config).unwrap();
        if let Some(taps) = taps {
            let learned = statistics(layout, target, taps, Word::Gate, 5, &chain.mics);
            let noise = learned.learned(0).unwrap();
            assert!(noise.stretches() >= TESTED.settled, "taps {taps}");
            beams.set_beam(0, target, Some(noise), &[]).unwrap();
            assert_constraint(&beams, layout, target, &format!("taps {taps}"));
        }
        (
            through(&beams, &chain.talker, &chain.talker_centre),
            through(&beams, &chain.interferer, &chain.interferer_centre),
        )
    }

    #[test]
    fn learned_weights_take_the_interferer_down_and_pass_the_talker() {
        let layout = line();
        let target = at(98.0);
        let cases = [
            ("from one direction", &[][..], None),
            ("with eight later arrivals", &LATER[..], None),
            ("in bursts of 0.3 s", &LATER[..], Some(4800)),
        ];
        for (case, (what, later, bursts)) in cases.into_iter().enumerate() {
            let chain = chain(&layout, &target, &at(30.0), later, bursts);
            let [fixed, one, five] =
                [None, Some(1), Some(5)].map(|taps| chain_levels(&layout, &target, &chain, taps));
            for (talker, beam) in [(fixed.0, "fixed"), (one.0, "1 tap"), (five.0, "5 taps")] {
                assert!(
                    talker.abs() <= 0.1,
                    "{what}, {beam}: the talker at {talker:.3} dB"
                );
            }
            let (under_one, under_five) = (fixed.1 - one.1, fixed.1 - five.1);
            let figures = format!(
                "{what}: fixed path {:.1} dB, 1 tap {:.1} dB, 5 taps {:.1} dB",
                fixed.1, one.1, five.1
            );
            match case {
                0 => assert!(under_one >= 11.0 && under_five >= 5.0, "{figures}"),
                1 => assert!(under_five >= 9.5 && one.1 - five.1 >= 4.0, "{figures}"),
                _ => assert!(under_five >= 9.0, "{figures}"),
            }
        }
    }

    #[test]
    fn on_a_square_an_interferer_opposite_is_taken_down() {
        let layout = Layout::new(
            &[
                [-0.025, -0.025, 0.0],
                [0.025, -0.025, 0.0],
                [0.025, 0.025, 0.0],
                [-0.025, 0.025, 0.0],
            ],
            SCALE,
        )
        .unwrap();
        let target = in_plane(20.0);
        let chain = chain(&layout, &target, &in_plane(200.0), &[], None);
        let [fixed, one, five] =
            [None, Some(1), Some(5)].map(|taps| chain_levels(&layout, &target, &chain, taps));
        for (talker, beam) in [(fixed.0, "fixed"), (one.0, "1 tap"), (five.0, "5 taps")] {
            assert!(talker.abs() <= 0.1, "{beam}: the talker at {talker:.3} dB");
        }
        let figures = format!(
            "fixed path {:.1} dB, 1 tap {:.1} dB, 5 taps {:.1} dB",
            fixed.1, one.1, five.1
        );
        assert!(
            fixed.1 - one.1 >= 10.0 && fixed.1 - five.1 >= 4.5,
            "{figures}"
        );
    }

    #[test]
    fn a_known_place_is_taken_down_by_the_fixed_path() {
        let layout = line();
        let (interferer, talker) = (flat(3), flat(4));
        let heard = arrive(&interferer, &arrivals(&layout, &at(30.0)));
        let wanted = arrive(&talker, &arrivals(&layout, &at(98.0)));
        let levels = |known: &[Region]| {
            let mut beams =
                SidelobeBeams::new(&layout, &identity(layout.mics()), &[at(98.0)], TESTED).unwrap();
            beams.set_beam(0, &at(98.0), None, known).unwrap();
            let passed = through(&beams, &wanted, &talker);
            assert!(
                passed.abs() <= 0.1,
                "{known:?}: the talker at {passed:.3} dB"
            );
            through(&beams, &heard, &interferer)
        };
        let none = levels(&[]);
        let (on, near) = (levels(&[at(30.0)]), levels(&[at(35.0)]));
        let figures = format!("none {none:.1} dB, at 30 degrees {on:.1} dB, at 35 {near:.1} dB");
        assert!(none - on >= 10.0 && none - near >= 7.0, "{figures}");
    }

    #[test]
    fn weights_set_mid_stream_change_the_talker_by_no_step() {
        let layout = line();
        let (_, interferer) = wave(&layout, &at(30.0), 31);
        let heard = with_noise(&interferer, 1e-3, 32);
        let heard: Vec<Vec<f32>> = heard.iter().map(|c| c[..1 << 15].to_vec()).collect();
        let learned = learn(&layout, &at(98.0), TESTED.taps, &heard);
        let (centre, talker) = wave(&layout, &at(98.0), 61);
        let len = talker[0].len() as u64;
        let split = 30000;
        let fresh =
            SidelobeBeams::new(&layout, &identity(layout.mics()), &[at(98.0)], TESTED).unwrap();
        let unchanged = render(&mut fresh.clone(), &talker);
        let mut beams = fresh;
        let lag = beams.timing().lag;
        let (_, mut out) = run_stage(
            1,
            lag,
            &talker,
            (0, split),
            (split, u64::MAX),
            |s, span, o| beams.process(s, span, o),
        );
        beams
            .set_beam(0, &at(98.0), learned.learned(0), &[])
            .unwrap();
        let (_, after) = run_stage(
            1,
            lag,
            &talker,
            (split, len),
            (len, u64::MAX),
            |s, span, o| beams.process(s, span, o),
        );
        out[0].extend(&after[0]);
        assert_ne!(bits(&out[0]), bits(&unchanged[0]), "the weights changed");
        let first = split as usize / BLOCK - 8;
        for b in first..first + 16 {
            let frames = b * BLOCK..(b + 1) * BLOCK;
            let passed = power_db(&out[0][frames.clone()]) - power_db(&centre[frames]);
            assert!(
                passed.abs() <= 0.1,
                "block {b}: the talker at {passed:.3} dB"
            );
        }
    }

    #[test]
    fn where_the_grid_falls_moves_what_remains_of_the_noise_and_little_else() {
        let layout = line();
        let chain = chain(&layout, &at(98.0), &at(30.0), &LATER, None);
        let learned = statistics(&layout, &at(98.0), TESTED.taps, Word::Gate, 5, &chain.mics);
        let fixed =
            SidelobeBeams::new(&layout, &identity(layout.mics()), &[at(98.0)], TESTED).unwrap();
        let mut taps = fixed.clone();
        taps.set_beam(0, &at(98.0), learned.learned(0), &[])
            .unwrap();
        for (beams, bar, what) in [(&fixed, -35.0, "fixed path"), (&taps, -12.0, "learned")] {
            let whole = render(&mut beams.clone(), &chain.mics);
            for shift in [100, 128, 37] {
                let later: Vec<Vec<f32>> = chain.mics.iter().map(|c| c[shift..].to_vec()).collect();
                let moved = render(&mut beams.clone(), &later);
                let a = &whole[0][shift + 4096..shift + 4096 + 200_000];
                let b = &moved[0][4096..4096 + 200_000];
                let apart: Vec<f32> = a.iter().zip(b).map(|(a, b)| a - b).collect();
                let below = power_db(&apart) - power_db(a);
                assert!(
                    below <= bar,
                    "{what}, moved {shift}: apart by {below:.1} dB"
                );
            }
        }
    }

    #[test]
    fn a_past_span_by_the_recipe_is_the_longer_run() {
        let (beams, _) = learned_beams();
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(12000, 0.1, 81 + m)).collect();
        let (s, e) = (5000u64, 9100u64);
        let context = beams.timing().context;
        // `beams` has consumed nothing: each clone is a fresh state with the
        // same weights.
        let past = |from: u64| {
            let (_, _, _, out) = then_lost(&mut beams.clone(), &mics, from, e);
            let start = (s - from) as usize;
            out.iter()
                .map(|c| bits(&c[start..start + (e - s) as usize]))
                .collect::<Vec<_>>()
        };
        let recipe = past(s - context);
        for earlier in [1, 3] {
            assert_eq!(
                past(s - context - earlier * BLOCK as u64),
                recipe,
                "{earlier} blocks earlier"
            );
        }
    }

    #[test]
    fn set_beam_refuses_in_order_and_changes_nothing() {
        let ray = Region::from(Cone::new([1.0, 1.0, 0.0], [1.0, 1.0, 0.0], 0.0, 0.0).unwrap());
        let five = [at(10.0), ray, at(20.0), at(40.0), at(50.0)];
        let two = [at(10.0), ray];
        // Statistics that break every rule from the one named on.
        let with_nan = |mics: usize, taps: usize| {
            let mut values = by_hand(mics, taps, 61);
            values[40 * triangle(mics * taps) + 1] = Complex::new(f32::NAN, 0.0);
            values
        };
        let (wide, three, four, nan) = (
            with_nan(3, 4),
            with_nan(3, 4),
            with_nan(4, 4),
            with_nan(4, TESTED.taps),
        );
        let half = BLOCK / 2;
        let short = &wide[..(half + 1) * triangle(12)];
        fn stacked(
            block: usize,
            mics: usize,
            taps: usize,
            values: &[Complex],
        ) -> Option<Stacked<'_>> {
            Some(Stacked::new(block, mics, taps, values, TESTED.settled).unwrap())
        }
        type Case<'a> = (
            usize,
            Region,
            &'a [Region],
            Option<Stacked<'a>>,
            SidelobeError,
        );
        let cases: Vec<Case> = vec![
            (
                2,
                ray,
                &five,
                stacked(half, 3, 4, short),
                SidelobeError::BeamOutOfRange { beam: 2, beams: 2 },
            ),
            (
                1,
                ray,
                &five,
                stacked(half, 3, 4, short),
                SidelobeError::Region {
                    beam: 1,
                    error: ArrivalError::NotOnePlace,
                },
            ),
            (
                1,
                at(30.0),
                &five,
                stacked(half, 3, 4, short),
                SidelobeError::TooManyKnown { given: 5, most: 4 },
            ),
            (
                1,
                at(30.0),
                &two,
                stacked(half, 3, 4, short),
                SidelobeError::Known {
                    index: 1,
                    error: ArrivalError::NotOnePlace,
                },
            ),
            (
                1,
                at(30.0),
                &[],
                stacked(half, 3, 4, short),
                SidelobeError::StatisticsBlock {
                    expected: BLOCK,
                    got: half,
                },
            ),
            (
                1,
                at(30.0),
                &[],
                stacked(BLOCK, 3, 4, &three),
                SidelobeError::StatisticsMics {
                    expected: 4,
                    got: 3,
                },
            ),
            (
                1,
                at(30.0),
                &[],
                stacked(BLOCK, 4, 4, &four),
                SidelobeError::StatisticsTaps {
                    expected: TESTED.taps,
                    got: 4,
                },
            ),
            (
                1,
                at(30.0),
                &[],
                stacked(BLOCK, 4, TESTED.taps, &nan),
                SidelobeError::Statistics { bin: 40 },
            ),
        ];
        let (fresh, mics) = learned_beams();
        let want = render(&mut fresh.clone(), &mics);
        let mut beams = fresh.clone();
        let weight_bits = |beams: &SidelobeBeams| -> Vec<(u32, u32)> {
            beams
                .weights
                .iter()
                .map(|w| (w.re.to_bits(), w.im.to_bits()))
                .collect()
        };
        for (beam, region, known, noise, error) in cases {
            assert_eq!(beams.set_beam(beam, &region, noise, known), Err(error));
            assert_eq!(beams.regions(), fresh.regions(), "{error:?}");
            assert_eq!(weight_bits(&beams), weight_bits(&fresh), "{error:?}");
        }
        for (g, w) in render(&mut beams, &mics).iter().zip(&want) {
            assert_eq!(bits(g), bits(w));
        }
    }

    #[test]
    fn process_refuses_in_order_and_changes_nothing() {
        let layout = line();
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(800, 0.1, 91 + m)).collect();
        let mut nan = mics.clone();
        nan[2][150] = f32::NAN;
        let mut beams = SidelobeBeams::new(
            &layout,
            &identity(layout.mics()),
            &[at(60.0), at(120.0)],
            TESTED,
        )
        .unwrap();
        let lag = beams.timing().lag;
        run_stage(2, lag, &mics, (0, 100), (100, u64::MAX), |s, span, o| {
            beams.process(s, span, o)
        });
        let clean = beams.clone();
        let span = |from, to| Span::new(from, to).unwrap();
        // Channels, outputs, the span's start, the frames held, the room and
        // the error; the span ends at 700, and the samples hold a NaN.
        let cases: [(usize, usize, u64, usize, usize, SidelobeError); 6] = [
            (
                3,
                3,
                101,
                500,
                10,
                SidelobeError::MicCount {
                    expected: 4,
                    got: 3,
                },
            ),
            (
                4,
                3,
                101,
                500,
                10,
                SidelobeError::OutputCount {
                    expected: 2,
                    got: 3,
                },
            ),
            (
                4,
                2,
                101,
                500,
                10,
                SidelobeError::Span(SpanError::NotContinuous {
                    expected: 100,
                    got: 101,
                }),
            ),
            (
                4,
                2,
                100,
                500,
                10,
                SidelobeError::Span(SpanError::NotHeld {
                    asked: span(100, 700),
                    held: span(0, 500),
                }),
            ),
            (
                4,
                2,
                100,
                800,
                10,
                SidelobeError::Span(SpanError::NoRoom {
                    asked: span(0, 256),
                    room: span(0, 10),
                }),
            ),
            (4, 2, 100, 800, 700, SidelobeError::NonFinite),
        ];
        for (channels, outputs, from, held, room, error) in cases {
            let inputs: Vec<&[f32]> = nan[..channels].iter().map(|c| &c[..held]).collect();
            let source = Planar::new(STREAM, 0, &inputs).unwrap();
            let mut out = vec![vec![7.0f32; room]; outputs];
            let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
            let mut sink = PlanarMut::new(0, &mut slices).unwrap();
            assert_eq!(
                beams.process(&source, span(from, 700), &mut sink),
                Err(error)
            );
            assert!(out.iter().flatten().all(|&y| y == 7.0), "{error:?}");
        }
        let rest = |stage: &mut SidelobeBeams| {
            run_stage(2, lag, &mics, (100, 800), (800, u64::MAX), |s, span, o| {
                stage.process(s, span, o)
            })
        };
        let (got, want) = (rest(&mut beams), rest(&mut clean.clone()));
        assert_eq!(got.0, want.0);
        for (g, w) in got.1.iter().zip(&want.1) {
            assert_eq!(bits(g), bits(w));
        }
    }

    #[test]
    fn new_refuses_in_order() {
        let layout = line();
        let ray = Region::from(Cone::new([1.0, 1.0, 0.0], [1.0, 1.0, 0.0], 0.0, 0.0).unwrap());
        let regions = [at(98.0), ray];
        // Every field out of range; each step puts one right, in the order
        // of the fields, block last to 16, at which the line is too wide.
        let mut config = SidelobeConfig {
            block: 48,
            taps: 17,
            loading: 0.0,
            settled: 0,
            min_white_noise_gain: 0.0,
            known_places: 17,
            known_power: 101.0,
        };
        let calibration = identity(4);
        let refused = |regions: &[Region], config| {
            SidelobeBeams::new(&layout, &calibration, regions, config).unwrap_err()
        };
        assert_eq!(refused(&[], config), SidelobeError::NoRegions);
        type Step = (fn(&mut SidelobeConfig), SidelobeError);
        let steps: [Step; 9] = [
            (|c| c.block = 16, SidelobeError::Block),
            (|c| c.taps = TESTED.taps, SidelobeError::Taps),
            (|c| c.loading = TESTED.loading, SidelobeError::Loading),
            (|c| c.settled = TESTED.settled, SidelobeError::Settled),
            (
                |c| c.min_white_noise_gain = TESTED.min_white_noise_gain,
                SidelobeError::MinWhiteNoiseGain,
            ),
            (
                |c| c.known_places = TESTED.known_places,
                SidelobeError::KnownPlaces,
            ),
            (
                |c| c.known_power = TESTED.known_power,
                SidelobeError::KnownPower,
            ),
            (|c| c.block = 32, SidelobeError::LayoutTooWide),
            (
                |_| {},
                SidelobeError::Region {
                    beam: 1,
                    error: ArrivalError::NotOnePlace,
                },
            ),
        ];
        for (fix, error) in steps {
            if error == SidelobeError::LayoutTooWide {
                // A calibration of other microphones is refused after the
                // layout and before any region.
                let mut fixed = config;
                fix(&mut fixed);
                assert_eq!(
                    SidelobeBeams::new(&layout, &identity(3), &regions, fixed).unwrap_err(),
                    SidelobeError::CalibrationMics {
                        expected: 4,
                        got: 3
                    }
                );
                assert_eq!(
                    SidelobeBeams::new(&layout, &identity(3), &regions, config).unwrap_err(),
                    SidelobeError::LayoutTooWide
                );
            }
            assert_eq!(refused(&regions, config), error);
            fix(&mut config);
        }
        assert!(
            SidelobeBeams::new(&layout, &identity(layout.mics()), &regions[..1], config).is_ok()
        );
        // Each field's edges, the rest as tested.
        let one = [at(98.0)];
        for block in [8, 48, 65536] {
            let c = SidelobeConfig { block, ..TESTED };
            assert_eq!(refused(&one, c), SidelobeError::Block);
        }
        for taps in [0, 17] {
            assert_eq!(
                refused(&one, SidelobeConfig { taps, ..TESTED }),
                SidelobeError::Taps
            );
        }
        for loading in [0.9e-4, 100.1, f32::NAN] {
            let c = SidelobeConfig { loading, ..TESTED };
            assert_eq!(refused(&one, c), SidelobeError::Loading);
        }
        for floor in [0.0, 1.0001, f32::NAN] {
            let c = SidelobeConfig {
                min_white_noise_gain: floor,
                ..TESTED
            };
            assert_eq!(refused(&one, c), SidelobeError::MinWhiteNoiseGain);
        }
        for known_power in [-0.1, 100.1, f32::NAN] {
            let c = SidelobeConfig {
                known_power,
                ..TESTED
            };
            assert_eq!(refused(&one, c), SidelobeError::KnownPower);
        }
        for c in [
            SidelobeConfig {
                loading: 1e-4,
                min_white_noise_gain: 1.0,
                known_power: 0.0,
                known_places: 16,
                taps: 16,
                ..TESTED
            },
            SidelobeConfig {
                loading: 100.0,
                known_power: 100.0,
                known_places: 0,
                settled: 1,
                ..TESTED
            },
        ] {
            assert!(
                SidelobeBeams::new(&layout, &identity(layout.mics()), &one, c).is_ok(),
                "{c:?}"
            );
        }
    }

    /// Every weight of `beams`, by bits.
    fn weight_bits(beams: &SidelobeBeams) -> Vec<[u32; 2]> {
        beams
            .weights
            .iter()
            .map(|w| [w.re.to_bits(), w.im.to_bits()])
            .collect()
    }

    #[test]
    fn a_new_calibration_is_read_at_each_beams_next_design() {
        let layout = line();
        let regions = [at(60.0), at(120.0)];
        let calibration = mismatch();
        let mut told = SidelobeBeams::new(&layout, &identity(4), &regions, TESTED).unwrap();
        let mut built = SidelobeBeams::new(&layout, &calibration, &regions, TESTED).unwrap();
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(4 * BLOCK, 0.1, 641 + m)).collect();
        render(&mut told, &mics);
        let (windows, tails) = (told.windows.clone(), told.tails.clone());
        let before = weight_bits(&told);
        told.set_calibration(&calibration).unwrap();
        assert_eq!(told.calibration(), &calibration);
        assert_eq!(weight_bits(&told), before);
        assert_eq!((&told.windows, &told.tails), (&windows, &tails));
        let noise = by_hand(4, TESTED.taps, 7);
        let stretches = TESTED.settled;
        let stacked = Stacked::new(BLOCK, 4, TESTED.taps, &noise, stretches).unwrap();
        told.set_beam(0, &regions[0], Some(stacked), &[at(10.0)])
            .unwrap();
        built
            .set_beam(0, &regions[0], Some(stacked), &[at(10.0)])
            .unwrap();
        let per_beam = 4 * TESTED.taps * (BLOCK + 1);
        let (got, want) = (weight_bits(&told), weight_bits(&built));
        assert_eq!(got[..per_beam], want[..per_beam]);
        assert_eq!(
            got[per_beam..],
            before[per_beam..],
            "beam 1 waits for its own design"
        );
        assert_ne!(got[..per_beam], before[..per_beam]);
    }

    #[test]
    fn a_calibration_of_another_shape_is_refused_changing_nothing() {
        let layout = line();
        let mut beams = SidelobeBeams::new(&layout, &mismatch(), &[at(98.0)], TESTED).unwrap();
        let untouched = beams.clone();
        assert_eq!(
            beams.set_calibration(&identity(5)),
            Err(SidelobeError::CalibrationMics {
                expected: 4,
                got: 5
            })
        );
        assert_eq!(
            beams.set_calibration(&Calibration::identity(4, 129).unwrap()),
            Err(SidelobeError::CalibrationPoints {
                expected: 2,
                got: 129
            })
        );
        assert_eq!(beams.calibration(), &mismatch());
        let mics: Vec<Vec<f32>> = (0..4).map(|m| white(4 * BLOCK, 0.1, 651 + m)).collect();
        let got = render(&mut beams, &mics);
        let want = render(&mut untouched.clone(), &mics);
        assert_eq!(bits(&got[0]), bits(&want[0]));
    }
}
