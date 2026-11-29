//! An echo canceller for several microphones against one reference: the
//! frequency-domain adaptive Kalman filter on a partitioned-block
//! (multidelay) filter.
//!
//! [`KalmanCanceller`] takes the loudspeaker's reference and every
//! microphone, passed as [`crate::array`] describes, and writes each
//! microphone with its estimate of the reference's echo taken out. One gain,
//! computed from microphone 0, drives every microphone's filter.
//!
//! # The recurrences
//!
//! The filter works on blocks of [`BLOCK`] frames with transforms of
//! `M = 2 BLOCK` points, keeping bins `0..=BLOCK`. For block `k`, counted
//! from 0, with `r` its reference frames, `x_c` microphone `c`'s, and `P`
//! the partitions:
//!
//! ```text
//! held   = sum r^2 < BLOCK * 1e-10
//! R(k)   = FFT [previous block's r ; r]                  zeros before the first
//! Y_c    = sum_{p < P} W_{c,p} R(k - p)
//! e_c    = x_c - last BLOCK frames of IFFT Y_c           the output
//! E_c    = FFT [0 ; e_c]
//! Psi    = |E_0|^2  where |E_0|^2 > Psi,  else  0.9 Psi + 0.1 |E_0|^2
//! D      = 1/2 sum_q Q_q |R(k - q)|^2 + Psi + 1e-12
//! unless held:
//!   W_{c,p} += (Q_p / D) conj(R(k - p)) E_c              every p, every c
//!   partition k mod P of each W_c: IFFT, frames BLOCK.. set to zero, FFT
//!   Q_p     = max(0, 1 - 1/2 (Q_p / D) |R(k - p)|^2) Q_p
//!   Q_p     = A^2 Q_p + (1 - A^2) |W_{0,p}|^2
//! ```
//!
//! per bin, with `W` starting at zero, `Q` at `1e-2` and `Psi` at zero. `Q`,
//! `Psi` and `D` are single and microphone 0's; each microphone has its own
//! `W`. `A` is the configuration's `drift`. The gain uses `Q` as it stood
//! before the block; the drift of `Q` uses microphone 0's `W` after the
//! block's update and constraint. Only one partition is constrained per
//! block, in rotation: the others carry a small part beyond `BLOCK` taps
//! until their turn.
//!
//! **The block and the lag.** [`KalmanCanceller::process`] accepts any cut
//! of the input: the output depends on the sequence of frames fed and on
//! where in it [`KalmanCanceller::lost`] and
//! [`KalmanCanceller::set_filter`] were called, and on nothing else, and a
//! call of length zero does nothing. Output frame `n` is microphone frame
//! `n - BLOCK` with the echo estimate taken out; the first `BLOCK` output
//! frames are zero. A caller that feeds exact blocks still waits one block,
//! 16 ms at 16 kHz. Blocks sit on a grid counted from the first frame fed,
//! or from the last `lost`.
//!
//! **The hold.** A block whose own reference frames have a mean square under
//! `1e-10` adapts nothing: `W` and `Q` stay as they were. It still enters
//! the reference history, moves the constraint's rotation and updates
//! `Psi`. A reference of zeros leaves `W` at zero and the output the delayed
//! microphone exactly.
//!
//! **Near end and microphone 0.** The gain falls when microphone 0's error
//! rises, so a near-end talker slows adaptation without a separate detector.
//! Because the gain is microphone 0's, noise or a near end on microphone 0
//! slows every microphone, and sound only another microphone hears does not
//! slow it.
//!
//! Microphone 0 has to hear the echo about as loudly as the other
//! microphones. Only microphone 0's error enters `Psi`, so another
//! microphone's step is not bounded by its own error. Where microphone 0 is
//! much quieter than another microphone, that microphone's filter overshoots
//! and its output is louder than its input for a while before it converges.
//! A microphone 0 of zeros while the reference plays makes every other
//! output grow by many orders of magnitude within a few blocks and drives `Q`
//! to zero. The canceller does not recover from that by itself, even after
//! microphone 0 carries the echo again: [`KalmanCanceller::set_filter`] with
//! a variance, called once microphone 0 carries the echo, restarts it, and
//! called while microphone 0 is still silent it does not. On a block that is
//! not held, an `output_power` far above `mic_power` is the sign. Which
//! channel is microphone 0 is the caller's choice.
//!
//! **Tracking.** At the tested setting a path replaced outright takes tens
//! of seconds to be followed again. A caller that knows the path moved sets
//! the filter it reads back with a larger variance.
//!
//! **Observations.** The caller's observer is called once per completed
//! block, during `process`, with an [`Observation`]: the frames fed when the
//! block completed, whether it was held, and each microphone's mean square
//! as fed and as it comes out. The block's output frames leave over the next
//! `BLOCK` frames fed. `10 log10(mic_power / output_power)` is the block's
//! cancellation depth. `held` says the block's own reference was under the
//! hold; it does not say the block had no echo: for `P` blocks after
//! playback stops the echo of what was played is still in the microphones,
//! is cancelled from the history, and the depth of those blocks is real.
//!
//! **Lost samples.** [`KalmanCanceller::lost`] states that frames were lost
//! between the last frame fed and the next, a loss of unknown length. Frames
//! waiting in a partial block are cancelled at once with the weights as they
//! stand, the rest of the block's reference taken as zero, with no
//! adaptation and no observation. The reference history is cleared, the
//! weights, `Q` and `Psi` are kept, and the block grid restarts at the next
//! frame fed. The lag holds across the loss, counted in frames fed. The echo
//! of what was played before and during the loss is not cancelled after it,
//! for as long as the path.
//!
//! **A filter as a prior.** [`KalmanCanceller::set_filter`] starts the
//! canceller from a filter given as `partitions * BLOCK` taps per
//! microphone, the path's impulse response, with a `variance`: the variance
//! of each bin's weight error, `1e-2` being what a filter of zeros gets. A
//! small variance trusts the filter, and a right filter cancels from the
//! first blocks; a wrong one set with a small variance stays wrong for a
//! long time. A variance of `1e-2` re-adapts from it as from zero.
//! [`KalmanCanceller::read_filter`] reads a microphone's filter in the same
//! form: the constrained part of the weights, so that setting what was read
//! is a start from the same filter, not a bit-identical resume.
//!
//! **Delay.** The filter covers echoes delayed 0 to `partitions * BLOCK`
//! frames behind the reference. An echo that lags further is brought in by
//! delaying the reference by what [`crate::delay::reference_delay`]
//! measures; an echo that leads its reference by delaying the microphones.
//!
//! **Composition.** One [`crate::filter::HighPass`] per channel ahead of the
//! canceller; the reference delayed only when the echo lags by more than the
//! filter covers; each output laid over its microphone by
//! [`KalmanCanceller::output_lag`].
//!
//! **Scale.** The canceller is meant for samples of full scale about 1. A
//! sample near `f32::MAX`, or taps or a variance of that order, can overflow
//! inside it, and the output is then not finite.
//!
//! **Memory.** With `C` microphones and `P` partitions, in bytes: weights
//! `8 * 257 * C * P`, reference spectra `8 * 257 * P`, `Q` and the gain
//! `4 * 257 * P` each, the sample lines `1024 * (C + 2)`, and about 10 kB besides. Everything is
//! allocated at construction.
//!
//! # References
//!
//! - G. Enzner and P. Vary, "Frequency-domain adaptive Kalman filter for
//!   acoustic echo control in hands-free telephones", Signal Processing 86
//!   (2006).
//! - F. Kuech, E. Mabande and G. Enzner, "State-space architecture of the
//!   partitioned-block-based acoustic echo controller", ICASSP 2014.
//! - J.-S. Soo and K. K. Pang, "Multidelay block frequency domain adaptive
//!   filter", IEEE Trans. ASSP 38 (1990).

use crate::array::{BlockFault, check_block};
use crate::fft::{Complex, Fft};
use std::fmt;

/// The block the filter works on, in frames.
pub const BLOCK: usize = 256;

/// The transform's length.
const M: usize = 2 * BLOCK;
/// The bins kept of a transform of real samples.
const BINS: usize = BLOCK + 1;
/// The smoothing of the error's power, `Psi`, while it falls.
const BETA: f32 = 0.9;
/// `Q` at construction: the variance of a filter of zeros.
const Q0: f32 = 1e-2;
/// Added to `D`, keeping it above zero.
const DELTA: f32 = 1e-12;
/// A block whose reference's mean square is under this adapts nothing.
const HOLD: f32 = 1e-10;
/// The most microphones, and the most partitions.
const MAX_MICS: usize = 64;
const MAX_PARTITIONS: usize = 64;

/// How a [`KalmanCanceller`] is built. There is no default; the setting the
/// crate's tests hold it at, for 16 kHz and samples of full scale 1, is
/// `partitions` 16 and `drift` 0.99999.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KalmanConfig {
    /// Microphones cancelled against the one reference, 1..=64.
    pub mics: usize,
    /// Partitions of BLOCK taps each, 1..=64: the filter covers path delays
    /// of 0 to partitions * BLOCK frames.
    pub partitions: usize,
    /// A, the per-block factor of the path's random walk, within (0, 1).
    pub drift: f32,
}

/// Why a [`KalmanCanceller`] refused its configuration or a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KalmanError {
    /// `mics` is not within `1..=64`.
    MicsOutOfRange { mics: usize },
    /// `partitions` is not within `1..=64`.
    PartitionsOutOfRange { partitions: usize },
    /// `drift` is not finite or not within `(0, 1)`.
    DriftOutOfRange,
    /// The count of microphone slices, or of filters (one per microphone),
    /// is not `mics`.
    MicCount { expected: usize, got: usize },
    /// The count of output slices is not `mics`.
    OutputCount { expected: usize, got: usize },
    /// A microphone or output slice differs in length from the reference.
    LengthMismatch,
    /// A sample or a tap is NaN or infinite.
    NonFinite,
    /// A microphone index is not below `mics`.
    MicOutOfRange { mic: usize, mics: usize },
    /// A filter's length is not `partitions * BLOCK`.
    FilterLength { expected: usize, got: usize },
    /// A variance is not above zero, finite and normal.
    VarianceOutOfRange,
}

impl fmt::Display for KalmanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KalmanError::MicsOutOfRange { mics } => {
                write!(f, "{mics} microphones is not within 1 to {MAX_MICS}")
            }
            KalmanError::PartitionsOutOfRange { partitions } => write!(
                f,
                "{partitions} partitions is not within 1 to {MAX_PARTITIONS}"
            ),
            KalmanError::DriftOutOfRange => {
                write!(f, "the drift is not finite and strictly between 0 and 1")
            }
            KalmanError::MicCount { expected, got } => {
                write!(f, "{got} channels given where there are {expected}")
            }
            KalmanError::OutputCount { expected, got } => {
                write!(f, "{got} outputs given where there are {expected}")
            }
            KalmanError::LengthMismatch => {
                write!(f, "a channel's length differs from the reference's")
            }
            KalmanError::NonFinite => write!(f, "a sample or a tap is not finite"),
            KalmanError::MicOutOfRange { mic, mics } => {
                write!(f, "microphone {mic} is not below {mics}")
            }
            KalmanError::FilterLength { expected, got } => {
                write!(f, "a filter of {got} taps where there are {expected}")
            }
            KalmanError::VarianceOutOfRange => {
                write!(f, "the variance is not above zero, finite and normal")
            }
        }
    }
}

impl From<BlockFault> for KalmanError {
    fn from(fault: BlockFault) -> KalmanError {
        match fault {
            BlockFault::MicCount { expected, got } => KalmanError::MicCount { expected, got },
            BlockFault::LengthMismatch => KalmanError::LengthMismatch,
            BlockFault::NonFinite => KalmanError::NonFinite,
        }
    }
}

impl std::error::Error for KalmanError {}

/// What one block did, passed to the caller's observer as the block
/// completes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observation<'a> {
    /// Frames fed when the block completed: the block is the BLOCK frames
    /// before this count.
    pub frame: u64,
    /// The block's reference was under the hold threshold: nothing adapted.
    pub held: bool,
    /// Per microphone, the mean square of the block as fed.
    pub mic_power: &'a [f32],
    /// Per microphone, the mean square of the block as it comes out.
    pub output_power: &'a [f32],
}

/// A streaming echo canceller for several microphones against one
/// reference. The [module documentation](self) gives the recurrences and
/// the behaviour.
#[derive(Clone, Debug)]
pub struct KalmanCanceller {
    config: KalmanConfig,
    /// `A^2` and `1 - A^2`, rounded from `f64`.
    drift_squared: f32,
    drift_complement: f32,
    fft: Fft,
    /// The transform's working space, `M` values.
    scratch: Vec<Complex>,
    /// The block being filled: the reference's frames.
    reference_line: Vec<f32>,
    /// The previous block's reference frames.
    previous_reference: Vec<f32>,
    /// Per microphone, `BLOCK` slots: slots below `fill` hold the frames fed
    /// into the current block, the others the previous block's output not
    /// yet written out.
    mic_lines: Vec<f32>,
    /// Frames in the current block.
    fill: usize,
    /// Frames fed in all.
    fed: u64,
    /// Blocks completed, held ones included: the constraint's rotation.
    block: u64,
    /// The last `P` reference spectra, a ring of `BINS` each.
    spectra: Vec<Complex>,
    /// The ring slot of the newest spectrum, `R(k)`.
    newest: usize,
    /// `W`, microphone by microphone, partition by partition, `BINS` each.
    weights: Vec<Complex>,
    /// `Q`, partition by partition, `BINS` each.
    variance: Vec<f32>,
    /// `Psi`.
    error_power: Vec<f32>,
    /// `D`.
    denominator: Vec<f32>,
    /// `Q_p / D`, partition by partition, `BINS` each: the block's gain.
    gain: Vec<f32>,
    /// The current microphone's `E`.
    error: Vec<Complex>,
    mic_power: Vec<f32>,
    output_power: Vec<f32>,
}

impl KalmanCanceller {
    /// A canceller with every weight zero and `Q` at `1e-2`. Refuses `mics`
    /// or `partitions` outside `1..=64` and a `drift` that is not finite or
    /// not within `(0, 1)`.
    pub fn new(config: KalmanConfig) -> Result<KalmanCanceller, KalmanError> {
        if !(1..=MAX_MICS).contains(&config.mics) {
            return Err(KalmanError::MicsOutOfRange { mics: config.mics });
        }
        if !(1..=MAX_PARTITIONS).contains(&config.partitions) {
            return Err(KalmanError::PartitionsOutOfRange {
                partitions: config.partitions,
            });
        }
        if !(config.drift > 0.0 && config.drift < 1.0) {
            return Err(KalmanError::DriftOutOfRange);
        }
        let drift = f64::from(config.drift);
        let (mics, partitions) = (config.mics, config.partitions);
        Ok(KalmanCanceller {
            config,
            drift_squared: (drift * drift) as f32,
            drift_complement: (1.0 - drift * drift) as f32,
            fft: Fft::new(M),
            scratch: vec![Complex::ZERO; M],
            reference_line: vec![0.0; BLOCK],
            previous_reference: vec![0.0; BLOCK],
            mic_lines: vec![0.0; mics * BLOCK],
            fill: 0,
            fed: 0,
            block: 0,
            spectra: vec![Complex::ZERO; partitions * BINS],
            newest: 0,
            weights: vec![Complex::ZERO; mics * partitions * BINS],
            variance: vec![Q0; partitions * BINS],
            error_power: vec![0.0; BINS],
            denominator: vec![0.0; BINS],
            gain: vec![0.0; partitions * BINS],
            error: vec![Complex::ZERO; BINS],
            mic_power: vec![0.0; mics],
            output_power: vec![0.0; mics],
        })
    }

    /// The frames by which the output lags the microphones: [`BLOCK`],
    /// whatever the configuration.
    pub fn output_lag(&self) -> usize {
        BLOCK
    }

    /// Feeds frames, continuing from the previous call: `reference`, one
    /// slice per microphone in `mics`, and one slice per microphone in `out`
    /// to write, every slice of the reference's length. `observe` is called
    /// once for each block the call completes, in order.
    ///
    /// Refuses a count of microphone or output slices that is not `mics`, a
    /// slice whose length differs from the reference's, and a sample that is
    /// not finite in the reference or a microphone, before anything changes:
    /// the canceller, `out` and the observer are untouched.
    pub fn process(
        &mut self,
        reference: &[f32],
        mics: &[&[f32]],
        out: &mut [&mut [f32]],
        mut observe: impl FnMut(&Observation<'_>),
    ) -> Result<(), KalmanError> {
        let count = self.config.mics;
        let len = check_block(mics, count)?;
        if out.len() != count {
            return Err(KalmanError::OutputCount {
                expected: count,
                got: out.len(),
            });
        }
        if reference.len() != len || out.iter().any(|o| o.len() != len) {
            return Err(KalmanError::LengthMismatch);
        }
        if !reference.iter().all(|x| x.is_finite()) {
            return Err(KalmanError::NonFinite);
        }
        for n in 0..len {
            let slot = self.fill;
            self.reference_line[slot] = reference[n];
            for (c, (mic, out)) in mics.iter().zip(out.iter_mut()).enumerate() {
                out[n] = std::mem::replace(&mut self.mic_lines[c * BLOCK + slot], mic[n]);
            }
            self.fill += 1;
            self.fed += 1;
            if self.fill == BLOCK {
                self.fill = 0;
                let held = self.complete_block();
                observe(&Observation {
                    frame: self.fed,
                    held,
                    mic_power: &self.mic_power,
                    output_power: &self.output_power,
                });
            }
        }
        Ok(())
    }

    /// States that frames were lost between the last frame fed and the next.
    /// Frames waiting in a partial block are cancelled at once with the
    /// weights as they stand and leave over the next frames fed, after the
    /// previous block's; the reference history is cleared; the weights, `Q`
    /// and `Psi` are kept; the block grid restarts at the next frame fed.
    /// Called twice, or before anything is fed, it changes nothing further.
    pub fn lost(&mut self) {
        let fill = self.fill;
        if fill > 0 {
            self.reference_line[fill..].fill(0.0);
            self.push_reference_spectrum();
            for c in 0..self.config.mics {
                self.estimate(c);
                let line = &mut self.mic_lines[c * BLOCK..(c + 1) * BLOCK];
                for (x, y) in line[..fill].iter_mut().zip(&self.scratch[BLOCK..]) {
                    *x -= y.re;
                }
                line.rotate_left(fill);
            }
            self.fill = 0;
        }
        self.reference_line.fill(0.0);
        self.previous_reference.fill(0.0);
        self.spectra.fill(Complex::ZERO);
    }

    /// Writes microphone `mic`'s filter to `taps`, `partitions * BLOCK` of
    /// them, tap `t` standing for a delay of `t` frames: per partition, the
    /// first `BLOCK` frames of the inverse transform of its weights. Refuses
    /// a `mic` not below `mics` and `taps` of another length. Changes nothing
    /// a later block reads.
    pub fn read_filter(&mut self, mic: usize, taps: &mut [f32]) -> Result<(), KalmanError> {
        let (mics, partitions) = (self.config.mics, self.config.partitions);
        if mic >= mics {
            return Err(KalmanError::MicOutOfRange { mic, mics });
        }
        let expected = partitions * BLOCK;
        if taps.len() != expected {
            return Err(KalmanError::FilterLength {
                expected,
                got: taps.len(),
            });
        }
        for (p, chunk) in taps.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
            let at = (mic * partitions + p) * BINS;
            hermitian(&mut self.scratch, &self.weights[at..at + BINS]);
            self.fft.inverse(&mut self.scratch);
            for (tap, value) in chunk.iter_mut().zip(&self.scratch) {
                *tap = value.re;
            }
        }
        Ok(())
    }

    /// Sets every microphone's filter from `taps`, one slice of
    /// `partitions * BLOCK` taps per microphone, and every bin of `Q` to
    /// `variance`. The reference history, `Psi`, the rotation and the block
    /// grid are kept; the filter takes effect from the next block that
    /// completes. Refuses a count of slices that is not `mics`, a slice of
    /// another length, a tap that is not finite and a `variance` that is
    /// not above zero, finite and normal, before anything changes.
    pub fn set_filter(&mut self, taps: &[&[f32]], variance: f32) -> Result<(), KalmanError> {
        let (mics, partitions) = (self.config.mics, self.config.partitions);
        if taps.len() != mics {
            return Err(KalmanError::MicCount {
                expected: mics,
                got: taps.len(),
            });
        }
        let expected = partitions * BLOCK;
        if let Some(wrong) = taps.iter().find(|t| t.len() != expected) {
            return Err(KalmanError::FilterLength {
                expected,
                got: wrong.len(),
            });
        }
        if !taps.iter().all(|t| t.iter().all(|x| x.is_finite())) {
            return Err(KalmanError::NonFinite);
        }
        if !(variance > 0.0 && variance.is_normal()) {
            return Err(KalmanError::VarianceOutOfRange);
        }
        for (c, filter) in taps.iter().enumerate() {
            for (p, chunk) in filter.as_chunks::<BLOCK>().0.iter().enumerate() {
                for (value, tap) in self.scratch.iter_mut().zip(chunk) {
                    *value = Complex::new(*tap, 0.0);
                }
                self.scratch[BLOCK..].fill(Complex::ZERO);
                self.fft.forward(&mut self.scratch);
                let at = (c * partitions + p) * BINS;
                self.weights[at..at + BINS].copy_from_slice(&self.scratch[..BINS]);
            }
        }
        self.variance.fill(variance);
        Ok(())
    }

    /// The block step, on full lines: leaves each microphone's output in its
    /// line and returns whether the block was held.
    fn complete_block(&mut self) -> bool {
        let (mics, partitions) = (self.config.mics, self.config.partitions);
        let energy: f32 = self.reference_line.iter().map(|r| r * r).sum();
        let held = energy < BLOCK as f32 * HOLD;
        self.push_reference_spectrum();
        let rotation = (self.block % partitions as u64) as usize;
        for c in 0..mics {
            self.estimate(c);
            let line = &mut self.mic_lines[c * BLOCK..(c + 1) * BLOCK];
            let (mut mic_sum, mut out_sum) = (0.0f64, 0.0f64);
            for (x, y) in line.iter_mut().zip(&self.scratch[BLOCK..]) {
                let e = *x - y.re;
                mic_sum += f64::from(*x).powi(2);
                out_sum += f64::from(e).powi(2);
                *x = e;
            }
            self.mic_power[c] = (mic_sum / BLOCK as f64) as f32;
            self.output_power[c] = (out_sum / BLOCK as f64) as f32;
            if c == 0 || !held {
                self.error_spectrum(c);
            }
            if c == 0 {
                self.update_error_power();
                if !held {
                    self.update_gain();
                }
            }
            if !held {
                self.update_weights(c);
                self.constrain(c, rotation);
            }
        }
        if !held {
            self.update_variance();
        }
        self.block += 1;
        held
    }

    /// The ring slot of `R(k - p)`.
    fn slot(&self, p: usize) -> usize {
        let partitions = self.config.partitions;
        (self.newest + partitions - p) % partitions
    }

    /// Transforms `[previous block ; reference line]` into the ring as the
    /// newest spectrum, over the oldest, and makes the line the previous
    /// block.
    fn push_reference_spectrum(&mut self) {
        let (previous, current) = self.scratch.split_at_mut(BLOCK);
        for (value, r) in previous.iter_mut().zip(&self.previous_reference) {
            *value = Complex::new(*r, 0.0);
        }
        for (value, r) in current.iter_mut().zip(&self.reference_line) {
            *value = Complex::new(*r, 0.0);
        }
        self.fft.forward(&mut self.scratch);
        self.newest = (self.newest + 1) % self.config.partitions;
        let at = self.newest * BINS;
        self.spectra[at..at + BINS].copy_from_slice(&self.scratch[..BINS]);
        self.previous_reference
            .copy_from_slice(&self.reference_line);
    }

    /// Leaves microphone `c`'s echo estimate for the newest block in
    /// `scratch[BLOCK..]`, as the real parts.
    fn estimate(&mut self, c: usize) {
        let partitions = self.config.partitions;
        self.scratch[..BINS].fill(Complex::ZERO);
        for p in 0..partitions {
            let at = (c * partitions + p) * BINS;
            let weights = &self.weights[at..at + BINS];
            let from = self.slot(p) * BINS;
            let spectrum = &self.spectra[from..from + BINS];
            for ((sum, w), r) in self.scratch.iter_mut().zip(weights).zip(spectrum) {
                *sum = sum.add(w.mul(*r));
            }
        }
        mirror(&mut self.scratch);
        self.fft.inverse(&mut self.scratch);
    }

    /// `E_c`: the transform of `[0 ; e_c]`, from microphone `c`'s line.
    fn error_spectrum(&mut self, c: usize) {
        let line = &self.mic_lines[c * BLOCK..(c + 1) * BLOCK];
        self.scratch[..BLOCK].fill(Complex::ZERO);
        for (value, e) in self.scratch[BLOCK..].iter_mut().zip(line) {
            *value = Complex::new(*e, 0.0);
        }
        self.fft.forward(&mut self.scratch);
        self.error.copy_from_slice(&self.scratch[..BINS]);
    }

    /// `Psi` from microphone 0's `E`, then `D`.
    // TODO(correctness-silent-mic0-diverges-other-mics): only microphone 0's
    // error enters `Psi`, so nothing bounds another microphone's step when
    // microphone 0 is quieter than it.
    fn update_error_power(&mut self) {
        for (psi, e) in self.error_power.iter_mut().zip(&self.error) {
            let power = e.norm_sqr();
            *psi = if power > *psi {
                power
            } else {
                BETA * *psi + (1.0 - BETA) * power
            };
        }
        self.denominator.fill(0.0);
        for q in 0..self.config.partitions {
            let from = self.slot(q) * BINS;
            let spectrum = &self.spectra[from..from + BINS];
            let variance = &self.variance[q * BINS..(q + 1) * BINS];
            for ((d, v), r) in self.denominator.iter_mut().zip(variance).zip(spectrum) {
                *d += v * r.norm_sqr();
            }
        }
        for (d, psi) in self.denominator.iter_mut().zip(&self.error_power) {
            *d = 0.5 * *d + psi + DELTA;
        }
    }

    /// The gain `Q_p / D` for every partition, from `Q` as it stands before
    /// the block's update.
    fn update_gain(&mut self) {
        let gains = self.gain.as_chunks_mut::<BINS>().0;
        for (gain, variance) in gains.iter_mut().zip(self.variance.as_chunks::<BINS>().0) {
            for ((k, q), d) in gain.iter_mut().zip(variance).zip(&self.denominator) {
                *k = q / d;
            }
        }
    }

    /// `W_{c,p} += (Q_p / D) conj(R(k - p)) E_c` for every partition.
    fn update_weights(&mut self, c: usize) {
        let partitions = self.config.partitions;
        for p in 0..partitions {
            let from = self.slot(p) * BINS;
            let at = (c * partitions + p) * BINS;
            let spectrum = &self.spectra[from..from + BINS];
            let gain = &self.gain[p * BINS..(p + 1) * BINS];
            let weights = &mut self.weights[at..at + BINS];
            for b in 0..BINS {
                let step = spectrum[b].conj().mul(self.error[b]).scale(gain[b]);
                weights[b] = weights[b].add(step);
            }
        }
    }

    /// Constrains partition `p` of microphone `c` to `BLOCK` taps.
    fn constrain(&mut self, c: usize, p: usize) {
        let at = (c * self.config.partitions + p) * BINS;
        hermitian(&mut self.scratch, &self.weights[at..at + BINS]);
        self.fft.inverse(&mut self.scratch);
        for value in &mut self.scratch[..BLOCK] {
            *value = Complex::new(value.re, 0.0);
        }
        self.scratch[BLOCK..].fill(Complex::ZERO);
        self.fft.forward(&mut self.scratch);
        self.weights[at..at + BINS].copy_from_slice(&self.scratch[..BINS]);
    }

    /// `Q`'s update from the block, then its drift towards microphone 0's
    /// weights.
    fn update_variance(&mut self) {
        let (a2, complement) = (self.drift_squared, self.drift_complement);
        for p in 0..self.config.partitions {
            let from = self.slot(p) * BINS;
            let spectrum = &self.spectra[from..from + BINS];
            let weights = &self.weights[p * BINS..(p + 1) * BINS];
            let gain = &self.gain[p * BINS..(p + 1) * BINS];
            let variance = &mut self.variance[p * BINS..(p + 1) * BINS];
            for b in 0..BINS {
                let q = variance[b];
                // At most 1 in exact arithmetic; rounding can carry it a few
                // units above.
                let factor = (1.0 - 0.5 * gain[b] * spectrum[b].norm_sqr()).max(0.0);
                variance[b] = a2 * (factor * q) + complement * weights[b].norm_sqr();
            }
        }
    }
}

/// Fills `scratch`, `M` values, with the full spectrum whose bins
/// `0..=BLOCK` are `bins`, the rest their conjugates.
fn hermitian(scratch: &mut [Complex], bins: &[Complex]) {
    scratch[..BINS].copy_from_slice(bins);
    mirror(scratch);
}

/// Fills `scratch[BINS..]` with the conjugates of `scratch[1..BLOCK]`, in
/// reverse, completing the spectrum of a real signal from its bins
/// `0..=BLOCK`.
fn mirror(scratch: &mut [Complex]) {
    let (bins, high) = scratch.split_at_mut(BINS);
    for (b, value) in high.iter_mut().rev().enumerate() {
        *value = bins[b + 1].conj();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::{
        amplified, bits, convolve, gain_db, low_passed, mean_square, noise_below, power_db, sum,
        test_path, white,
    };

    const FS: usize = 16000;
    const BULK: usize = 40;
    const PARTITIONS: usize = 16;
    const TAPS: usize = PARTITIONS * BLOCK;
    /// The power of uniform noise of amplitude 0.1.
    const REFERENCE_POWER: f64 = 0.01 / 3.0;

    fn config(mics: usize) -> KalmanConfig {
        KalmanConfig {
            mics,
            partitions: PARTITIONS,
            drift: 0.99999,
        }
    }

    fn canceller(mics: usize) -> KalmanCanceller {
        KalmanCanceller::new(config(mics)).unwrap()
    }

    // TODO(reuse-kalman-tests-copy-echo-test-helpers): `frames`, `room`,
    // `out_span`, `over_noise` and `delayed` repeat the echo canceller's
    // test helpers with another lag.
    fn frames(seconds: f64) -> usize {
        (seconds * FS as f64).round() as usize
    }

    /// A scene of `seconds`, with `BLOCK` frames more so that the output for
    /// the last microphone frame exists.
    fn scene_len(seconds: f64) -> usize {
        frames(seconds) + BLOCK
    }

    /// The test path behind the bulk delay: 1240 taps.
    fn room(decay: f64, seed: u64) -> Vec<f32> {
        let mut path = vec![0.0; BULK];
        path.extend(test_path(decay, seed));
        path
    }

    /// `path` padded with zeros to the canceller's length.
    fn as_filter(path: &[f32]) -> Vec<f32> {
        let mut taps = path.to_vec();
        taps.resize(TAPS, 0.0);
        taps
    }

    /// An observation, owned, with the powers' bits.
    #[derive(Debug, PartialEq)]
    struct Seen {
        frame: u64,
        held: bool,
        mic_power: Vec<u32>,
        output_power: Vec<u32>,
    }

    impl Seen {
        fn of(observation: &Observation<'_>) -> Seen {
            Seen {
                frame: observation.frame,
                held: observation.held,
                mic_power: bits(observation.mic_power),
                output_power: bits(observation.output_power),
            }
        }
    }

    /// Feeds `reference` and `mics` over `range` in one call, writing the
    /// outputs over the same range and recording the observations.
    fn feed_range(
        canceller: &mut KalmanCanceller,
        reference: &[f32],
        mics: &[Vec<f32>],
        outs: &mut [Vec<f32>],
        range: std::ops::Range<usize>,
        seen: &mut Vec<Seen>,
    ) {
        let views: Vec<&[f32]> = mics.iter().map(|m| &m[range.clone()]).collect();
        let mut out_views: Vec<&mut [f32]> =
            outs.iter_mut().map(|o| &mut o[range.clone()]).collect();
        canceller
            .process(&reference[range.clone()], &views, &mut out_views, |o| {
                seen.push(Seen::of(o))
            })
            .unwrap();
    }

    /// The outputs of `canceller` over the whole of `mics`, fed in one call,
    /// and the observations.
    fn feed(
        canceller: &mut KalmanCanceller,
        reference: &[f32],
        mics: &[Vec<f32>],
    ) -> (Vec<Vec<f32>>, Vec<Seen>) {
        let mut outs = vec![vec![0.0; reference.len()]; mics.len()];
        let mut seen = Vec::new();
        feed_range(
            canceller,
            reference,
            mics,
            &mut outs,
            0..reference.len(),
            &mut seen,
        );
        (outs, seen)
    }

    /// The output frames that carry the microphone's frames over
    /// `[start, end)` seconds.
    fn out_span(out: &[f32], start: f64, end: f64) -> &[f32] {
        &out[frames(start) + BLOCK..frames(end) + BLOCK]
    }

    /// The output's power over the noise's on the same microphone frames, dB.
    fn over_noise(out: &[f32], noise: &[f32], start: f64, end: f64) -> f64 {
        power_db(out_span(out, start, end)) - power_db(&noise[frames(start)..frames(end)])
    }

    /// The microphone frame `n - BLOCK`, zero before the start.
    fn delayed(mic: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; mic.len()];
        out[BLOCK..].copy_from_slice(&mic[..mic.len() - BLOCK]);
        out
    }

    /// A white reference through `room(200, 2)`, noise 20 dB below the echo,
    /// from seeds `seed` and `seed + 1`. Returns the reference, the
    /// microphone and the noise.
    fn white_scene(seconds: f64, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let reference = white(scene_len(seconds), REFERENCE_POWER, seed);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 20.0, seed + 1);
        let mic = sum(&echo, &noise);
        (reference, mic, noise)
    }

    /// A canceller fed the white scene's 12 s, its output and the noise.
    fn converged() -> (KalmanCanceller, Vec<f32>, Vec<f32>) {
        let (reference, mic, noise) = white_scene(12.0, 1);
        let mut canceller = canceller(1);
        let (mut outs, _) = feed(&mut canceller, &reference, &[mic]);
        (canceller, outs.remove(0), noise)
    }

    #[test]
    fn white_reference_converges() {
        let (_, out, noise) = converged();
        let early = over_noise(&out, &noise, 0.0, 1.0);
        assert!(early >= 15.0, "over [0, 1] {early} dB over the noise");
        let late = over_noise(&out, &noise, 10.0, 12.0);
        assert!(late <= 1.5, "over [10, 12] {late} dB over the noise");
    }

    #[test]
    fn speech_like_reference_converges() {
        let reference = low_passed(scene_len(16.0), REFERENCE_POWER, 3);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 15.0, 4);
        let (outs, _) = feed(&mut canceller(1), &reference, &[sum(&echo, &noise)]);
        let early = over_noise(&outs[0], &noise, 0.0, 1.0);
        assert!(early >= 10.0, "over [0, 1] {early} dB over the noise");
        let late = over_noise(&outs[0], &noise, 13.0, 16.0);
        assert!(late <= 1.5, "over [13, 16] {late} dB over the noise");
    }

    /// The near-end tests' scene: a reference made by `signal` through
    /// `room(200, 2)`, noise 20 dB under the echo, and a near end made by
    /// `signal` at the echo's power over [14, 18] s; 22 s. Asserts the near
    /// end passes and the echo stays cancelled under and after it.
    fn near_end_passes(signal: fn(usize, f64, u64) -> Vec<f32>, seed: u64) {
        let len = scene_len(22.0);
        let reference = signal(len, REFERENCE_POWER, seed);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 20.0, seed + 1);
        let mut near = signal(len, mean_square(&echo), seed + 2);
        near[..frames(14.0)].fill(0.0);
        near[frames(18.0)..].fill(0.0);
        let mic = sum(&sum(&echo, &noise), &near);
        let (outs, _) = feed(&mut canceller(1), &reference, &[mic]);
        let out = &outs[0];

        let span = |s: &[f32], start: f64, end: f64| s[frames(start)..frames(end)].to_vec();
        let gain = gain_db(out_span(out, 14.0, 18.0), &span(&near, 14.0, 18.0));
        assert!(gain.abs() <= 0.1, "near end's gain {gain} dB");
        let level = power_db(out_span(out, 14.0, 18.0))
            - power_db(&sum(&span(&near, 14.0, 18.0), &span(&noise, 14.0, 18.0)));
        assert!(
            level.abs() <= 0.2,
            "output {level} dB over near end and noise"
        );
        for (start, end) in [(17.0, 18.0), (18.0, 19.0)] {
            let left = out_span(out, start, end)
                .iter()
                .zip(&near[frames(start)..frames(end)])
                .map(|(o, n)| o - n)
                .collect::<Vec<f32>>();
            let over = power_db(&left) - power_db(&noise[frames(start)..frames(end)]);
            assert!(
                over <= 1.5,
                "near end taken off, over [{start}, {end}] {over} dB over the noise"
            );
        }
    }

    #[test]
    fn white_near_end_as_loud_as_the_echo_passes() {
        near_end_passes(white, 5);
    }

    #[test]
    fn speech_like_near_end_on_speech_like_reference_passes() {
        near_end_passes(low_passed, 8);
    }

    #[test]
    fn a_replaced_path_is_followed_and_the_variance_stays_sound() {
        let len = scene_len(58.0);
        let reference = white(len, REFERENCE_POWER, 11);
        let switch = frames(12.0);
        let mut echo = convolve(&reference, &room(200.0, 2));
        let after = convolve(&reference, &room(300.0, 5));
        echo[switch..].copy_from_slice(&after[switch..]);
        let noise = noise_below(&echo, 20.0, 12);
        let mut canceller = canceller(1);
        let (outs, _) = feed(&mut canceller, &reference, &[sum(&echo, &noise)]);
        let early = over_noise(&outs[0], &noise, 12.0, 13.0);
        assert!(early >= 10.0, "over [12, 13] {early} dB over the noise");
        let late = over_noise(&outs[0], &noise, 56.0, 58.0);
        assert!(late <= 1.5, "over [56, 58] {late} dB over the noise");
        assert!(
            canceller
                .variance
                .iter()
                .all(|q| q.is_finite() && *q >= 0.0)
        );
    }

    #[test]
    fn a_reference_that_starts_silent() {
        let mut reference = white(scene_len(14.0), REFERENCE_POWER, 13);
        reference[..frames(2.0)].fill(0.0);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 20.0, 14);
        let mic = sum(&echo, &noise);
        let (outs, _) = feed(&mut canceller(1), &reference, std::slice::from_ref(&mic));
        let silent = frames(2.0) + BLOCK;
        assert_eq!(bits(&outs[0][..silent]), bits(&delayed(&mic)[..silent]));
        let late = over_noise(&outs[0], &noise, 12.0, 14.0);
        assert!(late <= 1.5, "over [12, 14] {late} dB over the noise");
    }

    #[test]
    fn the_hold_keeps_the_filter() {
        let mut reference = white(scene_len(18.0), REFERENCE_POWER, 15);
        let (silence, resume) = (frames(12.0), frames(14.0));
        reference[silence..resume].fill(0.0);
        let echo = convolve(&reference, &room(200.0, 2));
        let noise = noise_below(&echo, 20.0, 16);
        let mics = [sum(&echo, &noise)];
        let mut canceller = canceller(1);
        let mut outs = vec![vec![0.0; reference.len()]];
        let mut seen = Vec::new();
        let mut run = |canceller: &mut KalmanCanceller, range| {
            feed_range(canceller, &reference, &mics, &mut outs, range, &mut seen)
        };
        run(&mut canceller, 0..silence + BLOCK);
        let weights = canceller.weights.clone();
        let variance = canceller.variance.clone();
        run(&mut canceller, silence + BLOCK..resume);
        assert!(bits_of(&canceller.weights) == bits_of(&weights));
        assert!(bits(&canceller.variance) == bits(&variance));
        run(&mut canceller, resume..reference.len());
        assert_eq!(seen.len(), reference.len() / BLOCK);
        assert!(seen[silence / BLOCK..resume / BLOCK].iter().all(|s| s.held));
        let level = over_noise(&outs[0], &noise, 14.0, 15.0);
        assert!(level <= 1.5, "over [14, 15] {level} dB over the noise");
    }

    /// The bit patterns of complex weights, real and imaginary parts.
    fn bits_of(values: &[Complex]) -> Vec<(u32, u32)> {
        values
            .iter()
            .map(|v| (v.re.to_bits(), v.im.to_bits()))
            .collect()
    }

    #[test]
    fn several_microphones_on_different_paths() {
        let reference = white(scene_len(14.0), REFERENCE_POWER, 17);
        let behind = |zeros: usize, path: Vec<f32>| {
            let mut delayed = vec![0.0; zeros];
            delayed.extend(path);
            delayed
        };
        let paths = [
            room(200.0, 2),
            behind(10, test_path(300.0, 5)),
            behind(90, amplified(&test_path(120.0, 9), 0.5)),
            amplified(&room(200.0, 11), 2.0),
        ];
        let mut mics = Vec::new();
        let mut noises = Vec::new();
        for (m, path) in paths.iter().enumerate() {
            let echo = convolve(&reference, path);
            let noise = noise_below(&echo, 20.0, 18 + m as u64);
            mics.push(sum(&echo, &noise));
            noises.push(noise);
        }
        let (outs, _) = feed(&mut canceller(4), &reference, &mics);
        for (m, (out, noise)) in outs.iter().zip(&noises).enumerate() {
            let late = over_noise(out, noise, 12.0, 14.0);
            assert!(
                late <= 1.5,
                "microphone {m}: over [12, 14] {late} dB over the noise"
            );
        }
    }

    #[test]
    fn a_silent_microphone_0_diverges_the_others() {
        let (reference, mic, _) = white_scene(4.0, 1);
        let silent = vec![0.0; reference.len()];
        let (outs, seen) = feed(&mut canceller(2), &reference, &[silent, mic]);
        assert!(outs[0].iter().all(|&s| s == 0.0));
        assert!(seen.iter().all(|s| !s.held));
        for (k, s) in seen.iter().enumerate().skip(16) {
            let mic_power = f32::from_bits(s.mic_power[1]);
            let output_power = f32::from_bits(s.output_power[1]);
            assert!(
                output_power >= 1e6 * mic_power,
                "block {k}: microphone 1 in {mic_power}, out {output_power}"
            );
        }
    }

    #[test]
    fn a_filter_read_out_is_the_path() {
        let (mut canceller, _, _) = converged();
        let mut taps = vec![0.0; TAPS];
        canceller.read_filter(0, &mut taps).unwrap();
        let path = as_filter(&room(200.0, 2));
        let error: f64 = taps
            .iter()
            .zip(&path)
            .map(|(t, h)| (f64::from(*t) - f64::from(*h)).powi(2))
            .sum();
        let energy: f64 = path.iter().map(|h| f64::from(*h).powi(2)).sum();
        let db = 10.0 * (error / energy).log10();
        assert!(db <= -25.0, "squared error {db} dB of the path's energy");
    }

    #[test]
    fn a_filter_set_is_a_start() {
        let (mut trained, _, _) = converged();
        let mut taps = vec![0.0; TAPS];
        trained.read_filter(0, &mut taps).unwrap();

        let (reference, mic, noise) = white_scene(2.0, 30);
        let mut started = canceller(1);
        started.set_filter(&[&taps], 1e-4).unwrap();
        assert!(started.variance.iter().all(|q| *q == 1e-4));
        let mut read = vec![0.0; TAPS];
        started.read_filter(0, &mut read).unwrap();
        for (t, (got, want)) in read.iter().zip(&taps).enumerate() {
            assert!((got - want).abs() <= 1e-5, "tap {t}: {got} against {want}");
        }

        let (outs, _) = feed(&mut started, &reference, std::slice::from_ref(&mic));
        let level = over_noise(&outs[0], &noise, 0.0, 0.25);
        assert!(level <= 1.5, "started: {level} dB over the noise");
        let (fresh, _) = feed(&mut canceller(1), &reference, &[mic]);
        let level = over_noise(&fresh[0], &noise, 0.0, 0.25);
        assert!(level >= 15.0, "fresh: {level} dB over the noise");
    }

    #[test]
    fn silent_reference_passes_the_microphones() {
        let len = frames(2.0);
        let mics = vec![white(len, 1e-3, 40), white(len, 1e-2, 41)];
        let mut canceller = canceller(2);
        let (outs, seen) = feed(&mut canceller, &vec![0.0; len], &mics);
        for (out, mic) in outs.iter().zip(&mics) {
            assert_eq!(bits(out), bits(&delayed(mic)));
        }
        assert!(canceller.weights.iter().all(|w| *w == Complex::ZERO));
        assert_eq!(seen.len(), len / BLOCK);
        for s in &seen {
            assert!(s.held, "block ending at {} not held", s.frame);
            assert_eq!(s.output_power, s.mic_power);
        }
    }

    #[test]
    fn near_silent_reference_is_held() {
        let len = frames(2.0);
        let reference = white(len, 1e-12, 42);
        let mic = convolve(&reference, &room(200.0, 2));
        let mut canceller = canceller(1);
        let (outs, seen) = feed(&mut canceller, &reference, std::slice::from_ref(&mic));
        assert!(seen.iter().all(|s| s.held));
        assert!(canceller.weights.iter().all(|w| *w == Complex::ZERO));
        assert_eq!(bits(&outs[0]), bits(&delayed(&mic)));
    }

    #[test]
    fn the_output_lag() {
        let (reference, mic, _) = white_scene(0.1, 43);
        let mut canceller = canceller(1);
        assert_eq!(canceller.output_lag(), BLOCK);
        let (outs, _) = feed(&mut canceller, &reference, &[mic]);
        assert!(outs[0][..BLOCK].iter().all(|x| x.to_bits() == 0));
    }

    /// Where the cut test calls `lost` and `set_filter`.
    const LOST_AT: usize = 20_000;
    const SET_AT: usize = 30_001;

    /// The two-microphone scene of the cut test: 3 s of white reference,
    /// each microphone its own room plus noise 20 dB under its echo.
    fn cut_scene() -> (Vec<f32>, Vec<Vec<f32>>) {
        let reference = white(frames(3.0), REFERENCE_POWER, 44);
        let mics = [room(200.0, 2), room(300.0, 5)]
            .iter()
            .enumerate()
            .map(|(m, path)| {
                let echo = convolve(&reference, path);
                sum(&echo, &noise_below(&echo, 20.0, 45 + m as u64))
            })
            .collect();
        (reference, mics)
    }

    /// The cut test's run: the scene fed in calls of `sizes`, cycled, with
    /// `lost` before frame `LOST_AT` and `set_filter` before `SET_AT`.
    fn cut_run(
        reference: &[f32],
        mics: &[Vec<f32>],
        sizes: &[usize],
    ) -> (Vec<Vec<f32>>, Vec<Seen>) {
        let filter = as_filter(&room(250.0, 7));
        let mut canceller = canceller(2);
        let mut outs = vec![vec![0.0; reference.len()]; mics.len()];
        let mut seen = Vec::new();
        let mut start = 0;
        let mut sizes = sizes.iter().cycle();
        while start < reference.len() {
            let mut end = (start + sizes.next().unwrap()).min(reference.len());
            for event in [LOST_AT, SET_AT] {
                if start < event && end > event {
                    end = event;
                }
            }
            feed_range(
                &mut canceller,
                reference,
                mics,
                &mut outs,
                start..end,
                &mut seen,
            );
            if start < end && end == LOST_AT {
                canceller.lost();
            }
            if start < end && end == SET_AT {
                canceller.set_filter(&[&filter, &filter], 1e-3).unwrap();
            }
            start = end;
        }
        (outs, seen)
    }

    #[test]
    fn any_cut_gives_the_same_output() {
        let (reference, mics) = cut_scene();
        let (whole, whole_seen) = cut_run(&reference, &mics, &[reference.len()]);
        assert_eq!(
            whole_seen.len(),
            (LOST_AT / BLOCK) + (reference.len() - LOST_AT) / BLOCK
        );
        let irregular = [0, 1, 1023, 0, 5000, 17, 0, 160, 2048, 3];
        let cuts: [&[usize]; 6] = [&[1], &[7], &[256], &[320], &[1024], &irregular];
        for sizes in cuts {
            let (outs, seen) = cut_run(&reference, &mics, sizes);
            for (m, (out, want)) in outs.iter().zip(&whole).enumerate() {
                assert!(
                    bits(out) == bits(want),
                    "microphone {m}: cut {sizes:?} differs from one call"
                );
            }
            assert!(seen == whole_seen, "cut {sizes:?}: observations differ");
        }
    }

    #[test]
    fn observations_agree_with_the_samples() {
        let len = frames(2.0);
        let mut reference = white(len, REFERENCE_POWER, 46);
        reference[frames(0.5)..frames(1.0)].fill(0.0);
        let mics: Vec<Vec<f32>> = [room(200.0, 2), room(300.0, 5)]
            .iter()
            .enumerate()
            .map(|(m, path)| {
                let echo = convolve(&reference, path);
                sum(&echo, &white(len, 1e-5, 47 + m as u64))
            })
            .collect();
        let mut canceller = canceller(2);
        let mut seen = Vec::new();
        let mut outs = vec![vec![0.0; len]; 2];
        let views: Vec<&[f32]> = mics.iter().map(|m| m.as_slice()).collect();
        let mut out_views: Vec<&mut [f32]> = outs.iter_mut().map(|o| o.as_mut_slice()).collect();
        canceller
            .process(&reference, &views, &mut out_views, |o| {
                seen.push((
                    o.frame,
                    o.held,
                    o.mic_power.to_vec(),
                    o.output_power.to_vec(),
                ))
            })
            .unwrap();
        assert_eq!(seen.len(), len / BLOCK);
        assert!(seen.iter().any(|s| s.1) && seen.iter().any(|s| !s.1));
        let close = |got: f32, want: f64| (f64::from(got) - want).abs() <= 1e-5 * want;
        for (k, (frame, held, mic_power, output_power)) in seen.iter().enumerate() {
            let block = k * BLOCK..(k + 1) * BLOCK;
            assert_eq!(*frame, ((k + 1) * BLOCK) as u64);
            assert_eq!(
                *held,
                mean_square(&reference[block.clone()]) < 1e-10,
                "block {k}"
            );
            for m in 0..2 {
                let fed = mean_square(&mics[m][block.clone()]);
                assert!(close(mic_power[m], fed), "block {k} microphone {m}");
                if (k + 2) * BLOCK <= len {
                    let out = mean_square(&outs[m][block.start + BLOCK..block.end + BLOCK]);
                    assert!(close(output_power[m], out), "block {k} output {m}");
                }
            }
        }
    }

    #[test]
    fn lost_with_nothing_to_do() {
        let (reference, mic, _) = white_scene(1.0, 48);
        let mics = [mic];
        let (plain, plain_seen) = feed(&mut canceller(1), &reference, &mics);

        let mut told = canceller(1);
        told.lost();
        assert_eq!(feed(&mut told, &reference, &mics), (plain, plain_seen));

        let half = 5000;
        let run = |times: usize| {
            let mut canceller = canceller(1);
            let mut outs = vec![vec![0.0; reference.len()]];
            let mut seen = Vec::new();
            feed_range(
                &mut canceller,
                &reference,
                &mics,
                &mut outs,
                0..half,
                &mut seen,
            );
            for _ in 0..times {
                canceller.lost();
            }
            feed_range(
                &mut canceller,
                &reference,
                &mics,
                &mut outs,
                half..reference.len(),
                &mut seen,
            );
            (outs, seen)
        };
        assert_eq!(run(2), run(1));
    }

    #[test]
    fn lost_samples() {
        let at = frames(12.0) + 100;
        let missing = 3000;
        let resume = at + missing;
        let (reference, mic, noise) = {
            let len = resume + FS + BLOCK;
            let reference = white(len, REFERENCE_POWER, 19);
            let echo = convolve(&reference, &room(200.0, 2));
            let noise = noise_below(&echo, 20.0, 20);
            let mic = sum(&echo, &noise);
            (reference, mic, noise)
        };
        let mut canceller = canceller(1);
        let (_, before) = feed(&mut canceller, &reference[..at], &[mic[..at].to_vec()]);
        assert_eq!(before.last().map(|s| s.frame), Some(frames(12.0) as u64));

        let weights = bits_of(&canceller.weights);
        let variance = bits(&canceller.variance);
        canceller.lost();
        assert!(bits_of(&canceller.weights) == weights);
        assert!(bits(&canceller.variance) == variance);

        let (outs, after) = feed(
            &mut canceller,
            &reference[resume..],
            &[mic[resume..].to_vec()],
        );
        let out = &outs[0];
        assert_eq!(after.first().map(|s| s.frame), Some((at + BLOCK) as u64));
        let last_fed = power_db(&out[..BLOCK]) - power_db(&noise[at - BLOCK..at]);
        assert!(
            last_fed <= 1.5,
            "the last block fed before the loss: {last_fed} dB over the noise"
        );
        let (start, end) = (1536, FS);
        let settled = power_db(&out[start + BLOCK..end + BLOCK])
            - power_db(&noise[resume + start..resume + end]);
        assert!(
            settled <= 1.5,
            "after the loss, frames {start} to {end}: {settled} dB over the noise"
        );
    }

    #[test]
    fn lost_samples_clear_the_history() {
        let (mut canceller, _, _) = converged();
        canceller.lost();
        let mic = white(frames(1.0), 1e-3, 49);
        let (outs, seen) = feed(
            &mut canceller,
            &vec![0.0; mic.len()],
            std::slice::from_ref(&mic),
        );
        assert_eq!(bits(&outs[0][BLOCK..]), bits(&delayed(&mic)[BLOCK..]));
        assert!(seen.iter().all(|s| s.held));
    }

    #[test]
    fn invalid_configurations_are_refused() {
        let with = |mics, partitions, drift| {
            KalmanCanceller::new(KalmanConfig {
                mics,
                partitions,
                drift,
            })
            .err()
        };
        for mics in [0, 65] {
            assert_eq!(
                with(mics, 16, 0.5),
                Some(KalmanError::MicsOutOfRange { mics })
            );
        }
        for partitions in [0, 65] {
            assert_eq!(
                with(1, partitions, 0.5),
                Some(KalmanError::PartitionsOutOfRange { partitions })
            );
        }
        for drift in [0.0, 1.0, 1.5, -0.5, f32::NAN, f32::INFINITY] {
            assert_eq!(
                with(1, 16, drift),
                Some(KalmanError::DriftOutOfRange),
                "drift {drift}"
            );
        }
        assert!(with(64, 64, 0.99999).is_none());
    }

    /// At 1, 3 and 64 partitions: a filter set to the exact paths reads back
    /// as set and cancels a noiseless echo through every partition to
    /// rounding, and any cut of the input gives the same output.
    #[test]
    fn other_partition_counts() {
        for partitions in [1, 3, 64] {
            let taps = partitions * BLOCK;
            let config = KalmanConfig {
                mics: 2,
                partitions,
                drift: 0.99999,
            };
            let paths: Vec<Vec<f32>> = (0..2).map(|m| white(taps, 1e-3, 60 + m)).collect();
            let start = |paths: &[Vec<f32>]| {
                let mut canceller = KalmanCanceller::new(config).unwrap();
                let views: Vec<&[f32]> = paths.iter().map(|p| p.as_slice()).collect();
                canceller.set_filter(&views, 1e-6).unwrap();
                canceller
            };

            let mut read = vec![0.0; taps];
            for (m, path) in paths.iter().enumerate() {
                start(&paths).read_filter(m, &mut read).unwrap();
                for (t, (got, want)) in read.iter().zip(path).enumerate() {
                    assert!(
                        (got - want).abs() <= 1e-5,
                        "{partitions} partitions, microphone {m}, tap {t}: {got} against {want}"
                    );
                }
            }

            let reference = white(taps + frames(0.25), REFERENCE_POWER, 62);
            let mics: Vec<Vec<f32>> = paths.iter().map(|p| convolve(&reference, p)).collect();
            let (whole, whole_seen) = feed(&mut start(&paths), &reference, &mics);
            for (m, (out, mic)) in whole.iter().zip(&mics).enumerate() {
                let depth = power_db(&mic[..mic.len() - BLOCK]) - power_db(&out[BLOCK..]);
                assert!(
                    depth >= 60.0,
                    "{partitions} partitions, microphone {m}: {depth} dB under the microphone"
                );
            }

            let irregular = [1, 1023, 0, 17, 300, 3];
            let mut canceller = start(&paths);
            let mut outs = vec![vec![0.0; reference.len()]; 2];
            let mut seen = Vec::new();
            let mut at = 0;
            for size in irregular.iter().cycle() {
                if at == reference.len() {
                    break;
                }
                let end = (at + size).min(reference.len());
                feed_range(
                    &mut canceller,
                    &reference,
                    &mics,
                    &mut outs,
                    at..end,
                    &mut seen,
                );
                at = end;
            }
            for (m, (out, want)) in outs.iter().zip(&whole).enumerate() {
                assert!(
                    bits(out) == bits(want),
                    "{partitions} partitions, microphone {m}: cut output differs"
                );
            }
            assert!(
                seen == whole_seen,
                "{partitions} partitions: cut observations differ"
            );
        }
    }

    /// Feeds `canceller` and `control` the same scene and asserts their
    /// outputs and observations are bit-identical.
    fn assert_runs_alike(canceller: &mut KalmanCanceller, control: &mut KalmanCanceller) {
        let mics = canceller.config.mics;
        let reference = white(frames(0.5), REFERENCE_POWER, 50);
        let inputs: Vec<Vec<f32>> = (0..mics)
            .map(|m| {
                let echo = convolve(&reference, &room(200.0, 2 + m as u64));
                sum(&echo, &white(reference.len(), 1e-5, 51 + m as u64))
            })
            .collect();
        let (outs, seen) = feed(canceller, &reference, &inputs);
        let (want, want_seen) = feed(control, &reference, &inputs);
        for (out, want) in outs.iter().zip(&want) {
            assert!(bits(out) == bits(want), "outputs differ");
        }
        assert!(seen == want_seen, "observations differ");
    }

    /// A two-microphone canceller part way through a white scene, partial
    /// block included.
    fn running() -> KalmanCanceller {
        let mut canceller = canceller(2);
        let reference = white(frames(0.5) + 100, REFERENCE_POWER, 52);
        let mics: Vec<Vec<f32>> = (0..2)
            .map(|m| convolve(&reference, &room(200.0, 2 + m)))
            .collect();
        feed(&mut canceller, &reference, &mics);
        canceller
    }

    #[test]
    fn set_filter_and_read_filter_refuse() {
        let mut canceller = running();
        let mut control = canceller.clone();
        let good = vec![0.01; TAPS];
        let short = vec![0.01; TAPS - 1];
        let mut nan = good.clone();
        nan[100] = f32::NAN;
        let mut infinite = good.clone();
        infinite[TAPS - 1] = f32::INFINITY;

        assert_eq!(
            canceller.set_filter(&[&good], 1e-3),
            Err(KalmanError::MicCount {
                expected: 2,
                got: 1
            })
        );
        assert_eq!(
            canceller.set_filter(&[&good, &short], 1e-3),
            Err(KalmanError::FilterLength {
                expected: TAPS,
                got: TAPS - 1
            })
        );
        for bad in [&nan, &infinite] {
            assert_eq!(
                canceller.set_filter(&[&good, bad], 1e-3),
                Err(KalmanError::NonFinite)
            );
        }
        for variance in [0.0, -1e-3, f32::NAN, f32::INFINITY, 1e-40] {
            assert_eq!(
                canceller.set_filter(&[&good, &good], variance),
                Err(KalmanError::VarianceOutOfRange),
                "variance {variance}"
            );
        }
        let mut taps = vec![0.0; TAPS];
        assert_eq!(
            canceller.read_filter(2, &mut taps),
            Err(KalmanError::MicOutOfRange { mic: 2, mics: 2 })
        );
        assert_eq!(
            canceller.read_filter(0, &mut taps[..TAPS - 1]),
            Err(KalmanError::FilterLength {
                expected: TAPS,
                got: TAPS - 1
            })
        );
        assert_runs_alike(&mut canceller, &mut control);
    }

    #[test]
    fn reading_the_filter_changes_nothing() {
        let mut canceller = running();
        let mut control = canceller.clone();
        let mut taps = vec![0.0; TAPS];
        for mic in 0..2 {
            canceller.read_filter(mic, &mut taps).unwrap();
        }
        assert_runs_alike(&mut canceller, &mut control);
    }

    #[test]
    fn invalid_blocks_are_refused_and_change_nothing() {
        let mut canceller = running();
        let mut control = canceller.clone();
        let len = 300;
        let reference = white(len, REFERENCE_POWER, 53);
        let mic = white(len, 1e-3, 54);
        let short = &mic[..len - 1];
        let mut bad_reference = Vec::new();
        let mut bad_mic = Vec::new();
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut signal = reference.clone();
            signal[200] = value;
            bad_reference.push(signal);
            let mut signal = mic.clone();
            signal[10] = value;
            bad_mic.push(signal);
        }
        /// The reference, the microphones, the count and length of the last
        /// of the outputs, and the error.
        type Case<'a> = (&'a [f32], Vec<&'a [f32]>, usize, usize, KalmanError);
        let mut cases: Vec<Case<'_>> = vec![
            (
                &reference,
                vec![&mic],
                2,
                len,
                KalmanError::MicCount {
                    expected: 2,
                    got: 1,
                },
            ),
            (
                &reference,
                vec![&mic, &mic],
                3,
                len,
                KalmanError::OutputCount {
                    expected: 2,
                    got: 3,
                },
            ),
            (
                &reference,
                vec![short, short],
                2,
                len,
                KalmanError::LengthMismatch,
            ),
            (
                &reference,
                vec![&mic, short],
                2,
                len,
                KalmanError::LengthMismatch,
            ),
            (
                &reference,
                vec![&mic, &mic],
                2,
                len + 1,
                KalmanError::LengthMismatch,
            ),
        ];
        for signal in &bad_reference {
            cases.push((signal, vec![&mic, &mic], 2, len, KalmanError::NonFinite));
        }
        for signal in &bad_mic {
            cases.push((
                &reference,
                vec![&mic, signal],
                2,
                len,
                KalmanError::NonFinite,
            ));
        }
        for (reference, mics, outputs, out_len, error) in cases {
            let mut outs = vec![vec![7.0f32; len]; outputs];
            outs[outputs - 1] = vec![7.0; out_len];
            let mut out_views: Vec<&mut [f32]> =
                outs.iter_mut().map(|o| o.as_mut_slice()).collect();
            let mut called = false;
            assert_eq!(
                canceller.process(reference, &mics, &mut out_views, |_| called = true),
                Err(error)
            );
            assert!(!called, "{error:?}: the observer was called");
            assert!(
                outs.iter().flatten().all(|x| *x == 7.0),
                "{error:?}: an output was written"
            );
        }
        assert_runs_alike(&mut canceller, &mut control);
    }
}
