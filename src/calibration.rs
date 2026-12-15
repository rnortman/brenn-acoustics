//! How each microphone of an array differs from the others: a gain and a
//! phase per frequency, per microphone ([`Calibration`]).
//!
//! **The model.** [`crate::array::Layout::arrivals`] says how a source's
//! sound reaches each microphone from geometry alone: for a source in region
//! `p`, microphone `m`'s spectrum is `S(v) γ_m(p) exp(+2 pi i v a_m(p))`,
//! with `a_m` its advance in frames and `γ_m` its geometric gain. A
//! calibration states, per microphone, the complex factor by which that
//! microphone's spectrum differs from what an ideal microphone at its place
//! would give:
//!
//! ```text
//! c_m(v) = g_m(v) exp(i φ_m(v)),   g_m(v) > 0
//! X_m(v) ~ S(v) c_m(v) γ_m(p) exp(+2 pi i v a_m(p))
//! ```
//!
//! in the sign convention of [`crate::spectrum`]'s transform,
//! `exp(-2 pi i ...)`: a microphone that records `τ` frames late has
//! `φ_m(v) = -2 pi v τ`. A calibration states one response per microphone,
//! whatever the source's place: nothing in it depends on direction.
//!
//! **Differences, against a reference.** A calibration is read for how the
//! microphones differ. Every reader that reads the gains divides them, at
//! each frequency, by their root-mean-square over the microphones,
//! `ρ(v) = sqrt((1 / M) Σ_m g_m(v)^2)`, so a factor common to every
//! microphone's gain at a frequency is the reference the giver measured
//! against and changes nothing in any reader; a beam's output is the source
//! as a microphone of the array's root-mean-square response would record it.
//! The type holds and returns the gains as given. A phase common to every
//! microphone is read as stated.
//!
//! **What is accepted.** Every gain is within
//! [`MIN_GAIN`]`..=`[`MAX_GAIN`], so the microphones' gains are within a
//! factor of `1e12` of each other at every frequency, which keeps every
//! weight a reader makes from them finite as `f32`; every phase is finite.
//!
//! **The grid.** A calibration holds `P = points` values of gain and of
//! phase per microphone on a uniform grid over the whole band: point `j` is
//! at `v_j = j / (2 (P - 1))`, so point 0 is `v = 0` and point `P - 1` is
//! `v = 1/2`. Gains are linear ratios and phases radians, both `f32`. A
//! calibration per bin of a block of `B` frames is `P = B + 1`, grid point
//! `k` being bin `k`; a coarser one is any smaller `P`, and the least,
//! `P = 2`, states one gain and a pure delay per microphone exactly.
//!
//! **Between points**, [`Calibration::at`] interpolates gain and phase
//! separately and linearly, in `f64`; at a grid point it returns the stored
//! value exactly, and a pure delay's phase, linear in `v`, is exact at any
//! `P`. Gain and phase are interpolated, and not the complex response,
//! because the complex mean of two responses of different phase is smaller
//! than either. Phases are taken as given and never wrapped or unwrapped: a
//! giver hands phases that run continuously from point to point, and two
//! neighbours stated nearly `2 pi` apart are interpolated through every value
//! between them.
//!
//! **The band's two ends.** Point 0 and point `P - 1` take any finite
//! phase, as every other point does: they are what the interpolation runs
//! from, and a microphone whose low-frequency corner differs from its
//! neighbours', or that is late by a fraction of a frame, has a phase there
//! that is no multiple of `pi`. A real signal's spectrum is real at
//! `v = 0` and at `v = 1/2`, so a reader that realises a real signal, as
//! real filters or as a real output made from weighted spectra, takes the
//! real part of what it makes from the response at both ends; a reader whose
//! band lies within the bins between the ends reads neither. Each reader
//! states which kind it is.
//!
//! **Clocks.** A calibration's frequencies are cycles per frame of the
//! microphones' one clock at its nominal rate, so a calibration is of one
//! rate, as a layout's frames per metre is. It reads no rate: a caller with a
//! response in hertz converts. A phase read as a delay is in frames of that
//! clock. A calibration names no stream, epoch or frame index.
//!
//! **Cost.** `8 * mics * points` bytes. Allocation is at construction
//! ([`Calibration::identity`], [`Calibration::new`], `clone`) and in
//! [`Calibration::restored`] only; [`Calibration::set`],
//! [`Calibration::copy_from`], [`Calibration::restore`] and
//! [`Calibration::at`] allocate nothing.
//!
//! **The saved form.** A calibration saves and restores by the layout rules
//! of `brenn_stage::saved`: a mark of its own, `mics` and `points`, then
//! every gain and every phase. Restoring checks and does not adjust: a
//! restored calibration equals the saved one to the bit. The bytes are for
//! snapshot and replay, not a file a measurement tool writes for a device.

use brenn_stage::saved::{Put, Refused, Take};
use std::fmt;

/// The mark a saved [`Calibration`] opens with.
const CALIBRATION_MARK: u32 = u32::from_le_bytes(*b"cal1");

/// The fewest microphones, as a layout's.
const MIN_MICS: usize = 2;

/// The most microphones, as a layout's.
const MAX_MICS: usize = 64;

/// The fewest grid points: the two ends of the band.
const MIN_POINTS: usize = 2;

/// The most grid points: the bins of the largest block the crate accepts.
const MAX_POINTS: usize = 32769;

/// The least gain accepted, a linear ratio.
pub const MIN_GAIN: f32 = 1e-6;

/// The greatest gain accepted, a linear ratio.
pub const MAX_GAIN: f32 = 1e6;

/// Why a calibration, or a value handed to one, was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibrationError {
    /// The count of microphones is not within 2..=64.
    MicsOutOfRange {
        /// The count given.
        mics: usize,
    },
    /// The count of grid points is not within 2..=32769.
    PointsOutOfRange {
        /// The count given.
        points: usize,
    },
    /// A list of gains or of phases is not as long as the calibration needs.
    Length {
        /// The length needed.
        expected: usize,
        /// The length given.
        got: usize,
    },
    /// A gain is not within [`MIN_GAIN`]`..=`[`MAX_GAIN`].
    GainOutOfRange {
        /// The microphone.
        mic: usize,
        /// The grid point.
        point: usize,
    },
    /// A phase is not finite.
    PhaseNotFinite {
        /// The microphone.
        mic: usize,
        /// The grid point.
        point: usize,
    },
    /// A microphone not below the calibration's count.
    MicOutOfRange {
        /// The microphone named.
        mic: usize,
        /// The calibration's count.
        mics: usize,
    },
    /// A frequency not within `[0, 1/2]` cycles per frame.
    FrequencyOutOfRange,
    /// A calibration of another shape, handed to
    /// [`Calibration::copy_from`].
    Shape {
        /// Its count of microphones.
        mics: usize,
        /// Its count of grid points.
        points: usize,
    },
}

impl fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CalibrationError::MicsOutOfRange { mics } => {
                write!(
                    f,
                    "{mics} microphones is not within {MIN_MICS}..={MAX_MICS}"
                )
            }
            CalibrationError::PointsOutOfRange { points } => write!(
                f,
                "{points} grid points is not within {MIN_POINTS}..={MAX_POINTS}"
            ),
            CalibrationError::Length { expected, got } => {
                write!(f, "{got} values where {expected} are needed")
            }
            CalibrationError::GainOutOfRange { mic, point } => write!(
                f,
                "microphone {mic}'s gain at point {point} is not within {MIN_GAIN}..={MAX_GAIN}"
            ),
            CalibrationError::PhaseNotFinite { mic, point } => {
                write!(f, "microphone {mic}'s phase at point {point} is not finite")
            }
            CalibrationError::MicOutOfRange { mic, mics } => {
                write!(f, "microphone {mic} is not below {mics}")
            }
            CalibrationError::FrequencyOutOfRange => {
                write!(f, "the frequency is not within [0, 1/2] cycles per frame")
            }
            CalibrationError::Shape { mics, points } => write!(
                f,
                "a calibration of {mics} microphones at {points} points is of another shape"
            ),
        }
    }
}

impl std::error::Error for CalibrationError {}

/// A microphone's response at one frequency: a gain, a linear ratio within
/// [`MIN_GAIN`]`..=`[`MAX_GAIN`], and a phase in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Response {
    /// The gain, a linear ratio.
    pub gain: f64,
    /// The phase, in radians.
    pub phase: f64,
}

impl Response {
    /// The response as a complex number, `[gain cos phase, gain sin phase]`.
    pub(crate) fn rectangular(self) -> [f64; 2] {
        let (sin, cos) = self.phase.sin_cos();
        [self.gain * cos, self.gain * sin]
    }
}

/// How a calibration's shape differs from the shape it is held against: the
/// count of microphones, or of grid points, expected and got. Each stage that
/// reads a calibration reports it as its own error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mismatch {
    /// Another count of microphones.
    Mics { expected: usize, got: usize },
    /// Another count of grid points.
    Points { expected: usize, got: usize },
}

/// Per microphone, a gain and a phase at each of `points` frequencies evenly
/// over the band, as the [module documentation](self) states.
///
/// Its contents are checked at every entry: `mics` within 2..=64, `points`
/// within 2..=32769, every gain within [`MIN_GAIN`]`..=`[`MAX_GAIN`], every
/// phase finite. A
/// refused call changes nothing.
#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    mics: usize,
    points: usize,
    /// Microphone `m`'s point `j` at `m * points + j`.
    gains: Vec<f32>,
    /// Microphone `m`'s point `j` at `m * points + j`.
    phases: Vec<f32>,
}

impl Calibration {
    /// The calibration that states no difference: every gain 1 and every
    /// phase 0. [`Calibration::at`] then returns gain `1.0` and phase `+0.0`
    /// exactly at every frequency, whatever `points` is. Refuses `mics` or
    /// `points` out of range.
    pub fn identity(mics: usize, points: usize) -> Result<Calibration, CalibrationError> {
        shape(mics, points)?;
        Ok(Calibration {
            mics,
            points,
            gains: vec![1.0; mics * points],
            phases: vec![0.0; mics * points],
        })
    }

    /// The calibration of `mics` microphones at `points` grid points with
    /// `gains` and `phases`, microphone `m`'s point `j` at `m * points + j`
    /// in each. Refuses `mics` or `points` out of range, a list that is not
    /// `mics * points` long ([`CalibrationError::Length`]), a gain that is
    /// not within [`MIN_GAIN`]`..=`[`MAX_GAIN`] and a phase that is not
    /// finite.
    pub fn new(
        mics: usize,
        points: usize,
        gains: &[f32],
        phases: &[f32],
    ) -> Result<Calibration, CalibrationError> {
        shape(mics, points)?;
        let values = mics * points;
        length(values, gains.len())?;
        length(values, phases.len())?;
        values_check(points, gains.iter().copied(), phases.iter().copied())?;
        Ok(Calibration {
            mics,
            points,
            gains: gains.to_vec(),
            phases: phases.to_vec(),
        })
    }

    /// The count of microphones.
    pub fn mics(&self) -> usize {
        self.mics
    }

    /// The count of grid points per microphone.
    pub fn points(&self) -> usize {
        self.points
    }

    /// Microphone `mic`'s gains, one per grid point.
    ///
    /// # Panics
    ///
    /// Where `mic` is not below [`Calibration::mics`].
    pub fn gains(&self, mic: usize) -> &[f32] {
        assert!(mic < self.mics, "microphone {mic} of {}", self.mics);
        &self.gains[mic * self.points..(mic + 1) * self.points]
    }

    /// Microphone `mic`'s phases in radians, one per grid point.
    ///
    /// # Panics
    ///
    /// Where `mic` is not below [`Calibration::mics`].
    pub fn phases(&self, mic: usize) -> &[f32] {
        assert!(mic < self.mics, "microphone {mic} of {}", self.mics);
        &self.phases[mic * self.points..(mic + 1) * self.points]
    }

    /// Replaces microphone `mic`'s gains and phases, each `points` long, in
    /// place; allocates nothing. Refuses a `mic` not below `mics`, a list of
    /// another length and a value [`Calibration::new`] refuses, the error
    /// naming `mic`.
    pub fn set(
        &mut self,
        mic: usize,
        gains: &[f32],
        phases: &[f32],
    ) -> Result<(), CalibrationError> {
        if mic >= self.mics {
            return Err(CalibrationError::MicOutOfRange {
                mic,
                mics: self.mics,
            });
        }
        length(self.points, gains.len())?;
        length(self.points, phases.len())?;
        values_check(self.points, gains.iter().copied(), phases.iter().copied()).map_err(|e| {
            match e {
                CalibrationError::GainOutOfRange { point, .. } => {
                    CalibrationError::GainOutOfRange { mic, point }
                }
                CalibrationError::PhaseNotFinite { point, .. } => {
                    CalibrationError::PhaseNotFinite { mic, point }
                }
                other => other,
            }
        })?;
        let range = mic * self.points..(mic + 1) * self.points;
        self.gains[range.clone()].copy_from_slice(gains);
        self.phases[range].copy_from_slice(phases);
        Ok(())
    }

    /// Takes `other`'s values, where its `mics` and `points` are this one's;
    /// allocates nothing. Refuses another shape
    /// ([`CalibrationError::Shape`], naming `other`'s).
    pub fn copy_from(&mut self, other: &Calibration) -> Result<(), CalibrationError> {
        self.replace(other).map_err(|_| CalibrationError::Shape {
            mics: other.mics,
            points: other.points,
        })
    }

    /// Refuses a calibration of other than `mics` microphones, naming `mics`
    /// as expected and this one's count as got.
    pub(crate) fn of_mics(&self, mics: usize) -> Result<(), Mismatch> {
        if self.mics != mics {
            return Err(Mismatch::Mics {
                expected: mics,
                got: self.mics,
            });
        }
        Ok(())
    }

    /// Takes `other`'s values, as [`Calibration::copy_from`] does, refusing
    /// first other microphones and then other points, each naming this one's
    /// count as expected and `other`'s as got.
    pub(crate) fn replace(&mut self, other: &Calibration) -> Result<(), Mismatch> {
        other.of_mics(self.mics)?;
        if other.points != self.points {
            return Err(Mismatch::Points {
                expected: self.points,
                got: other.points,
            });
        }
        self.gains.copy_from_slice(&other.gains);
        self.phases.copy_from_slice(&other.phases);
        Ok(())
    }

    /// Microphone `mic`'s response at `v` cycles per frame, gain and phase
    /// each interpolated linearly between the two grid points about `v`, in
    /// `f64`:
    ///
    /// ```text
    /// x = v * 2 (P - 1);   j = min(floor(x), P - 2);   t = x - j
    /// gain  = g[j] + t (g[j+1] - g[j])
    /// phase = φ[j] + t (φ[j+1] - φ[j])
    /// ```
    ///
    /// Refuses a `mic` not below `mics` and a `v` not within `[0, 1/2]`
    /// ([`CalibrationError::FrequencyOutOfRange`]; NaN is outside it).
    pub fn at(&self, mic: usize, v: f64) -> Result<Response, CalibrationError> {
        if mic >= self.mics {
            return Err(CalibrationError::MicOutOfRange {
                mic,
                mics: self.mics,
            });
        }
        if !(0.0..=0.5).contains(&v) {
            return Err(CalibrationError::FrequencyOutOfRange);
        }
        let x = v * (2 * (self.points - 1)) as f64;
        let j = (x.floor() as usize).min(self.points - 2);
        let t = x - j as f64;
        let at = mic * self.points + j;
        let between = |values: &[f32]| {
            let low = f64::from(values[at]);
            low + t * (f64::from(values[at + 1]) - low)
        };
        Ok(Response {
            gain: between(&self.gains),
            phase: between(&self.phases),
        })
    }

    /// Saves the calibration by the layout rules of `brenn_stage::saved`:
    /// its mark, `mics` and `points`, then every gain and every phase by
    /// their bits.
    pub fn save(&self, put: &mut Put<'_>) {
        put.mark(CALIBRATION_MARK);
        put.usize(self.mics);
        put.usize(self.points);
        put.f32s(&self.gains);
        put.f32s(&self.phases);
    }

    /// A calibration [`Calibration::save`] saved, equal to it to the bit.
    /// Checks and does not adjust. Refuses another mark ([`Refused::Mark`]),
    /// bytes that end early ([`Refused::Short`]), and as a value
    /// ([`Refused::Value`]) `mics` or `points` out of range
    /// (`"calibration mics"`, `"calibration points"`) and a gain or phase
    /// [`Calibration::new`] refuses (`"calibration"`). Every value is read
    /// before anything is allocated.
    pub fn restored(take: &mut Take<'_>) -> Result<Calibration, Refused> {
        let (mics, points, gains, phases) = read(take)?;
        let mut calibration = Calibration {
            mics,
            points,
            gains: vec![0.0; mics * points],
            phases: vec![0.0; mics * points],
        };
        gains.copy_to(&mut calibration.gains);
        phases.copy_to(&mut calibration.phases);
        Ok(calibration)
    }

    /// Restores, in place, a calibration [`Calibration::save`] saved of this
    /// one's `mics` and `points`; allocates nothing. Refuses what
    /// [`Calibration::restored`] refuses, and another shape as
    /// [`Refused::Value`] `"calibration shape"`. Everything is read before
    /// anything changes, so a refusal changes nothing.
    pub fn restore(&mut self, take: &mut Take<'_>) -> Result<(), Refused> {
        let (gains, phases) = self.saved(take)?;
        gains.copy_to(&mut self.gains);
        phases.copy_to(&mut self.phases);
        Ok(())
    }

    /// Reads past a calibration [`Calibration::save`] saved, refusing as
    /// [`Calibration::restore`] does and changing nothing of `self`.
    pub(crate) fn check(&self, take: &mut Take<'_>) -> Result<(), Refused> {
        self.saved(take).map(|_| ())
    }

    /// The values of a saved calibration of this one's shape, `take` moved
    /// past it.
    fn saved<'a>(
        &self,
        take: &mut Take<'a>,
    ) -> Result<(brenn_stage::saved::F32s<'a>, brenn_stage::saved::F32s<'a>), Refused> {
        let mut shape = take.clone();
        shape.mark(CALIBRATION_MARK)?;
        let mics = shape.usize("calibration mics")?;
        let points = shape.usize("calibration points")?;
        if mics != self.mics || points != self.points {
            return Err(Refused::Value {
                what: "calibration shape",
            });
        }
        let (_, _, gains, phases) = read(take)?;
        Ok((gains, phases))
    }
}

/// Reads a saved calibration's shape and values, checked, without copying
/// them out.
fn read<'a>(
    take: &mut Take<'a>,
) -> Result<
    (
        usize,
        usize,
        brenn_stage::saved::F32s<'a>,
        brenn_stage::saved::F32s<'a>,
    ),
    Refused,
> {
    let mut ahead = take.clone();
    ahead.mark(CALIBRATION_MARK)?;
    let mics = ahead.usize("calibration mics")?;
    if !(MIN_MICS..=MAX_MICS).contains(&mics) {
        return Err(Refused::Value {
            what: "calibration mics",
        });
    }
    let points = ahead.usize("calibration points")?;
    if !(MIN_POINTS..=MAX_POINTS).contains(&points) {
        return Err(Refused::Value {
            what: "calibration points",
        });
    }
    let gains = ahead.f32s(mics * points)?;
    let phases = ahead.f32s(mics * points)?;
    values_check(points, gains.iter(), phases.iter()).map_err(|_| Refused::Value {
        what: "calibration",
    })?;
    *take = ahead;
    Ok((mics, points, gains, phases))
}

/// Refuses `mics` or `points` out of range.
fn shape(mics: usize, points: usize) -> Result<(), CalibrationError> {
    if !(MIN_MICS..=MAX_MICS).contains(&mics) {
        return Err(CalibrationError::MicsOutOfRange { mics });
    }
    if !(MIN_POINTS..=MAX_POINTS).contains(&points) {
        return Err(CalibrationError::PointsOutOfRange { points });
    }
    Ok(())
}

/// Refuses a list of `got` values where `expected` are needed.
fn length(expected: usize, got: usize) -> Result<(), CalibrationError> {
    if got != expected {
        return Err(CalibrationError::Length { expected, got });
    }
    Ok(())
}

/// Refuses the first gain that is not within [`MIN_GAIN`]`..=`[`MAX_GAIN`]
/// (NaN included), then the first phase that is not finite, value `i` being
/// microphone `i / points`'s point `i % points`.
fn values_check(
    points: usize,
    gains: impl Iterator<Item = f32>,
    phases: impl Iterator<Item = f32>,
) -> Result<(), CalibrationError> {
    for (i, gain) in gains.enumerate() {
        if !(MIN_GAIN..=MAX_GAIN).contains(&gain) {
            return Err(CalibrationError::GainOutOfRange {
                mic: i / points,
                point: i % points,
            });
        }
    }
    for (i, phase) in phases.enumerate() {
        if !phase.is_finite() {
            return Err(CalibrationError::PhaseNotFinite {
                mic: i / points,
                point: i % points,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Three microphones at five points, every value distinct.
    fn stated() -> Calibration {
        let gains: Vec<f32> = (0..15).map(|i| 0.5 + 0.1 * i as f32).collect();
        let phases: Vec<f32> = (0..15).map(|i| -0.3 * i as f32).collect();
        Calibration::new(3, 5, &gains, &phases).unwrap()
    }

    fn saved(calibration: &Calibration) -> Vec<u8> {
        let mut bytes = Vec::new();
        calibration.save(&mut Put::new(&mut bytes));
        bytes
    }

    /// Where in saved bytes value `i` of the gains sits: the mark, then two
    /// counts of eight bytes.
    fn gain_at(i: usize) -> usize {
        4 + 8 + 8 + 4 * i
    }

    fn with_float(bytes: &[u8], at: usize, value: f32) -> Vec<u8> {
        let mut out = bytes.to_vec();
        out[at..at + 4].copy_from_slice(&value.to_bits().to_le_bytes());
        out
    }

    fn with_count(bytes: &[u8], at: usize, value: u64) -> Vec<u8> {
        let mut out = bytes.to_vec();
        out[at..at + 8].copy_from_slice(&value.to_le_bytes());
        out
    }

    #[test]
    fn the_ranges_are_a_layouts_microphones_and_the_largest_blocks_bins() {
        assert_eq!(
            (MIN_MICS, MAX_MICS),
            (crate::array::MIN_MICS, crate::array::MAX_MICS)
        );
        assert_eq!(MAX_POINTS, crate::spectrum::MAX_BLOCK + 1);
    }

    #[test]
    fn replace_refuses_other_microphones_then_other_points() {
        let held = Calibration::identity(3, 5).unwrap();
        let mut c = held.clone();
        assert_eq!(
            c.replace(&Calibration::identity(4, 4).unwrap()),
            Err(Mismatch::Mics {
                expected: 3,
                got: 4
            })
        );
        assert_eq!(
            c.replace(&Calibration::identity(3, 4).unwrap()),
            Err(Mismatch::Points {
                expected: 5,
                got: 4
            })
        );
        assert_eq!(c, held);
        c.replace(&stated()).unwrap();
        assert_eq!(c, stated());
        assert_eq!(stated().of_mics(3), Ok(()));
        assert_eq!(
            stated().of_mics(2),
            Err(Mismatch::Mics {
                expected: 2,
                got: 3
            })
        );
    }

    #[test]
    fn a_response_in_rectangular_form_is_gain_times_its_phasor() {
        let [re, im] = Response {
            gain: 2.0,
            phase: PI / 3.0,
        }
        .rectangular();
        assert!((re - 1.0).abs() < 1e-12, "{re}");
        assert!((im - 3f64.sqrt()).abs() < 1e-12, "{im}");
        let identity = Response {
            gain: 1.0,
            phase: 0.0,
        };
        assert_eq!(
            identity.rectangular().map(f64::to_bits),
            [1.0, 0.0].map(f64::to_bits)
        );
    }

    #[test]
    fn new_keeps_what_it_is_given_microphone_by_microphone() {
        let c = stated();
        assert_eq!((c.mics(), c.points()), (3, 5));
        for m in 0..3 {
            let gains: Vec<f32> = (0..5).map(|j| 0.5 + 0.1 * (m * 5 + j) as f32).collect();
            let phases: Vec<f32> = (0..5).map(|j| -0.3 * (m * 5 + j) as f32).collect();
            assert_eq!(c.gains(m), &gains[..]);
            assert_eq!(c.phases(m), &phases[..]);
        }
    }

    #[test]
    fn new_and_identity_refuse_a_shape_out_of_range() {
        for mics in [0, 1, 65] {
            assert_eq!(
                Calibration::identity(mics, 2),
                Err(CalibrationError::MicsOutOfRange { mics })
            );
            assert_eq!(
                Calibration::new(mics, 2, &[], &[]),
                Err(CalibrationError::MicsOutOfRange { mics })
            );
        }
        for points in [0, 1, 32770] {
            assert_eq!(
                Calibration::identity(2, points),
                Err(CalibrationError::PointsOutOfRange { points })
            );
            assert_eq!(
                Calibration::new(2, points, &[], &[]),
                Err(CalibrationError::PointsOutOfRange { points })
            );
        }
        assert!(Calibration::identity(64, 32769).is_ok());
    }

    #[test]
    fn new_refuses_a_length_a_gain_and_a_phase() {
        let ones = [1.0f32; 6];
        let zeros = [0.0f32; 6];
        assert_eq!(
            Calibration::new(2, 3, &ones[..5], &zeros),
            Err(CalibrationError::Length {
                expected: 6,
                got: 5
            })
        );
        assert_eq!(
            Calibration::new(2, 3, &ones, &[0.0; 7]),
            Err(CalibrationError::Length {
                expected: 6,
                got: 7
            })
        );
        for bad in [0.0, -0.0, -1.0, f32::NAN, f32::INFINITY] {
            let mut gains = ones;
            gains[4] = bad;
            assert_eq!(
                Calibration::new(2, 3, &gains, &zeros),
                Err(CalibrationError::GainOutOfRange { mic: 1, point: 1 }),
                "{bad}"
            );
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut phases = zeros;
            phases[2] = bad;
            assert_eq!(
                Calibration::new(2, 3, &ones, &phases),
                Err(CalibrationError::PhaseNotFinite { mic: 0, point: 2 }),
                "{bad}"
            );
        }
        // Either end of the band takes any finite phase.
        let mut phases = zeros;
        phases[0] = 0.3;
        phases[5] = -1.7;
        assert!(Calibration::new(2, 3, &ones, &phases).is_ok());
    }

    #[test]
    fn a_gain_is_accepted_within_its_range_and_refused_outside_it() {
        let zeros = [0.0f32; 6];
        for good in [1e-6f32, 1e6, MIN_GAIN, MAX_GAIN] {
            let mut gains = [1.0f32; 6];
            gains[4] = good;
            let c = Calibration::new(2, 3, &gains, &zeros).unwrap();
            assert_eq!(c.gains(1)[1], good);
            let mut d = Calibration::identity(2, 3).unwrap();
            d.set(1, &gains[3..], &zeros[3..]).unwrap();
            assert_eq!(d, c);
        }
        let subnormal = f32::from_bits(1);
        assert!(subnormal.is_subnormal());
        for bad in [9e-7f32, 1.1e6, subnormal, f32::INFINITY] {
            let mut gains = [1.0f32; 6];
            gains[4] = bad;
            assert_eq!(
                Calibration::new(2, 3, &gains, &zeros),
                Err(CalibrationError::GainOutOfRange { mic: 1, point: 1 }),
                "{bad}"
            );
            let mut d = Calibration::identity(2, 3).unwrap();
            assert_eq!(
                d.set(1, &gains[3..], &zeros[3..]),
                Err(CalibrationError::GainOutOfRange { mic: 1, point: 1 }),
                "{bad}"
            );
            assert_eq!(d, Calibration::identity(2, 3).unwrap());
        }
    }

    #[test]
    fn set_replaces_one_microphone_and_a_refusal_changes_nothing() {
        let mut c = stated();
        c.set(1, &[2.0; 5], &[0.25; 5]).unwrap();
        assert_eq!(c.gains(1), &[2.0; 5]);
        assert_eq!(c.phases(1), &[0.25; 5]);
        let before = stated();
        assert_eq!(c.gains(0), before.gains(0));
        assert_eq!(c.phases(2), before.phases(2));

        let kept = c.clone();
        assert_eq!(
            c.set(3, &[1.0; 5], &[0.0; 5]),
            Err(CalibrationError::MicOutOfRange { mic: 3, mics: 3 })
        );
        assert_eq!(
            c.set(0, &[1.0; 4], &[0.0; 5]),
            Err(CalibrationError::Length {
                expected: 5,
                got: 4
            })
        );
        assert_eq!(
            c.set(0, &[1.0; 5], &[0.0; 6]),
            Err(CalibrationError::Length {
                expected: 5,
                got: 6
            })
        );
        assert_eq!(
            c.set(2, &[1.0, 1.0, 1.0, 0.0, 1.0], &[0.0; 5]),
            Err(CalibrationError::GainOutOfRange { mic: 2, point: 3 })
        );
        assert_eq!(
            c.set(2, &[1.0; 5], &[0.0, f32::NAN, 0.0, 0.0, 0.0]),
            Err(CalibrationError::PhaseNotFinite { mic: 2, point: 1 })
        );
        assert_eq!(c, kept);
    }

    #[test]
    fn copy_from_takes_another_of_its_shape_and_refuses_the_rest() {
        let mut c = Calibration::identity(3, 5).unwrap();
        c.copy_from(&stated()).unwrap();
        assert_eq!(c, stated());

        let kept = c.clone();
        for (mics, points) in [(2, 5), (3, 4), (4, 5)] {
            assert_eq!(
                c.copy_from(&Calibration::identity(mics, points).unwrap()),
                Err(CalibrationError::Shape { mics, points })
            );
        }
        assert_eq!(c, kept);
    }

    #[test]
    fn at_refuses_a_microphone_and_a_frequency_out_of_range() {
        let c = stated();
        assert_eq!(
            c.at(3, 0.1),
            Err(CalibrationError::MicOutOfRange { mic: 3, mics: 3 })
        );
        for v in [-1e-9, 0.5 + 1e-9, f64::NAN, f64::INFINITY] {
            assert_eq!(
                c.at(0, v),
                Err(CalibrationError::FrequencyOutOfRange),
                "{v}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "microphone 3 of 3")]
    fn gains_panics_on_a_microphone_out_of_range() {
        stated().gains(3);
    }

    #[test]
    #[should_panic(expected = "microphone 3 of 3")]
    fn phases_panics_on_a_microphone_out_of_range() {
        stated().phases(3);
    }

    #[test]
    fn at_returns_the_stored_value_at_each_grid_point() {
        let c = stated();
        for m in 0..3 {
            for j in 0..5 {
                let r = c.at(m, j as f64 / 8.0).unwrap();
                assert_eq!(r.gain, f64::from(c.gains(m)[j]), "{m} {j}");
                assert_eq!(r.phase, f64::from(c.phases(m)[j]), "{m} {j}");
            }
        }
    }

    #[test]
    fn midway_between_two_points_at_returns_the_mean_of_each() {
        let c = stated();
        for m in 0..3 {
            for j in 0..4 {
                let r = c.at(m, (j as f64 + 0.5) / 8.0).unwrap();
                let gains = c.gains(m);
                let phases = c.phases(m);
                let gain = (f64::from(gains[j]) + f64::from(gains[j + 1])) / 2.0;
                let phase = (f64::from(phases[j]) + f64::from(phases[j + 1])) / 2.0;
                assert!((r.gain - gain).abs() < 1e-12, "{m} {j}");
                assert!((r.phase - phase).abs() < 1e-12, "{m} {j}");
            }
        }
    }

    #[test]
    fn a_pure_delay_at_two_points_is_exact_at_every_frequency() {
        // Microphone 1 records 0.75 frames late, at a gain of 1.2.
        let tau = 0.75f64;
        let end = (-PI * tau) as f32;
        let c = Calibration::new(2, 2, &[1.0, 1.0, 1.2, 1.2], &[0.0, 0.0, 0.0, end]).unwrap();
        for i in 0..=100 {
            let v = i as f64 / 200.0;
            let r = c.at(1, v).unwrap();
            let expected = -2.0 * PI * v * tau;
            assert!(
                (r.phase - expected).abs() < 1e-6,
                "{v}: {} {expected}",
                r.phase
            );
            assert_eq!(r.gain, f64::from(1.2f32));
            assert_eq!(
                c.at(0, v).unwrap(),
                Response {
                    gain: 1.0,
                    phase: 0.0
                }
            );
        }
    }

    #[test]
    fn identity_is_gain_one_and_phase_positive_zero_everywhere() {
        for points in [2, 257] {
            let c = Calibration::identity(4, points).unwrap();
            for m in 0..4 {
                for i in 0..=1024 {
                    let r = c.at(m, i as f64 / 2048.0).unwrap();
                    assert_eq!(r.gain.to_bits(), 1.0f64.to_bits(), "{points} {m} {i}");
                    assert_eq!(r.phase.to_bits(), 0.0f64.to_bits(), "{points} {m} {i}");
                }
                assert_eq!(c.gains(m), &vec![1.0; points][..]);
                assert_eq!(c.phases(m), &vec![0.0; points][..]);
            }
        }
    }

    #[test]
    fn errors_say_what_was_refused() {
        assert_eq!(
            CalibrationError::GainOutOfRange { mic: 1, point: 2 }.to_string(),
            "microphone 1's gain at point 2 is not within 0.000001..=1000000"
        );
        assert_eq!(
            CalibrationError::Shape { mics: 2, points: 3 }.to_string(),
            "a calibration of 2 microphones at 3 points is of another shape"
        );
    }

    #[test]
    fn a_calibration_restores_to_the_bit_and_saves_the_same_bytes() {
        for c in [stated(), Calibration::identity(4, 257).unwrap()] {
            let bytes = saved(&c);
            assert_eq!(bytes.len(), 20 + 8 * c.mics() * c.points());
            let mut take = Take::new(&bytes);
            let restored = Calibration::restored(&mut take).unwrap();
            take.finish().unwrap();
            assert_eq!(restored, c);
            // Every float is saved by its bits, so equal bytes are equal bits.
            assert_eq!(saved(&restored), bytes);
        }
    }

    #[test]
    fn saved_bytes_cut_short_are_refused() {
        let bytes = saved(&stated());
        for end in 0..bytes.len() {
            assert!(
                matches!(
                    Calibration::restored(&mut Take::new(&bytes[..end])),
                    Err(Refused::Short { .. })
                ),
                "cut at {end}"
            );
        }
    }

    #[test]
    fn another_mark_is_refused() {
        let mut bytes = saved(&stated());
        bytes[3] ^= 1;
        assert!(matches!(
            Calibration::restored(&mut Take::new(&bytes)),
            Err(Refused::Mark {
                expected: CALIBRATION_MARK,
                ..
            })
        ));
    }

    #[test]
    fn a_saved_value_out_of_range_is_refused() {
        let bytes = saved(&stated());
        let refused = |bytes: &[u8]| Calibration::restored(&mut Take::new(bytes)).unwrap_err();
        for mics in [0, 1, 65, u64::MAX] {
            assert_eq!(
                refused(&with_count(&bytes, 4, mics)),
                Refused::Value {
                    what: "calibration mics"
                },
                "{mics}"
            );
        }
        for points in [0, 1, 32770, u64::MAX] {
            assert_eq!(
                refused(&with_count(&bytes, 12, points)),
                Refused::Value {
                    what: "calibration points"
                },
                "{points}"
            );
        }
        for gain in [0.0, -0.5, f32::NAN, 9e-7, 1.1e6, f32::from_bits(1)] {
            assert_eq!(
                refused(&with_float(&bytes, gain_at(7), gain)),
                Refused::Value {
                    what: "calibration"
                },
                "{gain}"
            );
        }
        // The phases follow the fifteen gains.
        assert_eq!(
            refused(&with_float(&bytes, gain_at(15 + 9), f32::INFINITY)),
            Refused::Value {
                what: "calibration"
            }
        );
    }

    #[test]
    fn counts_the_bytes_cannot_hold_are_refused_before_anything_is_read_out() {
        // The largest shape names 8 MB of values that are not there: refused
        // as short by the bounded read, before any vector is made.
        let bytes = saved(&stated());
        let large = with_count(&with_count(&bytes, 4, 64), 12, 32769);
        assert!(matches!(
            Calibration::restored(&mut Take::new(&large)),
            Err(Refused::Short { .. })
        ));
    }

    #[test]
    fn restore_in_place_equals_restored_and_a_refusal_changes_nothing() {
        let bytes = saved(&stated());
        let mut c = Calibration::identity(3, 5).unwrap();
        let mut take = Take::new(&bytes);
        c.restore(&mut take).unwrap();
        take.finish().unwrap();
        assert_eq!(c, Calibration::restored(&mut Take::new(&bytes)).unwrap());

        for (mics, points) in [(2, 5), (3, 4)] {
            let mut other = Calibration::identity(mics, points).unwrap();
            let kept = other.clone();
            let mut take = Take::new(&bytes);
            assert_eq!(
                other.restore(&mut take),
                Err(Refused::Value {
                    what: "calibration shape"
                })
            );
            assert_eq!(other, kept);
            assert_eq!(take.left(), bytes.len());
        }

        let mut target = Calibration::identity(3, 5).unwrap();
        let kept = target.clone();
        for end in 0..bytes.len() {
            assert!(target.restore(&mut Take::new(&bytes[..end])).is_err());
            assert_eq!(target, kept, "cut at {end}");
        }
        let bad = with_float(&bytes, gain_at(14), -1.0);
        assert_eq!(
            target.restore(&mut Take::new(&bad)),
            Err(Refused::Value {
                what: "calibration"
            })
        );
        assert_eq!(target, kept);
    }
}
