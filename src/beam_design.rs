//! The design of a beam's filters from a field and a region: the loading
//! rule, the weights and their realisation as a filter per microphone.
//! A design reads a region's centre, and each known place's, through
//! [`crate::array::Layout::arrivals`] and never its width.
//!
//! [`Weights`] holds a layout's travel times, a [`Calibration`] and the
//! working space of the weights at one frequency, all allocated at
//! construction. [`Design`] holds one and a transform, and writes a beam's
//! filters into a [`Bank`]; a beam applied to block spectra takes the
//! weights alone.
//!
//! Everything is said of the raw channels, the ones a beam sums. At `v`
//! cycles per frame microphone `m`'s response is `r_m = c_m(v) / ρ(v)`:
//! `c_m(v)` the calibration's gain and phase there ([`Calibration::at`]),
//! and `ρ(v) = sqrt((1 / M) Σ_m |c_m(v)|^2)` the microphones' root-mean-square
//! gain, so that `(1 / M) Σ_m |r_m|^2 = 1` and a gain common to every
//! microphone changes nothing. A region whose arrival at `m` is of advance
//! `a_m` and gain `γ_m` has the steering vector
//! `d_m = r_m γ_m exp(+2 pi i v a_m)`, and a source `S` there reaches the
//! output of weights with `w^H d = 1` as `S ρ(v)`: the source as a
//! microphone of the array's root-mean-square response would record it. The
//! field at bin `k` of an `n`-point transform, `v = k / n` cycles per frame,
//! is one of two:
//!
//! - the model field, sound arriving equally from every direction: between
//!   microphones `m` and `n`, `t_mn` frames of travel apart, the coherence
//!   `r_m conj(r_n) sinc(2 v t_mn)`; plus, for each place the caller knows
//!   to hold a noise source, `a d(g, v) d(g, v)^H`, `a` the known power and
//!   `d(g, v)` the place's steering vector, calibrated as the region's. Its
//!   least loading is `1e-4`, against a mean diagonal of 1;
//! - a learned covariance handed in, divided by its mean diagonal, where its
//!   bin has at least `settled` updates and a mean diagonal above zero. It
//!   is of the raw channels and is read as it is. Its least loading is the
//!   caller's.
//!
//! With no loading the weights are `C^-H w°`, `C = diag(r)` and `w°` those
//! of a calibration that states no difference: the beam equalises the
//! microphones and then does what it would. Where the calibration states
//! phase alone that holds at every loading. Where it states gains that
//! differ, the loading and the white noise gain `1 / (w^H w)` count noise
//! independent between the raw channels and equal in each; the model field's
//! diagonal is `|r_m|^2`, of mean 1. The floor on the white noise gain
//! is the caller's figure times the level towards the region,
//! `L = Σ_m |r_m|^2 γ_m^2 / Σ_m γ_m^2`: 1 with a calibration that states no
//! difference and wherever the region is far, and never more than the
//! matched weights' white noise gain `|d|^2`, so the floor can always be
//! met. A microphone stated quiet lowers `L` by its share and is not
//! weighted up without `w^H w` showing it.
//!
//! It is solved as a Hermitian matrix: a complex Cholesky factor and complex
//! substitutions in `f64`, [`cholesky`] and [`substitute`], at any order. The
//! model field with no known place and a calibration that states no phase is
//! real, and its imaginary parts are exact zeros throughout.
//!
//! **Clocks.** Frames are of the microphones' one clock: `lag`, `half_width`
//! and the travel times are in its frames, the layout's frames per metre is
//! of it, and "cycles per frame" is of it, the calibration's frequencies
//! included, at that clock's nominal rate. It reads no rate. A learned
//! covariance is on no clock; it is taken as of blocks of `n / 2` frames of
//! that clock, and its bin `k` as the transform's bin `k`.

use crate::array::{Arrival, ArrivalError, Layout};
use crate::buffer::filled;
use crate::calibration::{Calibration, Mismatch};
use crate::complex64::{conj, conj_times, times};
use crate::fft::Fft;
use crate::filter_bank::Bank;
use crate::noise::Learned;
use crate::region::Region;
use crate::spectrum::Complex;
use std::f64::consts::PI;

/// The least loading of the model field, against a mean diagonal of 1, and
/// the greatest the rule tries.
const LOADING_MIN: f64 = 1e-4;
const LOADING_MAX: f64 = 1e2;
/// The halvings of `ln` loading between the two.
const HALVINGS: usize = 40;

/// `lag = ceil(reach) + half_width`: the frames of a filter on each side of
/// its centre, for `layout` at `half_width`.
pub(crate) fn lag(layout: &Layout, half_width: usize) -> usize {
    f64::from(layout.reach()).ceil() as usize + half_width
}

/// Which step of the loading rule chose a frequency's weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Loading {
    /// The least loading met the floor.
    Least,
    /// The loading was found by halving.
    Solved,
    /// No loading met it: the matched weights.
    Matched,
}

/// What a design reads besides its region.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Given<'a, 'b> {
    /// Places known to hold a noise source, each a source of `known_power`
    /// in the model field.
    pub(crate) known: &'b [Region],
    /// The power of each known place against the model field's unit
    /// diagonal.
    pub(crate) known_power: f64,
    /// Statistics learned, of blocks of `n / 2` frames.
    pub(crate) noise: Option<Learned<'a>>,
    /// The least count of updates at which a bin's statistics are read.
    pub(crate) settled: u32,
    /// The least loading of a learned bin, against a mean diagonal of 1.
    pub(crate) loading: f64,
}

/// The model field and nothing else: the superdirective beam.
pub(crate) const NOTHING: Given<'static, 'static> = Given {
    known: &[],
    known_power: 0.0,
    noise: None,
    settled: 1,
    loading: LOADING_MIN,
};

/// Why a design was refused, in the order it checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// The layout refuses the region.
    Region(ArrivalError),
    /// More known places than the design holds room for.
    TooManyKnown { given: usize, most: usize },
    /// The layout refuses known place `index`.
    Known { index: usize, error: ArrivalError },
    /// Statistics of blocks of `got` frames where the design's are `expected`.
    Block { expected: usize, got: usize },
    /// Statistics of `got` microphones where the layout has `expected`.
    Mics { expected: usize, got: usize },
    /// A bin of the statistics that is read holds a value that is not finite,
    /// or does not factor once loaded.
    Statistics { bin: usize },
}

/// Why [`Weights::place`] was refused, in the order it checks: the first
/// three of [`Refusal`]'s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placing {
    /// The layout refuses the region.
    Region(ArrivalError),
    /// More known places than there is room for.
    TooManyKnown { given: usize, most: usize },
    /// The layout refuses known place `index`.
    Known { index: usize, error: ArrivalError },
}

impl From<Placing> for Refusal {
    fn from(placing: Placing) -> Refusal {
        match placing {
            Placing::Region(error) => Refusal::Region(error),
            Placing::TooManyKnown { given, most } => Refusal::TooManyKnown { given, most },
            Placing::Known { index, error } => Refusal::Known { index, error },
        }
    }
}

/// A layout, a configuration and the working space of a design, all
/// allocated at construction: the weights at each frequency, the transform
/// that realises them as filters, and the filters' spectra.
#[derive(Clone, Debug)]
pub(crate) struct Design {
    pub(crate) weights: Weights,
    half_width: usize,
    /// `ceil(reach) + half_width`, in frames.
    pub(crate) lag: usize,
    /// The transform's length, a power of two at or above `4 * lag`.
    n: usize,
    fft: Fft,
    /// Per microphone, at `m * n`, its filter's spectrum and then, after the
    /// inverse transform, its taps before the window.
    spectra: Vec<Complex>,
}

/// A layout's travel times, a calibration, a region's arrivals and known
/// places', and the working space of the weights at one frequency, all
/// allocated at construction: the microphones' responses, the field, its
/// loaded factor and the loading rule.
///
/// **Clocks.** The travel times and advances are frames of the microphones'
/// one clock, and a frequency is cycles per frame of it, the calibration's
/// included. It reads no rate.
#[derive(Clone, Debug)]
pub(crate) struct Weights {
    layout: Layout,
    /// The one copy of the calibration in a stage that holds this.
    calibration: Calibration,
    mics: usize,
    floor: f64,
    /// Frames of travel between microphones `m` and `n`, at `m * mics + n`.
    pub(crate) travel: Vec<f64>,
    arrivals: Vec<Arrival>,
    /// The known places' arrivals, place `r` at `r * mics..(r + 1) * mics`;
    /// room for as many places as the design was built for.
    known: Vec<Arrival>,
    /// The count of known places the design in hand reads, and their power.
    places: usize,
    known_power: f64,
    /// Each microphone's response `r_m = c_m / ρ` at the frequency in hand,
    /// real and imaginary parts.
    responses: Vec<[f64; 2]>,
    /// The level towards the region held at the frequency in hand, `L`, by
    /// which the floor is multiplied.
    level: f64,
    /// The field at one frequency, `mics * mics`, row `m` then column `n`,
    /// Hermitian; real and imaginary parts.
    field: Vec<[f64; 2]>,
    /// The loaded field's Cholesky factor, lower, `mics * mics`; the upper
    /// triangle is left as the field's.
    factor: Vec<[f64; 2]>,
    /// The steering vector, the solution against the factor, and the weights
    /// chosen, real and imaginary parts.
    d: Vec<[f64; 2]>,
    z: Vec<[f64; 2]>,
    w: Vec<[f64; 2]>,
}

impl Design {
    /// A design for `layout`'s microphones as `calibration` states them,
    /// with filters of `half_width` about each microphone's delay, the floor
    /// `floor` on the white noise gain, an `n`-point transform, and room for
    /// `known_places` known places. `n` is a power of two at or above
    /// `4 * lag`, and the calibration is of the layout's microphones; a
    /// caller refuses what would break either before it calls.
    ///
    /// Each filter is windowed over `half_width` frames about
    /// `lag + a_m - τ_m`, `τ_m` the delay the calibration states for
    /// microphone `m` ([`stated_delay`]), in frames of the microphones'
    /// clock, and zero where it states no phase: a delay it states is undone
    /// whole. A response whose delay varies with frequency is windowed about
    /// one centre and keeps a cost in the pass band, tenths of a dB where the
    /// delay varies by a few frames at a `half_width` of 64, which a longer
    /// `half_width` lowers. `lag`, the taps and the timing do not change with
    /// the calibration; what of a window passes the taps' ends is cut, and a
    /// delay of the order of `half_width` is the caller's alignment and not a
    /// calibration's.
    pub(crate) fn new(
        layout: &Layout,
        calibration: &Calibration,
        half_width: usize,
        floor: f32,
        n: usize,
        known_places: usize,
    ) -> Design {
        let mics = layout.mics();
        let lag = lag(layout, half_width);
        assert!(
            n.is_power_of_two() && 4 * lag <= n,
            "a transform of {n} points for a lag of {lag}"
        );
        Design {
            weights: Weights::new(layout, calibration, floor, known_places)
                .expect("the allocator refused a design's working space"),
            half_width,
            lag,
            n,
            fft: Fft::new(n),
            spectra: vec![Complex::ZERO; mics * n],
        }
    }

    /// The calibration every design is made with.
    pub(crate) fn calibration(&self) -> &Calibration {
        self.weights.calibration()
    }

    /// Replaces the calibration the next design is made with, as
    /// [`Weights::set_calibration`] does.
    pub(crate) fn set_calibration(&mut self, calibration: &Calibration) -> Result<(), Mismatch> {
        self.weights.set_calibration(calibration)
    }

    /// Designs beam `beam`'s filters in `bank` for `region` against the
    /// model field alone. Refuses what [`Layout::arrivals`] refuses, before
    /// it writes any filter.
    pub(crate) fn steer(
        &mut self,
        bank: &mut Bank,
        beam: usize,
        region: &Region,
    ) -> Result<(), ArrivalError> {
        self.design(bank, beam, region, &NOTHING)
            .map_err(|refusal| match refusal {
                Refusal::Region(error) => error,
                other => unreachable!("the model field alone was refused: {other:?}"),
            })
    }

    /// Designs beam `beam`'s filters in `bank` for `region` from what is
    /// `given`. Refuses, in the order of [`Refusal`]'s variants and before it
    /// writes any filter: a region the layout refuses, more known places
    /// than the design has room for, a known place the layout refuses,
    /// statistics of another block or count of microphones, and statistics a
    /// bin of which is read and holds a value that is not finite or does not
    /// factor.
    ///
    /// The filters are the real part of the inverse transform of the
    /// weights, so at bins 0 and `n / 2` they realise the real part of the
    /// calibrated weights.
    pub(crate) fn design(
        &mut self,
        bank: &mut Bank,
        beam: usize,
        region: &Region,
        given: &Given<'_, '_>,
    ) -> Result<(), Refusal> {
        self.weights.place(region, given.known, given.known_power)?;
        let (mics, n, lag) = (self.weights.mics, self.n, self.lag);
        if let Some(noise) = given.noise {
            if noise.block() != n / 2 {
                return Err(Refusal::Block {
                    expected: n / 2,
                    got: noise.block(),
                });
            }
            if noise.mics() != mics {
                return Err(Refusal::Mics {
                    expected: mics,
                    got: noise.mics(),
                });
            }
        }
        for k in 0..=n / 2 {
            let v = k as f64 / n as f64;
            self.bin(k, given)?;
            let (sin, cos) = (-2.0 * PI * v * lag as f64).sin_cos();
            for m in 0..mics {
                // conj(w_m) times exp(-2 pi i v lag).
                let [re, im] = self.weights.w[m];
                let (re, im) = (re * cos + im * sin, re * sin - im * cos);
                let im = if k == n / 2 { 0.0 } else { im };
                self.spectra[m * n + k] = Complex::new(re as f32, im as f32);
            }
        }
        let taps = bank.taps();
        let half = self.half_width as f64;
        let filters = bank.filters_mut(beam);
        for m in 0..mics {
            let spectrum = &mut self.spectra[m * n..(m + 1) * n];
            for k in n / 2 + 1..n {
                spectrum[k] = spectrum[n - k].conj();
            }
            self.fft.inverse(spectrum);
            let centre = lag as f64 + self.weights.arrivals[m].advance
                - stated_delay(&self.weights.calibration, m);
            let filter = &mut filters[m * taps..(m + 1) * taps];
            for (j, h) in filter.iter_mut().enumerate() {
                let k = taps - 1 - j;
                let t = k as f64 - centre;
                let window = if t.abs() < half {
                    0.5 + 0.5 * (PI * t / half).cos()
                } else {
                    0.0
                };
                *h = (f64::from(spectrum[k].re) * window) as f32;
            }
        }
        Ok(())
    }

    /// The weights at bin `k`, `v = k / n` cycles per frame, as
    /// [`Weights::bin`] gives them.
    fn bin(&mut self, k: usize, given: &Given<'_, '_>) -> Result<(Loading, f64), Refusal> {
        self.weights.bin(k as f64 / self.n as f64, k, given)
    }
}

impl Weights {
    /// The working space for `layout`'s microphones as `calibration` states
    /// them, cloned, with the floor `floor` on the white noise gain and room
    /// for `known_places` known places, no region placed; `None` where the
    /// allocator refuses it. The calibration is of the layout's microphones;
    /// a caller refuses another before it calls.
    pub(crate) fn new(
        layout: &Layout,
        calibration: &Calibration,
        floor: f32,
        known_places: usize,
    ) -> Option<Weights> {
        let still = Arrival {
            advance: 0.0,
            gain: 1.0,
        };
        let mics = layout.mics();
        assert_eq!(
            calibration.mics(),
            mics,
            "a calibration of other microphones than the layout's"
        );
        let mut travel = filled(mics * mics, 0.0)?;
        for m in 0..mics {
            for k in 0..mics {
                travel[m * mics + k] = layout.travel(m, k);
            }
        }
        Some(Weights {
            layout: layout.clone(),
            calibration: calibration.clone(),
            mics,
            floor: f64::from(floor),
            travel,
            arrivals: filled(mics, still)?,
            known: filled(known_places.checked_mul(mics)?, still)?,
            places: 0,
            known_power: 0.0,
            responses: filled(mics, [1.0, 0.0])?,
            level: 1.0,
            field: filled(mics * mics, [0.0; 2])?,
            factor: filled(mics * mics, [0.0; 2])?,
            d: filled(mics, [0.0; 2])?,
            z: filled(mics, [0.0; 2])?,
            w: filled(mics, [0.0; 2])?,
        })
    }

    /// The calibration the weights are made with.
    pub(crate) fn calibration(&self) -> &Calibration {
        &self.calibration
    }

    /// Replaces the calibration the next weights are made with, in place and
    /// allocating nothing. Refuses, changing nothing, a calibration of
    /// another count of microphones or points, as [`Calibration::replace`]
    /// does.
    pub(crate) fn set_calibration(&mut self, calibration: &Calibration) -> Result<(), Mismatch> {
        self.calibration.replace(calibration)
    }

    /// Holds `region`'s arrivals and the known places', each a source of
    /// `known_power` in the model field. Refuses, in this order: a region
    /// the layout refuses, more known places than there is room for, and a
    /// known place the layout refuses; what was held before a refusal is not
    /// kept.
    pub(crate) fn place(
        &mut self,
        region: &Region,
        known: &[Region],
        known_power: f64,
    ) -> Result<(), Placing> {
        self.place_alone(region).map_err(Placing::Region)?;
        let mics = self.mics;
        let most = self.known.len() / mics;
        if known.len() > most {
            return Err(Placing::TooManyKnown {
                given: known.len(),
                most,
            });
        }
        for (index, place) in known.iter().enumerate() {
            self.layout
                .arrivals(place, &mut self.known[index * mics..(index + 1) * mics])
                .map_err(|error| Placing::Known { index, error })?;
        }
        self.places = known.len();
        self.known_power = known_power;
        Ok(())
    }

    /// Holds `region`'s arrivals and no known place. Refuses a region
    /// the layout refuses; what was held before a refusal is not kept.
    pub(crate) fn place_alone(&mut self, region: &Region) -> Result<(), ArrivalError> {
        self.places = 0;
        self.known_power = 0.0;
        self.layout.arrivals(region, &mut self.arrivals)
    }

    /// The weights at `v` cycles per frame for the region and known places
    /// held, against the model field: the superdirective beam's, with a
    /// source of the power held at each known place. Returns the step of the
    /// loading rule that chose them and the loading taken, infinite for the
    /// matched weights; the weights are then [`Weights::chosen`] and the
    /// steering vector's direction [`Weights::unit_steering`].
    pub(crate) fn model(&mut self, v: f64) -> (Loading, f64) {
        self.bin(v, 0, &NOTHING)
            .expect("the model field factors once loaded")
    }

    /// The weights chosen last, `w` with `w^H d = 1`, real and imaginary
    /// parts, one per microphone.
    pub(crate) fn chosen(&self) -> &[[f64; 2]] {
        &self.w
    }

    /// The steering vector of the region held at the frequency of the
    /// weights chosen last, `d_m = r_m γ_m exp(+2 pi i v a_m)`.
    #[cfg(test)]
    pub(crate) fn steering_vector(&self) -> &[[f64; 2]] {
        &self.d
    }

    /// The steering vector of the region held at the frequency of the
    /// weights chosen last divided by its norm, into `out`, one per
    /// microphone: the unit direction both the score of
    /// [`crate::sidelobe_noise`] and the blocking of [`crate::sidelobe`]
    /// take as the target's.
    pub(crate) fn unit_steering(&self, out: &mut [[f64; 2]]) {
        let norm = self
            .d
            .iter()
            .map(|[re, im]| re * re + im * im)
            .sum::<f64>()
            .sqrt();
        for (e, [re, im]) in out.iter_mut().zip(&self.d) {
            *e = [re / norm, im / norm];
        }
    }

    /// The weights at `v` cycles per frame, bin `k` of statistics `given`,
    /// for the arrivals and known places held, into `w`: the microphones'
    /// responses into `responses`, the steering vector into `d`, the field
    /// into `field`, then the loading rule. Returns the step that chose the
    /// weights and the loading taken, infinite for the matched weights.
    fn bin(&mut self, v: f64, k: usize, given: &Given<'_, '_>) -> Result<(Loading, f64), Refusal> {
        self.respond(v);
        for ((d, &arrival), &r) in self.d.iter_mut().zip(&self.arrivals).zip(&self.responses) {
            *d = times(r, steering(arrival, v));
        }
        let learned = self.learned_field(k, given)?;
        let least = if learned {
            given.loading
        } else {
            self.model_field(v);
            LOADING_MIN
        };
        match self.rule(least) {
            Some(chosen) => Ok(chosen),
            None if learned => Err(Refusal::Statistics { bin: k }),
            None => panic!("the model field factors once loaded"),
        }
    }

    /// Puts bin `k`'s learned covariance, divided by its mean diagonal, in
    /// `field` and returns `true` where the bin has at least `settled`
    /// updates and a mean diagonal above zero; otherwise leaves `field` and
    /// returns `false`. Only the upper triangle is read, the lower taken as
    /// its conjugate and the diagonal as real. Refuses a bin read that holds
    /// a value that is not finite, or a diagonal entry below zero.
    fn learned_field(&mut self, k: usize, given: &Given<'_, '_>) -> Result<bool, Refusal> {
        let Some(noise) = given.noise else {
            return Ok(false);
        };
        if noise.updates(k) < given.settled {
            return Ok(false);
        }
        let mics = self.mics;
        let covariance = noise.covariance(k);
        let mut trace = 0.0;
        for m in 0..mics {
            for n in m..mics {
                let x = covariance[m * mics + n];
                if !(x.re.is_finite() && x.im.is_finite()) {
                    return Err(Refusal::Statistics { bin: k });
                }
            }
            let power = covariance[m * mics + m].re;
            if power < 0.0 {
                return Err(Refusal::Statistics { bin: k });
            }
            trace += f64::from(power);
        }
        let mean = trace / mics as f64;
        if mean == 0.0 {
            return Ok(false);
        }
        for m in 0..mics {
            self.field[m * mics + m] = [f64::from(covariance[m * mics + m].re) / mean, 0.0];
            for n in m + 1..mics {
                let x = covariance[m * mics + n];
                let (re, im) = (f64::from(x.re) / mean, f64::from(x.im) / mean);
                self.field[m * mics + n] = [re, im];
                self.field[n * mics + m] = [re, -im];
            }
        }
        Ok(true)
    }

    /// Puts each microphone's response at `v` cycles per frame in
    /// `responses`, `r_m = c_m / ρ` with `ρ = sqrt((1 / M) Σ_m |c_m|^2)` the
    /// microphones' root-mean-square gain there, and the level towards the
    /// region held in `level`, `L = Σ_m |r_m|^2 γ_m^2 / Σ_m γ_m^2`. With a
    /// calibration that states no difference `ρ` and `L` are exactly 1.
    fn respond(&mut self, v: f64) {
        let (mut power, mut towards, mut geometric) = (0.0, 0.0, 0.0);
        for ((m, r), arrival) in self.responses.iter_mut().enumerate().zip(&self.arrivals) {
            let response = self
                .calibration
                .at(m, v)
                .expect("a frequency within the band, of a microphone held");
            let (gain, reach) = (response.gain * response.gain, arrival.gain * arrival.gain);
            power += gain;
            towards += gain * reach;
            geometric += reach;
            *r = response.rectangular();
        }
        let mean = power / self.mics as f64;
        let rho = mean.sqrt();
        for r in &mut self.responses {
            *r = [r[0] / rho, r[1] / rho];
        }
        self.level = towards / mean / geometric;
    }

    /// Puts the model field at `v` cycles per frame in `field`, with each
    /// known place held at the power held, for the responses held.
    fn model_field(&mut self, v: f64) {
        let mics = self.mics;
        let rows = self.field.chunks_exact_mut(mics).zip(&self.responses);
        for ((row, &first), travel) in rows.zip(self.travel.chunks_exact(mics)) {
            for ((entry, &second), &travel) in row.iter_mut().zip(&self.responses).zip(travel) {
                let [re, im] = times(first, conj(second));
                let coherence = sinc(2.0 * v * travel);
                *entry = [re * coherence, im * coherence];
            }
        }
        let power = self.known_power;
        let responses = &self.responses;
        for place in self.known[..self.places * mics].chunks_exact(mics) {
            for ((row, &first), &r) in self.field.chunks_exact_mut(mics).zip(place).zip(responses) {
                let a = times(r, steering(first, v));
                for ((entry, &second), &r) in row.iter_mut().zip(place).zip(responses) {
                    let [re, im] = times(a, conj(times(r, steering(second, v))));
                    entry[0] += power * re;
                    entry[1] += power * im;
                }
            }
        }
    }

    /// The weights for the steering vector and field held, into `w`, by the
    /// loading rule from the least loading `least`, the white noise gain
    /// held at or above the floor times the level held, `floor * L`, which
    /// the matched weights always meet; returns the step that
    /// chose them and the loading taken, infinite for the matched weights.
    /// `None` where the field does not factor at a loading tried.
    fn rule(&mut self, least: f64) -> Option<(Loading, f64)> {
        let floor = self.floor * self.level;
        if self.solve(least)? >= floor {
            self.keep();
            return Some((Loading::Least, least));
        }
        if self.solve(LOADING_MAX)? < floor {
            let power: f64 = self.d.iter().map(|[re, im]| re * re + im * im).sum();
            for (w, &[re, im]) in self.w.iter_mut().zip(&self.d) {
                *w = [re / power, im / power];
            }
            return Some((Loading::Matched, f64::INFINITY));
        }
        self.keep();
        let (mut low, mut high) = (least.ln(), LOADING_MAX.ln());
        for _ in 0..HALVINGS {
            let middle = 0.5 * (low + high);
            if self.solve(middle.exp())? >= floor {
                high = middle;
                self.keep();
            } else {
                low = middle;
            }
        }
        Some((Loading::Solved, high.exp()))
    }

    /// Solves `z = (F + loading I)^-1 d` for the field held, and returns the
    /// white noise gain of the weights it gives, `(d^H z)^2 / (z^H z)`;
    /// `None` where the loaded field does not factor.
    fn solve(&mut self, loading: f64) -> Option<f64> {
        let mics = self.mics;
        self.factor.copy_from_slice(&self.field);
        for m in 0..mics {
            self.factor[m * mics + m][0] += loading;
        }
        if !cholesky(&mut self.factor, mics) {
            return None;
        }
        self.z.copy_from_slice(&self.d);
        substitute(&self.factor, mics, &mut self.z);
        let (gain, power) = self.response();
        Some(gain * gain / power)
    }

    /// `d^H z`, which is real since the loaded field is Hermitian and
    /// positive definite, and `z^H z`.
    fn response(&self) -> (f64, f64) {
        let gain = self
            .d
            .iter()
            .zip(&self.z)
            .map(|(d, z)| d[0] * z[0] + d[1] * z[1])
            .sum();
        let power = self.z.iter().map(|z| z[0] * z[0] + z[1] * z[1]).sum();
        (gain, power)
    }

    /// Takes the last solution as the weights, `z / (d^H z)`.
    fn keep(&mut self) {
        let (gain, _) = self.response();
        for (w, z) in self.w.iter_mut().zip(&self.z) {
            *w = [z[0] / gain, z[1] / gain];
        }
    }
}

/// `g exp(+2 pi i v a)` for an arrival of advance `a` and gain `g`.
fn steering(Arrival { advance, gain }: Arrival, v: f64) -> [f64; 2] {
    let (sin, cos) = (2.0 * PI * v * advance).sin_cos();
    [gain * cos, gain * sin]
}

/// The delay `calibration` states for microphone `mic`, in frames of the
/// microphones' clock: the slope of the least-squares line through its
/// stated phases over the whole grid, as a delay,
/// `τ = -(1 / 2 pi) Σ_j (v_j - 1/4) φ[j] / Σ_j (v_j - 1/4)^2` with
/// `v_j = j / (2 (P - 1))`, in `f64`. A response `exp(-2 pi i v τ)` gives
/// `τ` at any count of points; a calibration that states no phase gives a
/// zero. The gains are not read.
pub(crate) fn stated_delay(calibration: &Calibration, mic: usize) -> f64 {
    let phases = calibration.phases(mic);
    let last = (phases.len() - 1) as f64;
    let (mut slope, mut spread) = (0.0, 0.0);
    for (j, &phase) in phases.iter().enumerate() {
        let x = j as f64 / (2.0 * last) - 0.25;
        slope += x * f64::from(phase);
        spread += x * x;
    }
    -slope / spread / (2.0 * PI)
}

/// `sin(pi t) / (pi t)`, 1 at 0.
pub(crate) fn sinc(t: f64) -> f64 {
    if t == 0.0 {
        1.0
    } else {
        (PI * t).sin() / (PI * t)
    }
}

/// Factors the Hermitian positive definite `a`, `size` by `size`, read from
/// its lower triangle, into its lower Cholesky factor `L`, `a = L L^H`, in
/// place: the diagonal is real and positive, and the upper triangle is left
/// as it was. Returns `false`, `a` part factored, where a pivot is not above
/// zero: `a` is not positive definite to the factoring.
pub(crate) fn cholesky(a: &mut [[f64; 2]], size: usize) -> bool {
    for j in 0..size {
        let mut pivot = a[j * size + j][0];
        for k in 0..j {
            let [re, im] = a[j * size + k];
            pivot -= re * re + im * im;
        }
        // A NaN pivot is refused with a negative one.
        if pivot.is_nan() || pivot <= 0.0 {
            return false;
        }
        let pivot = pivot.sqrt();
        a[j * size + j] = [pivot, 0.0];
        for i in j + 1..size {
            let [mut re, mut im] = a[i * size + j];
            for k in 0..j {
                let [x, y] = times(a[i * size + k], conj(a[j * size + k]));
                re -= x;
                im -= y;
            }
            a[i * size + j] = [re / pivot, im / pivot];
        }
    }
    true
}

/// Solves `L L^H z = b` in place in `x`, `size` values, for the lower factor
/// `L` that [`cholesky`] left in `factor`: forward, `L y = b`; then back,
/// `L^H z = y`. Reads the factor's lower triangle only.
pub(crate) fn substitute(factor: &[[f64; 2]], size: usize, x: &mut [[f64; 2]]) {
    for m in 0..size {
        let [mut re, mut im] = x[m];
        for k in 0..m {
            let [a, b] = times(factor[m * size + k], x[k]);
            re -= a;
            im -= b;
        }
        let pivot = factor[m * size + m][0];
        x[m] = [re / pivot, im / pivot];
    }
    for m in (0..size).rev() {
        let [mut re, mut im] = x[m];
        for k in m + 1..size {
            let [a, b] = conj_times(factor[k * size + m], x[k]);
            re -= a;
            im -= b;
        }
        let pivot = factor[m * size + m][0];
        x[m] = [re / pivot, im / pivot];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::region::{Ball, Cone};
    use crate::test_signals::{
        DEGREE, SCALE, arrivals, cases, common_gain, corners, delayed, gain_and_delay, identity,
        in_frames, line_frames, metres, mismatch, read_response, shaped, test_array,
    };

    /// The superdirective beam's tested `half_width` and floor.
    const HALF_WIDTH: usize = 64;
    const FLOOR: f32 = 0.1;

    /// The superdirective beam's design for `layout` at `floor`: its
    /// transform is the smallest power of two at or above `4 * lag`.
    fn superdirective(layout: &Layout, floor: f32) -> Design {
        calibrated(layout, &identity(layout.mics()), floor)
    }

    /// [`superdirective`] with the microphones as `calibration` states them.
    fn calibrated(layout: &Layout, calibration: &Calibration, floor: f32) -> Design {
        let n = (4 * lag(layout, HALF_WIDTH)).next_power_of_two();
        Design::new(layout, calibration, HALF_WIDTH, floor, n, 0)
    }

    #[test]
    fn the_weights_pass_the_location_and_meet_the_floor() {
        let (mut least, mut solved) = (0, 0);
        for (name, layout, region) in cases() {
            let design = &mut superdirective(&layout, FLOOR);
            design
                .weights
                .layout
                .arrivals(&region, &mut design.weights.arrivals)
                .unwrap();
            let n = design.n;
            for k in 0..=n / 2 {
                let rule = design.bin(k, &NOTHING).unwrap().0;
                let (mut re, mut im, mut power) = (0.0, 0.0, 0.0);
                for (w, d) in design.weights.w.iter().zip(&design.weights.d) {
                    re += w[0] * d[0] + w[1] * d[1];
                    im += w[0] * d[1] - w[1] * d[0];
                    power += w[0] * w[0] + w[1] * w[1];
                }
                assert!(
                    ((re - 1.0).powi(2) + im * im).sqrt() < 1e-9,
                    "{name}, bin {k}: w^H d = {re} + {im}i"
                );
                let gain = 1.0 / power;
                assert!(
                    gain >= 0.1 * (1.0 - 1e-9),
                    "{name}, bin {k}: white noise gain {gain}"
                );
                match rule {
                    Loading::Least => least += 1,
                    Loading::Solved => {
                        solved += 1;
                        assert!(
                            (gain - 0.1).abs() < 1e-4,
                            "{name}, bin {k}: solved to {gain}"
                        );
                    }
                    Loading::Matched => {}
                }
            }
        }
        assert!(least > 0, "no bin met the floor at the least loading");
        assert!(solved > 0, "no bin's loading was found by halving");
    }

    #[test]
    fn a_floor_of_one_is_met() {
        let layout = test_array().layout(SCALE).unwrap();
        let region = test_array().cone(0.0, 0.0).map(Region::from).unwrap();
        let design = &mut superdirective(&layout, 1.0);
        design
            .weights
            .layout
            .arrivals(&region, &mut design.weights.arrivals)
            .unwrap();
        let n = design.n;
        for k in 0..=n / 2 {
            design.bin(k, &NOTHING).unwrap();
            let power: f64 = design
                .weights
                .w
                .iter()
                .map(|w| w[0] * w[0] + w[1] * w[1])
                .sum();
            assert!(1.0 / power >= 1.0 - 1e-9, "bin {k}: {}", 1.0 / power);
        }
    }

    #[test]
    fn where_no_loading_meets_the_floor_the_weights_are_matched() {
        // A place a hundredth of a frame from microphone 0: the rest hear it
        // faintly, and a floor of 1 is out of reach of any loading at low
        // frequencies.
        let frames = line_frames();
        let layout = in_frames(&frames);
        let near = [frames[0][0], 0.01, 0.0];
        let region = Region::from(Ball::new(metres(near), 0.0).unwrap());
        for calibration in [identity(4), spread(4)] {
            let design = &mut calibrated(&layout, &calibration, 1.0);
            design
                .weights
                .layout
                .arrivals(&region, &mut design.weights.arrivals)
                .unwrap();
            let n = design.n;
            let mut matched = 0;
            for k in 0..=n / 2 {
                if design.bin(k, &NOTHING).unwrap().0 != Loading::Matched {
                    continue;
                }
                matched += 1;
                let power: f64 = design
                    .weights
                    .d
                    .iter()
                    .map(|d| d[0] * d[0] + d[1] * d[1])
                    .sum();
                for (w, d) in design.weights.w.iter().zip(&design.weights.d) {
                    assert_eq!(*w, [d[0] / power, d[1] / power], "bin {k}");
                }
                // The matched weights' white noise gain is `|d|^2`, at or
                // above the floor times the level.
                let gain = 1.0
                    / design
                        .weights
                        .w
                        .iter()
                        .map(|w| w[0] * w[0] + w[1] * w[1])
                        .sum::<f64>();
                assert!(
                    (gain - power).abs() <= 1e-9 * power,
                    "bin {k}: {gain} against {power}"
                );
                let floor = level(&design.weights, &calibration, k as f64 / n as f64);
                assert!(
                    gain >= floor * (1.0 - 1e-9),
                    "bin {k}: {gain} under {floor}"
                );
            }
            assert!(matched > 0, "no bin took the matched weights");
        }
    }

    /// `a b` for `size` by `size` matrices.
    fn product(a: &[[f64; 2]], b: &[[f64; 2]], size: usize) -> Vec<[f64; 2]> {
        let mut out = vec![[0.0; 2]; size * size];
        for i in 0..size {
            for j in 0..size {
                for k in 0..size {
                    let [re, im] = times(a[i * size + k], b[k * size + j]);
                    out[i * size + j][0] += re;
                    out[i * size + j][1] += im;
                }
            }
        }
        out
    }

    /// The conjugate transpose.
    fn adjoint(a: &[[f64; 2]], size: usize) -> Vec<[f64; 2]> {
        let mut out = vec![[0.0; 2]; size * size];
        for i in 0..size {
            for j in 0..size {
                out[j * size + i] = conj(a[i * size + j]);
            }
        }
        out
    }

    #[test]
    fn the_factor_of_a_hermitian_matrix_gives_it_back() {
        // A = B B^H + I for a B written out, Hermitian and positive definite.
        let size = 4;
        let b: Vec<[f64; 2]> = (0..size * size)
            .map(|i| {
                let i = i as f64;
                [(1.3 * i + 0.2).sin(), (0.7 * i - 0.5).cos()]
            })
            .collect();
        let mut a = product(&b, &adjoint(&b, size), size);
        for m in 0..size {
            a[m * size + m][0] += 1.0;
            a[m * size + m][1] = 0.0;
        }
        let mut factor = a.clone();
        assert!(cholesky(&mut factor, size));
        let mut lower = vec![[0.0; 2]; size * size];
        for i in 0..size {
            assert!(factor[i * size + i][0] > 0.0);
            assert_eq!(factor[i * size + i][1], 0.0);
            for j in 0..=i {
                lower[i * size + j] = factor[i * size + j];
            }
            for j in i + 1..size {
                assert_eq!(factor[i * size + j], a[i * size + j], "upper ({i}, {j})");
            }
        }
        let back = product(&lower, &adjoint(&lower, size), size);
        for (i, (got, want)) in back.iter().zip(&a).enumerate() {
            let error = ((got[0] - want[0]).powi(2) + (got[1] - want[1]).powi(2)).sqrt();
            assert!(error < 1e-12, "entry {i}: {got:?} against {want:?}");
        }
    }

    #[test]
    fn the_factor_and_substitutions_solve_a_hermitian_matrix_of_order_twenty() {
        // A = B B^H + I for a B written out; L L^H is checked against A and
        // the solution of A z = b by multiplying back.
        let size = 20;
        let b: Vec<[f64; 2]> = (0..size * size)
            .map(|i| {
                let i = i as f64;
                [(0.37 * i + 0.4).sin(), (0.91 * i - 0.2).cos()]
            })
            .collect();
        let mut a = product(&b, &adjoint(&b, size), size);
        for m in 0..size {
            a[m * size + m] = [a[m * size + m][0] + 1.0, 0.0];
        }
        let mut factor = a.clone();
        assert!(cholesky(&mut factor, size));
        let mut lower = vec![[0.0; 2]; size * size];
        for i in 0..size {
            lower[i * size..i * size + i + 1].copy_from_slice(&factor[i * size..i * size + i + 1]);
        }
        let back = product(&lower, &adjoint(&lower, size), size);
        let scale = a.iter().map(|x| x[0].hypot(x[1])).fold(0.0, f64::max);
        for (i, (got, want)) in back.iter().zip(&a).enumerate() {
            let error = (got[0] - want[0]).hypot(got[1] - want[1]);
            assert!(error < 1e-12 * scale, "entry {i}: {got:?} against {want:?}");
        }
        let rhs: Vec<[f64; 2]> = (0..size)
            .map(|i| [(1.1 * i as f64).cos(), (0.3 * i as f64).sin()])
            .collect();
        let mut z = rhs.clone();
        substitute(&factor, size, &mut z);
        for i in 0..size {
            let (mut re, mut im) = (0.0, 0.0);
            for k in 0..size {
                let [x, y] = times(a[i * size + k], z[k]);
                re += x;
                im += y;
            }
            let error = (re - rhs[i][0]).hypot(im - rhs[i][1]);
            assert!(error < 1e-10, "row {i}: {re} + {im}i against {:?}", rhs[i]);
        }
    }

    #[test]
    fn the_solve_meets_a_complex_field() {
        // A Hermitian field with imaginary parts: z = (F + e I)^-1 d is
        // checked by multiplying back.
        let layout = test_array().layout(SCALE).unwrap();
        let region = test_array()
            .cone(40.0 * DEGREE, 0.0)
            .map(Region::from)
            .unwrap();
        let design = &mut superdirective(&layout, FLOOR);
        design
            .weights
            .layout
            .arrivals(&region, &mut design.weights.arrivals)
            .unwrap();
        design.bin(51, &NOTHING).unwrap();
        let size = design.weights.mics;
        for i in 0..size {
            for j in 0..size {
                let (x, y) = (i as f64, j as f64);
                design.weights.field[i * size + j] = if i == j {
                    [1.0, 0.0]
                } else if i < j {
                    [0.2 * (x - y).cos(), 0.1 * (x + 2.0 * y).sin()]
                } else {
                    [0.2 * (y - x).cos(), -0.1 * (y + 2.0 * x).sin()]
                };
            }
        }
        let loading = 0.05;
        design.weights.solve(loading).unwrap();
        let mut loaded = design.weights.field.clone();
        for m in 0..size {
            loaded[m * size + m][0] += loading;
        }
        for i in 0..size {
            let (mut re, mut im) = (0.0, 0.0);
            for k in 0..size {
                let [a, b] = times(loaded[i * size + k], design.weights.z[k]);
                re += a;
                im += b;
            }
            let [dr, di] = design.weights.d[i];
            assert!(
                (re - dr).abs() < 1e-12 && (im - di).abs() < 1e-12,
                "row {i}: {re} + {im}i against {dr} + {di}i"
            );
        }
    }

    #[test]
    fn the_transform_length_is_the_callers() {
        let layout = test_array().layout(SCALE).unwrap();
        let lag = lag(&layout, HALF_WIDTH);
        assert_eq!(lag, 67);
        let design = Design::new(&layout, &identity(4), HALF_WIDTH, FLOOR, 1024, 0);
        assert_eq!((design.n, design.spectra.len()), (1024, 4 * 1024));
    }

    /// Blocks of the statistics the tests below hand a design of 512 points.
    const BLOCK: usize = 256;

    /// A design on `layout` with a transform of `2 * BLOCK` points and room
    /// for four known places, having designed a beam at `region` from
    /// `given`, so that it holds the region's arrivals and the known places.
    fn learning(layout: &Layout, region: &Region, given: &Given<'_, '_>) -> Design {
        learning_with(layout, &identity(layout.mics()), region, given)
    }

    /// [`learning`] with the microphones as `calibration` states them.
    fn learning_with(
        layout: &Layout,
        calibration: &Calibration,
        region: &Region,
        given: &Given<'_, '_>,
    ) -> Design {
        let mut design = Design::new(layout, calibration, HALF_WIDTH, FLOOR, 2 * BLOCK, 4);
        let mut bank = Bank::new(layout.mics(), 1, design.lag);
        design.design(&mut bank, 0, region, given).unwrap();
        design
    }

    /// What `design` reads besides its region: `known` at `power`, the
    /// statistics `noise`, `settled` 32 and a loading of 0.01.
    fn given<'a, 'b>(known: &'b [Region], power: f64, noise: Option<Learned<'a>>) -> Given<'a, 'b> {
        Given {
            known,
            known_power: power,
            noise,
            settled: 32,
            loading: 0.01,
        }
    }

    /// Per bin, `B B^H + I` for a `B` that differs from bin to bin, with the
    /// lower triangle written as the conjugate of the upper.
    fn hermitian(mics: usize) -> Vec<Complex> {
        let mut out = Vec::new();
        for k in 0..=BLOCK {
            let b: Vec<[f64; 2]> = (0..mics * mics)
                .map(|i| {
                    let t = (i + 7 * k) as f64;
                    [(1.3 * t + 0.2).sin(), (0.7 * t - 0.5).cos()]
                })
                .collect();
            let mut a = product(&b, &adjoint(&b, mics), mics);
            for m in 0..mics {
                a[m * mics + m] = [a[m * mics + m][0] + 1.0, 0.0];
            }
            out.extend(a.iter().map(|&[re, im]| Complex::new(re as f32, im as f32)));
        }
        out
    }

    fn line_at(degrees: f32) -> Region {
        test_array()
            .cone(degrees * DEGREE, 0.0)
            .map(Region::from)
            .unwrap()
    }

    #[test]
    fn the_model_field_holds_a_known_place() {
        // A place near the line, so that the microphones hear it at gains
        // that differ.
        let layout = in_frames(&line_frames());
        let near = Region::from(Ball::new(metres([6.0, 4.0, 0.0]), 0.0).unwrap());
        let arrivals = arrivals(&layout, &near);
        assert!(arrivals.iter().any(|a| (a.gain - 1.0).abs() > 0.05));
        let power = 2.5;
        let known = [near];
        let given = given(&known, power, None);
        let design = &mut learning(&layout, &line_at(98.0), &given);
        for k in [0, 1, 40, 128, 255, 256] {
            design.bin(k, &given).unwrap();
            let v = k as f64 / (2 * BLOCK) as f64;
            for m in 0..4 {
                for n in 0..4 {
                    let (a, b) = (arrivals[m], arrivals[n]);
                    let phase = 2.0 * PI * v * (a.advance - b.advance);
                    let want = [
                        sinc(2.0 * v * layout.travel(m, n)) + power * a.gain * b.gain * phase.cos(),
                        power * a.gain * b.gain * phase.sin(),
                    ];
                    let got = design.weights.field[m * 4 + n];
                    assert!(
                        (got[0] - want[0]).abs() < 1e-12 && (got[1] - want[1]).abs() < 1e-12,
                        "bin {k}, ({m}, {n}): {got:?} against {want:?}"
                    );
                }
                let diagonal = design.weights.field[m * 4 + m];
                let want = 1.0 + power * arrivals[m].gain * arrivals[m].gain;
                assert!((diagonal[0] - want).abs() < 1e-12 && diagonal[1] == 0.0);
            }
        }
    }

    #[test]
    fn the_weights_pass_the_location_and_meet_the_floor_on_any_field() {
        let layout = test_array().layout(SCALE).unwrap();
        let region = line_at(98.0);
        let known = [line_at(30.0), line_at(35.0), line_at(60.0), line_at(150.0)];
        // Statistics of a strong source at 93 degrees, close to the region,
        // over a little noise independent in each microphone.
        let arrivals = arrivals(&layout, &line_at(93.0));
        let mut covariances = Vec::new();
        for k in 0..=BLOCK {
            let v = k as f64 / (2 * BLOCK) as f64;
            for m in 0..4 {
                for n in 0..4 {
                    let [re, im] = times(steering(arrivals[m], v), conj(steering(arrivals[n], v)));
                    let noise = if m == n { 1e-3 } else { 0.0 };
                    covariances.push(Complex::new(
                        (100.0 * re + noise) as f32,
                        (100.0 * im) as f32,
                    ));
                }
            }
        }
        let updates = vec![40u32; BLOCK + 1];
        let strong = Learned::new(BLOCK, 4, &covariances, &updates).unwrap();
        let mut fields: Vec<Given> = vec![given(&[], 1.0, Some(strong))];
        for places in 1..=4 {
            for power in [1.0, 100.0] {
                fields.push(given(&known[..places], power, None));
            }
        }
        let mut raised = 0;
        for given in &fields {
            let design = &mut learning(&layout, &region, given);
            for k in 0..=BLOCK {
                let (rule, loading) = design.bin(k, given).unwrap();
                assert!(loading >= LOADING_MIN);
                raised += usize::from(rule != Loading::Least);
                let (mut re, mut im, mut energy) = (0.0, 0.0, 0.0);
                for (w, d) in design.weights.w.iter().zip(&design.weights.d) {
                    re += w[0] * d[0] + w[1] * d[1];
                    im += w[0] * d[1] - w[1] * d[0];
                    energy += w[0] * w[0] + w[1] * w[1];
                }
                assert!(((re - 1.0).powi(2) + im * im).sqrt() < 1e-9, "bin {k}");
                assert!(1.0 / energy >= 0.1 * (1.0 - 1e-9), "bin {k}");
            }
        }
        assert!(raised > 0, "the floor never bound");
    }

    #[test]
    fn a_learned_bin_reads_its_upper_triangle_and_the_rest_are_the_model() {
        let layout = test_array().layout(SCALE).unwrap();
        let region = line_at(98.0);
        let known = [line_at(30.0)];
        let mut covariances = hermitian(4);
        // Garbage below the diagonal and in the diagonal's imaginary parts,
        // which are not read.
        for k in 0..=BLOCK {
            for m in 0..4 {
                covariances[(k * 4 + m) * 4 + m].im = 9.0;
                for n in 0..m {
                    covariances[(k * 4 + m) * 4 + n] = Complex::new(f32::NAN, 5.0);
                }
            }
        }
        // Learned in the band only, the band's first bin one short of settled.
        let updates: Vec<u32> = (0..=BLOCK)
            .map(|k| match k {
                10 => 31,
                11..=128 => 32 + k as u32,
                _ => 0,
            })
            .collect();
        let noise = Learned::new(BLOCK, 4, &covariances, &updates).unwrap();
        let (learned, modelled) = (given(&known, 1.0, Some(noise)), given(&known, 1.0, None));
        let design = &mut learning(&layout, &region, &learned);
        let model = &mut learning(&layout, &region, &modelled);
        for k in 0..=BLOCK {
            let chosen = design.bin(k, &learned).unwrap();
            let from_model = model.bin(k, &modelled).unwrap();
            if (11..=128).contains(&k) {
                let c = noise.covariance(k);
                let mean = (0..4).map(|m| f64::from(c[m * 4 + m].re)).sum::<f64>() / 4.0;
                for m in 0..4 {
                    for n in 0..4 {
                        let x = if n >= m {
                            c[m * 4 + n]
                        } else {
                            c[n * 4 + m].conj()
                        };
                        let x = if n == m { Complex::new(x.re, 0.0) } else { x };
                        let want = [f64::from(x.re) / mean, f64::from(x.im) / mean];
                        assert_eq!(design.weights.field[m * 4 + n], want, "bin {k}, ({m}, {n})");
                    }
                }
                assert!(chosen.1 >= 0.01, "bin {k}: loading {}", chosen.1);
            } else {
                assert_eq!(design.weights.field, model.weights.field, "bin {k}");
                assert_eq!(chosen, from_model, "bin {k}");
                assert_eq!(design.weights.w, model.weights.w, "bin {k}");
            }
        }
        // Without a known place the bins on the model take the superdirective
        // beam's loading.
        let unknown = given(&[], 1.0, Some(noise));
        let design = &mut learning(&layout, &region, &unknown);
        let superdirective = &mut learning(&layout, &region, &NOTHING);
        for k in (0..10).chain(129..=BLOCK) {
            let chosen = design.bin(k, &unknown).unwrap();
            assert_eq!(chosen, superdirective.bin(k, &NOTHING).unwrap(), "bin {k}");
            assert!(chosen.1 >= LOADING_MIN);
        }
    }

    #[test]
    fn statistics_that_cannot_be_read_are_refused() {
        let layout = test_array().layout(SCALE).unwrap();
        let region = line_at(98.0);
        let updates = vec![40u32; BLOCK + 1];
        let refused = |covariances: &[Complex], updates: &[u32]| {
            let noise = Learned::new(BLOCK, 4, covariances, updates).unwrap();
            let design = &mut learning(&layout, &region, &NOTHING);
            let mut bank = Bank::new(4, 1, design.lag);
            let result = design.design(&mut bank, 0, &region, &given(&[], 1.0, Some(noise)));
            if result.is_err() {
                assert!(
                    bank.filters(0).iter().all(|&h| h == 0.0),
                    "the filters were touched"
                );
            }
            result
        };
        let mut nan = hermitian(4);
        nan[(60 * 4 + 1) * 4 + 3] = Complex::new(0.0, f32::NAN);
        assert_eq!(
            refused(&nan, &updates),
            Err(Refusal::Statistics { bin: 60 })
        );
        let mut infinite = hermitian(4);
        infinite[(61 * 4 + 2) * 4 + 2] = Complex::new(f32::INFINITY, 0.0);
        assert_eq!(
            refused(&infinite, &updates),
            Err(Refusal::Statistics { bin: 61 })
        );
        // Not positive semidefinite: off-diagonals five times the diagonal.
        let mut indefinite = hermitian(4);
        for m in 0..4 {
            for n in 0..4 {
                indefinite[(70 * 4 + m) * 4 + n] =
                    Complex::new(if m == n { 1.0 } else { 5.0 }, 0.0);
            }
        }
        assert_eq!(
            refused(&indefinite, &updates),
            Err(Refusal::Statistics { bin: 70 })
        );
        let mut negative = hermitian(4);
        for m in 0..4 {
            negative[(80 * 4 + m) * 4 + m].re = -1.0;
        }
        assert_eq!(
            refused(&negative, &updates),
            Err(Refusal::Statistics { bin: 80 })
        );
        // One power below zero and a mean diagonal above zero, in a bin that
        // divided by its mean diagonal and loaded by 0.01 or more is positive
        // definite, so that only the sign of each power refuses it.
        let mut one_negative = hermitian(4);
        for m in 0..4 {
            for n in 0..4 {
                let power = if m == 3 { -1e-3 } else { 1.0 };
                one_negative[(100 * 4 + m) * 4 + n] =
                    Complex::new(if m == n { power } else { 0.0 }, 0.0);
            }
        }
        assert_eq!(
            refused(&one_negative, &updates),
            Err(Refusal::Statistics { bin: 100 })
        );
        // A bin that is not read is not checked; a bin of zeros is the model.
        let mut unread = updates.clone();
        unread[60] = 31;
        assert_eq!(refused(&nan, &unread), Ok(()));
        let mut silent = hermitian(4);
        silent[90 * 16..91 * 16].fill(Complex::ZERO);
        let noise = Learned::new(BLOCK, 4, &silent, &updates).unwrap();
        let design = &mut learning(&layout, &region, &NOTHING);
        let model = &mut learning(&layout, &region, &NOTHING);
        assert_eq!(
            design.bin(90, &given(&[], 1.0, Some(noise))).unwrap(),
            model.bin(90, &NOTHING).unwrap()
        );
        assert_eq!(design.weights.w, model.weights.w);
    }

    #[test]
    fn a_design_is_refused_in_order_before_it_writes() {
        let layout = test_array().layout(SCALE).unwrap();
        let region = line_at(98.0);
        let ray = Region::from(Cone::new([1.0, 1.0, 0.0], [1.0, 1.0, 0.0], 0.0, 0.0).unwrap());
        let covariances = hermitian(4);
        let updates = vec![40u32; BLOCK + 1];
        let noise = Learned::new(BLOCK, 4, &covariances, &updates).unwrap();
        let short = Learned::new(
            BLOCK / 2,
            4,
            &covariances[..(BLOCK / 2 + 1) * 16],
            &updates[..BLOCK / 2 + 1],
        )
        .unwrap();
        let three = Learned::new(BLOCK, 3, &covariances[..(BLOCK + 1) * 9], &updates).unwrap();
        let five = [region; 5];
        let one = [region];
        let and_ray = [region, ray];
        let cases: Vec<(Region, Given, Refusal)> = vec![
            (
                ray,
                given(&five, 1.0, Some(short)),
                Refusal::Region(ArrivalError::NotOnePlace),
            ),
            (
                region,
                given(&five, 1.0, Some(short)),
                Refusal::TooManyKnown { given: 5, most: 4 },
            ),
            (
                region,
                given(&and_ray, 1.0, Some(short)),
                Refusal::Known {
                    index: 1,
                    error: ArrivalError::NotOnePlace,
                },
            ),
            (
                region,
                given(&one, 1.0, Some(short)),
                Refusal::Block {
                    expected: BLOCK,
                    got: BLOCK / 2,
                },
            ),
            (
                region,
                given(&one, 1.0, Some(three)),
                Refusal::Mics {
                    expected: 4,
                    got: 3,
                },
            ),
        ];
        for (at, given, refusal) in cases {
            let design = &mut learning(&layout, &region, &NOTHING);
            let mut bank = Bank::new(4, 1, design.lag);
            assert_eq!(design.design(&mut bank, 0, &at, &given), Err(refusal));
            assert!(bank.filters(0).iter().all(|&h| h == 0.0), "{refusal:?}");
        }
        let design = &mut learning(&layout, &region, &NOTHING);
        let mut bank = Bank::new(4, 1, design.lag);
        design
            .design(&mut bank, 0, &region, &given(&[], 1.0, Some(noise)))
            .unwrap();
        assert!(bank.filters(0).iter().any(|&h| h != 0.0));
    }

    /// A calibration of `mics` microphones whose delays differ from
    /// microphone to microphone, by fractions of a frame and more, and whose
    /// gains do too where `gains`.
    fn mismatched(mics: usize, gains: bool) -> Calibration {
        let gain: Vec<f32> = (0..mics)
            .map(|m| {
                if gains {
                    [1.0, 0.8, 1.25, 0.9][m % 4]
                } else {
                    1.0
                }
            })
            .collect();
        let delays: Vec<f64> = (0..mics).map(|m| [0.0, 0.6, -0.3, 1.7][m % 4]).collect();
        gain_and_delay(&gain, &delays)
    }

    /// `r_m = c_m / ρ`, microphone `m`'s response at `v` as the design reads
    /// `calibration`.
    fn response(calibration: &Calibration, m: usize, v: f64) -> [f64; 2] {
        read_response(calibration, m, v)
    }

    /// `L = Σ_m |r_m|^2 γ_m^2 / Σ_m γ_m^2` at `v` for the region `weights`
    /// holds, computed from `calibration` here.
    fn level(weights: &Weights, calibration: &Calibration, v: f64) -> f64 {
        let (mut towards, mut geometric) = (0.0, 0.0);
        for (m, arrival) in weights.arrivals.iter().enumerate() {
            let [re, im] = response(calibration, m, v);
            let reach = arrival.gain * arrival.gain;
            towards += (re * re + im * im) * reach;
            geometric += reach;
        }
        towards / geometric
    }

    fn near(a: [f64; 2], b: [f64; 2], tolerance: f64) -> bool {
        (a[0] - b[0]).hypot(a[1] - b[1]) < tolerance
    }

    /// Asserts that the steering vector and the model field `weights` hold
    /// at `v` are `d_m = r_m γ_m exp(+2 pi i v a_m)` and
    /// `F_mn = r_m conj(r_n) sinc(2 v t_mn)` for `calibration`'s responses at
    /// `v` itself.
    fn assert_the_calibrated_model(weights: &Weights, calibration: &Calibration, v: f64, at: &str) {
        let mics = weights.mics;
        for m in 0..mics {
            let r = response(calibration, m, v);
            let want = times(r, steering(weights.arrivals[m], v));
            let got = weights.d[m];
            assert!(
                near(got, want, 1e-12),
                "{at}, d_{m}: {got:?} against {want:?}"
            );
            for n in 0..mics {
                let [re, im] = times(r, conj(response(calibration, n, v)));
                let coherence = sinc(2.0 * v * weights.travel[m * mics + n]);
                let want = [re * coherence, im * coherence];
                let got = weights.field[m * mics + n];
                assert!(
                    near(got, want, 1e-12),
                    "{at}, F_{m}{n}: {got:?} against {want:?}"
                );
            }
        }
    }

    /// Asserts, at `v`, `w^H d = 1` to `1e-9` against the `d` the weights
    /// hold, which [`assert_the_calibrated_model`] holds to the responses
    /// over `ρ`, and the white noise gain at or above `floor` times the level
    /// `L` computed from `calibration`.
    fn assert_passes_and_meets(
        weights: &Weights,
        calibration: &Calibration,
        v: f64,
        floor: f64,
        at: &str,
    ) {
        let floor = floor * level(weights, calibration, v);
        let (mut re, mut im, mut power) = (0.0, 0.0, 0.0);
        for (w, d) in weights.w.iter().zip(&weights.d) {
            re += w[0] * d[0] + w[1] * d[1];
            im += w[0] * d[1] - w[1] * d[0];
            power += w[0] * w[0] + w[1] * w[1];
        }
        assert!(
            ((re - 1.0).powi(2) + im * im).sqrt() < 1e-9,
            "{at}: w^H d = {re} + {im}i"
        );
        assert!(
            1.0 / power >= floor * (1.0 - 1e-9),
            "{at}: white noise gain {}",
            1.0 / power
        );
    }

    #[test]
    fn with_identity_the_steering_and_the_model_field_are_the_geometrys() {
        for (name, layout, region) in cases() {
            let mics = layout.mics();
            let coarse = &mut calibrated(&layout, &identity(mics), FLOOR);
            let fine = &mut calibrated(&layout, &Calibration::identity(mics, 257).unwrap(), FLOOR);
            coarse.weights.place_alone(&region).unwrap();
            fine.weights.place_alone(&region).unwrap();
            let n = coarse.n;
            for k in 0..=n / 2 {
                let v = k as f64 / n as f64;
                let chosen = coarse.bin(k, &NOTHING).unwrap();
                for (m, &arrival) in coarse.weights.arrivals.iter().enumerate() {
                    assert_eq!(coarse.weights.d[m], steering(arrival, v), "{name}, bin {k}");
                }
                for (got, &travel) in coarse.weights.field.iter().zip(&coarse.weights.travel) {
                    assert_eq!(*got, [sinc(2.0 * v * travel), 0.0], "{name}, bin {k}");
                }
                assert_eq!(fine.bin(k, &NOTHING).unwrap(), chosen, "{name}, bin {k}");
                let bits = |w: &[[f64; 2]]| -> Vec<[u64; 2]> {
                    w.iter().map(|x| x.map(f64::to_bits)).collect()
                };
                assert_eq!(
                    bits(&fine.weights.w),
                    bits(&coarse.weights.w),
                    "{name}, bin {k}"
                );
            }
        }
    }

    #[test]
    fn a_calibrated_design_steers_by_the_responses_and_meets_the_floor() {
        for (name, layout, region) in cases() {
            let mics = layout.mics();
            let mut calibrations = vec![mismatched(mics, true), spread(mics)];
            if mics == 4 {
                calibrations.push(mismatch());
            }
            for (c, calibration) in calibrations.iter().enumerate() {
                let design = &mut calibrated(&layout, calibration, FLOOR);
                design.weights.place_alone(&region).unwrap();
                let n = design.n;
                for k in 0..=n / 2 {
                    let v = k as f64 / n as f64;
                    design.bin(k, &NOTHING).unwrap();
                    let at = format!("{name}, calibration {c}, bin {k}");
                    assert_the_calibrated_model(&design.weights, calibration, v, &at);
                    assert_passes_and_meets(&design.weights, calibration, v, f64::from(FLOOR), &at);
                    let mean = design
                        .weights
                        .responses
                        .iter()
                        .map(|[re, im]| re * re + im * im)
                        .sum::<f64>()
                        / mics as f64;
                    assert!((mean - 1.0).abs() < 1e-12, "{at}: mean square {mean}");
                }
            }
        }
    }

    /// Gains `[1, 0.5, 2, 0.7]`, repeated over `mics` microphones, and no
    /// phase: gains that differ by up to a factor of four.
    fn spread(mics: usize) -> Calibration {
        let gains: Vec<f32> = (0..mics).map(|m| [1.0, 0.5, 2.0, 0.7][m % 4]).collect();
        gain_and_delay(&gains, &vec![0.0; mics])
    }

    #[test]
    fn a_gain_common_to_every_microphone_changes_nothing() {
        for (name, layout, region) in cases() {
            let mics = layout.mics();
            let plain = &mut superdirective(&layout, FLOOR);
            plain.weights.place_alone(&region).unwrap();
            for gain in [1e-6, 0.1, 0.5, 2.0, 10.0, 1e6] {
                let common = &mut calibrated(&layout, &common_gain(mics, gain), FLOOR);
                common.weights.place_alone(&region).unwrap();
                for k in 0..=plain.n / 2 {
                    let at = format!("{name}, gain {gain}, bin {k}");
                    let want = plain.bin(k, &NOTHING).unwrap();
                    assert_eq!(common.bin(k, &NOTHING).unwrap().0, want.0, "{at}");
                    let greatest = plain
                        .weights
                        .w
                        .iter()
                        .map(|[re, im]| re.hypot(*im))
                        .fold(0.0, f64::max);
                    for (got, want) in common.weights.w.iter().zip(&plain.weights.w) {
                        assert!(
                            near(*got, *want, 1e-12 * greatest),
                            "{at}: {got:?} against {want:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_calibration_of_phase_alone_turns_the_weights() {
        for (name, layout, region) in cases() {
            let calibration = mismatched(layout.mics(), false);
            let plain = &mut superdirective(&layout, FLOOR);
            let turned = &mut calibrated(&layout, &calibration, FLOOR);
            plain.weights.place_alone(&region).unwrap();
            turned.weights.place_alone(&region).unwrap();
            let n = plain.n;
            for k in 0..=n / 2 {
                let v = k as f64 / n as f64;
                plain.bin(k, &NOTHING).unwrap();
                turned.bin(k, &NOTHING).unwrap();
                for m in 0..layout.mics() {
                    let want = times(response(&calibration, m, v), plain.weights.w[m]);
                    let got = turned.weights.w[m];
                    assert!(
                        near(got, want, 1e-9),
                        "{name}, bin {k}, w_{m}: {got:?} against {want:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_known_place_in_the_model_field_is_steered_by_the_responses() {
        let layout = in_frames(&line_frames());
        let near_place = Region::from(Ball::new(metres([6.0, 4.0, 0.0]), 0.0).unwrap());
        let arrivals = arrivals(&layout, &near_place);
        let calibration = mismatched(4, true);
        let power = 2.5;
        let known = [near_place];
        let given = given(&known, power, None);
        let design = &mut learning_with(&layout, &calibration, &line_at(98.0), &given);
        for k in [0, 1, 40, 128, 255, 256] {
            design.bin(k, &given).unwrap();
            let v = k as f64 / (2 * BLOCK) as f64;
            for m in 0..4 {
                let (r_m, a) = (response(&calibration, m, v), arrivals[m]);
                for (n, &b) in arrivals.iter().enumerate() {
                    let r_n = response(&calibration, n, v);
                    let place = times(times(r_m, steering(a, v)), conj(times(r_n, steering(b, v))));
                    let [re, im] = times(r_m, conj(r_n));
                    let coherence = sinc(2.0 * v * layout.travel(m, n));
                    let want = [
                        re * coherence + power * place[0],
                        im * coherence + power * place[1],
                    ];
                    let got = design.weights.field[m * 4 + n];
                    assert!(
                        near(got, want, 1e-12),
                        "bin {k}, ({m}, {n}): {got:?} against {want:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_shaped_calibration_is_read_at_each_bins_own_frequency() {
        let calibration = shaped(4, 24);
        let grid = |j: usize| j as f64 / 46.0;
        for (name, layout, region) in cases().into_iter().filter(|(_, l, _)| l.mics() == 4) {
            let design = &mut calibrated(&layout, &calibration, FLOOR);
            design.weights.place_alone(&region).unwrap();
            let n = design.n;
            // Bin 15 lies between grid points 1 and 2, where every microphone
            // but the first, whose gain is 1 and whose phase is a frame's
            // delay, differs from both points in gain and in phase.
            let between = 15.0 / n as f64;
            assert!(grid(1) < between && between < grid(2), "{name}");
            for m in 1..4 {
                let here = calibration.at(m, between).unwrap();
                for point in [grid(1), grid(2)] {
                    let there = calibration.at(m, point).unwrap();
                    assert!(
                        (here.gain - there.gain).abs() > 1e-4
                            && (here.phase - there.phase).abs() > 1e-4,
                        "{name}, microphone {m}: {here:?} against {there:?}"
                    );
                }
            }
            for k in 0..=n / 2 {
                let v = k as f64 / n as f64;
                design.bin(k, &NOTHING).unwrap();
                let at = format!("{name}, bin {k}");
                assert_the_calibrated_model(&design.weights, &calibration, v, &at);
                assert_passes_and_meets(&design.weights, &calibration, v, f64::from(FLOOR), &at);
            }
        }
    }

    #[test]
    fn a_new_calibration_is_what_the_next_weights_read() {
        let layout = test_array().layout(SCALE).unwrap();
        let region = line_at(98.0);
        let calibration = mismatched(4, true);
        let built = &mut calibrated(&layout, &calibration, FLOOR);
        let told = &mut superdirective(&layout, FLOOR);
        told.set_calibration(&calibration).unwrap();
        assert_eq!(told.calibration(), &calibration);
        let other = Calibration::identity(4, 3).unwrap();
        assert_eq!(
            told.set_calibration(&other),
            Err(Mismatch::Points {
                expected: 2,
                got: 3
            })
        );
        assert_eq!(told.calibration(), &calibration);
        built.weights.place_alone(&region).unwrap();
        told.weights.place_alone(&region).unwrap();
        for k in 0..=built.n / 2 {
            assert_eq!(built.bin(k, &NOTHING), told.bin(k, &NOTHING), "bin {k}");
            assert_eq!(built.weights.w, told.weights.w, "bin {k}");
        }
    }

    #[test]
    fn the_delay_a_calibration_states_is_its_phases_slope() {
        let delays = [0.0, -3.0, 0.37, 4.25];
        for calibration in [
            gain_and_delay(&[1.0; 4], &delays),
            delayed(&Calibration::identity(4, 129).unwrap(), &delays),
        ] {
            for (m, &delay) in delays.iter().enumerate() {
                let got = stated_delay(&calibration, m);
                assert!(
                    (got - delay).abs() < 1e-6,
                    "{} points, microphone {m}: {got} against {delay}",
                    calibration.points()
                );
            }
        }
        for points in [2, 257] {
            let calibration = Calibration::identity(4, points).unwrap();
            for m in 0..4 {
                assert_eq!(stated_delay(&calibration, m).abs(), 0.0, "{points} points");
            }
        }
        let gains = gain_and_delay(&[1.0, 0.8, 1.25, 0.9], &delays);
        let unit = gain_and_delay(&[1.0; 4], &delays);
        for m in 0..4 {
            assert_eq!(
                stated_delay(&gains, m).to_bits(),
                stated_delay(&unit, m).to_bits()
            );
        }
    }

    #[test]
    fn a_calibration_of_low_frequency_corners_states_almost_no_delay() {
        // A phase that is not a line in `v`: the corners turn it by up to
        // 0.2 rad below a few hundred hertz and by nearly nothing above, so
        // a slope read at the lowest frequencies alone states many frames.
        let calibration = corners(257);
        for m in 0..4 {
            let delay = stated_delay(&calibration, m);
            assert!(delay.abs() < 0.05, "microphone {m}: {delay} frames");
        }
    }
}
