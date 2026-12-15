//! Signals and measures the unit tests share. Every signal is made in code
//! from a fixed seed.

use crate::array::{Arrival, Layout, LineArray};
use crate::calibration::{Calibration, Response};
use crate::fft;
use crate::reference_spectra;
use crate::region::{Ball, Cone, Mirrored, Region};
use crate::region::{Kind, Observer};
use crate::sidelobe_noise::SidelobeNoiseConfig;
use crate::spectrum::Complex;
use crate::speech_direction::{Label, SpeechDirectionConfig};
use crate::vad::VadConfig;
use brenn_stage::{Pieces, Planar, PlanarMut, Span, StreamKey};
use std::f64::consts::PI;
use std::fmt;

/// A fixed-seed generator of uniform noise in [-1, 1).
pub(crate) struct Noise(pub(crate) u64);

impl Noise {
    pub(crate) fn next(&mut self) -> f32 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40;
        bits as f32 / (1u64 << 23) as f32 - 1.0
    }

    pub(crate) fn take(&mut self, count: usize) -> Vec<f32> {
        (0..count).map(|_| self.next()).collect()
    }
}

/// `len` values of a fixed pseudo-random sequence from `seed`, within
/// `[-amplitude, amplitude)`: xorshift64, another sequence than [`Noise`]'s.
pub(crate) fn noise(len: usize, amplitude: f32, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * amplitude
        })
        .collect()
}

/// `signal` multiplied by the factor that gives it mean power `power`.
/// Panics on a silent signal.
fn scaled_to_power(mut signal: Vec<f32>, power: f64) -> Vec<f32> {
    let current = mean_square(&signal);
    assert!(current > 0.0, "a silent signal has no scale");
    let gain = (power / current).sqrt() as f32;
    for x in &mut signal {
        *x *= gain;
    }
    signal
}

/// Uniform white noise of mean power `power`.
pub(crate) fn white(len: usize, power: f64, seed: u64) -> Vec<f32> {
    scaled_to_power(Noise(seed).take(len), power)
}

/// Uniform white noise as long as `echo`, `below_db` under its mean power.
pub(crate) fn noise_below(echo: &[f32], below_db: f64, seed: u64) -> Vec<f32> {
    white(
        echo.len(),
        mean_square(echo) * 10f64.powf(-below_db / 10.0),
        seed,
    )
}

/// `signal` with every sample multiplied by `gain`.
pub(crate) fn amplified(signal: &[f32], gain: f32) -> Vec<f32> {
    signal.iter().map(|x| x * gain).collect()
}

/// The bit patterns of `signal`'s samples: two signals are bit-identical
/// when these are equal, which `==` on `f32` does not say of `-0.0` against
/// `0.0` or of NaN.
pub(crate) fn bits(signal: &[f32]) -> Vec<u32> {
    signal.iter().map(|x| x.to_bits()).collect()
}

/// The bit patterns of complex values, real and imaginary parts, as [`bits`]
/// of real ones.
pub(crate) fn complex_bits(values: &[Complex]) -> Vec<(u32, u32)> {
    values
        .iter()
        .map(|v| (v.re.to_bits(), v.im.to_bits()))
        .collect()
}

/// A scene of `seconds` for the echo canceller's tests, with a block of
/// frames more so that the block holding the last frame of `seconds`
/// completes.
pub(crate) fn scene_len(seconds: f64) -> usize {
    frames(seconds) + reference_spectra::BLOCK
}

/// The echo canceller's tests' white scene: a white reference of
/// [`scene_len`]`(seconds)` frames through `room(200, 2)`, noise 20 dB below
/// the echo, from seeds `seed` and `seed + 1`. Returns the reference, the
/// microphone and the noise.
pub(crate) fn white_scene(seconds: f64, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let reference = white(scene_len(seconds), REFERENCE_POWER, seed);
    let echo = convolve(&reference, &room(200.0, 2));
    let noise = noise_below(&echo, 20.0, seed + 1);
    let mic = sum(&echo, &noise);
    (reference, mic, noise)
}

/// The transform of the reference's `[previous ; current]`, `current`
/// zero-padded to a block, bins `0..=BLOCK`, made here: what
/// `reference_spectra` hands as a block's or a tail's newest spectrum.
pub(crate) fn reference_transform(previous: &[f32], current: &[f32]) -> Vec<Complex> {
    let block = reference_spectra::BLOCK;
    let mut data = vec![Complex::ZERO; 2 * block];
    for (value, x) in data.iter_mut().zip(previous.iter().chain(current)) {
        *value = Complex::new(*x, 0.0);
    }
    fft::Fft::new(2 * block).forward(&mut data);
    data.truncate(block + 1);
    data
}

/// The speech-like signal: uniform noise through the one-pole low-pass
/// `s = 0.9 s + w`, its envelope swung by `0.55 + 0.45 sin(2 pi 3 t / 16000)`,
/// scaled to mean power `power`.
pub(crate) fn low_passed(len: usize, power: f64, seed: u64) -> Vec<f32> {
    let mut noise = Noise(seed);
    let mut state = 0.0f32;
    let signal = (0..len)
        .map(|t| {
            state = 0.9 * state + noise.next();
            let swing = 0.55 + 0.45 * (2.0 * std::f64::consts::PI * 3.0 * t as f64 / 16000.0).sin();
            state * swing as f32
        })
        .collect();
    scaled_to_power(signal, power)
}

/// The test echo path: 1200 taps of uniform noise times `exp(-k / decay)`,
/// the first tap set to 5.2, the whole scaled to unit energy.
pub(crate) fn test_path(decay: f64, seed: u64) -> Vec<f32> {
    let mut noise = Noise(seed);
    let mut path: Vec<f64> = (0..1200)
        .map(|k| f64::from(noise.next()) * (-(k as f64) / decay).exp())
        .collect();
    path[0] = 5.2;
    let energy: f64 = path.iter().map(|h| h * h).sum();
    path.iter().map(|h| (h / energy.sqrt()) as f32).collect()
}

/// The tests' sample rate, a nominal 16 kHz.
pub(crate) const FS: usize = 16000;

/// The bulk delay ahead of the test path, in frames.
pub(crate) const BULK: usize = 40;

/// The power of uniform noise of amplitude 0.1.
pub(crate) const REFERENCE_POWER: f64 = 0.01 / 3.0;

/// `seconds` in frames at `FS`.
pub(crate) fn frames(seconds: f64) -> usize {
    (seconds * FS as f64).round() as usize
}

/// The test path behind the bulk delay: 1240 taps.
pub(crate) fn room(decay: f64, seed: u64) -> Vec<f32> {
    let mut path = vec![0.0; BULK];
    path.extend(test_path(decay, seed));
    path
}

/// The output frames that carry the input frames over `[start, end)`
/// seconds, in an output `lag` frames late.
pub(crate) fn out_span(out: &[f32], start: f64, end: f64, lag: usize) -> &[f32] {
    &out[frames(start) + lag..frames(end) + lag]
}

/// The output's power over the noise's on the same input frames, dB, in an
/// output `lag` frames late.
pub(crate) fn over_noise(out: &[f32], noise: &[f32], start: f64, end: f64, lag: usize) -> f64 {
    power_db(out_span(out, start, end, lag)) - power_db(&noise[frames(start)..frames(end)])
}

/// `signal` through `path`, causal, as long as `signal`: frames before the
/// start count as zero.
pub(crate) fn convolve(signal: &[f32], path: &[f32]) -> Vec<f32> {
    (0..signal.len())
        .map(|t| {
            path.iter()
                .take(t + 1)
                .enumerate()
                .map(|(k, h)| f64::from(*h) * f64::from(signal[t - k]))
                .sum::<f64>() as f32
        })
        .collect()
}

/// `a` with `b` added frame by frame. Panics on different lengths.
pub(crate) fn sum(a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len(), "summed signals differ in length");
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// The mean of the squared samples, in `f64`. Panics on an empty span.
pub(crate) fn mean_square(span: &[f32]) -> f64 {
    assert!(!span.is_empty(), "an empty span has no power");
    span.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / span.len() as f64
}

/// The mean power of `span` in dB. Panics on an empty span.
pub(crate) fn power_db(span: &[f32]) -> f64 {
    10.0 * mean_square(span).log10()
}

/// The gain of `s` in `out`, `sum(out s) / sum(s^2)`, in dB of amplitude.
/// Panics on different lengths, a silent `s` or a gain not above zero.
pub(crate) fn gain_db(out: &[f32], s: &[f32]) -> f64 {
    assert_eq!(out.len(), s.len(), "the two spans differ in length");
    let cross: f64 = out
        .iter()
        .zip(s)
        .map(|(o, x)| f64::from(*o) * f64::from(*x))
        .sum();
    let energy: f64 = s.iter().map(|x| f64::from(*x).powi(2)).sum();
    assert!(energy > 0.0, "a silent signal has no gain");
    let gain = cross / energy;
    assert!(gain > 0.0, "gain {gain} is not above zero");
    20.0 * gain.log10()
}

/// The amplitude of the sinusoid at `frequency` cycles per frame in
/// `signal`, fitted by least squares on a sine and a cosine from frame
/// `start` on.
pub(crate) fn amplitude(signal: &[f32], frequency: f64, start: usize) -> f64 {
    let (mut ss, mut sc, mut cc, mut ys, mut yc) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (t, &y) in signal.iter().enumerate().skip(start) {
        let (s, c) = (2.0 * PI * frequency * t as f64).sin_cos();
        let y = f64::from(y);
        ss += s * s;
        sc += s * c;
        cc += c * c;
        ys += y * s;
        yc += y * c;
    }
    let det = ss * cc - sc * sc;
    let a = (ys * cc - yc * sc) / det;
    let b = (yc * ss - ys * sc) / det;
    a.hypot(b)
}

/// The `input.len()`-point discrete Fourier transform by its definition, in
/// `f64`, unscaled: bin `k` is `sum_t input[t] exp(sign 2 pi i k t / N)`.
pub(crate) fn dft(input: &[Complex], sign: f64) -> Vec<(f64, f64)> {
    let n = input.len();
    (0..n)
        .map(|k| {
            input
                .iter()
                .enumerate()
                .fold((0.0, 0.0), |(re, im), (t, x)| {
                    let angle = sign * 2.0 * PI * (k * t) as f64 / n as f64;
                    let (s, c) = angle.sin_cos();
                    let (xr, xi) = (f64::from(x.re), f64::from(x.im));
                    (re + xr * c - xi * s, im + xr * s + xi * c)
                })
        })
        .collect()
}

/// `n` channels of independent white noise of mean power `power`, `len`
/// frames, channel `c`'s from seed `seed + c`, as [`with_noise`] adds it.
pub(crate) fn noises(n: usize, len: usize, power: f64, seed: u64) -> Vec<Vec<f32>> {
    (0..n).map(|c| white(len, power, seed + c as u64)).collect()
}

/// How many frames before the array's centre microphone `m` hears a plane
/// wave from `angle`: `(m - (M - 1) / 2) * spacing * cos(angle)`.
fn advance(array: &LineArray, m: usize, angle: f32) -> f64 {
    let centre = (array.mics() - 1) as f64 / 2.0;
    (m as f64 - centre) * f64::from(array.spacing()) * f64::from(angle).cos()
}

/// One degree, in radians.
pub(crate) const DEGREE: f32 = std::f32::consts::PI / 180.0;

/// `vad`'s tested setting, blocks of 256: the setting the tests of stages
/// that read its marks run it at.
pub(crate) fn tested_vad_config() -> VadConfig {
    VadConfig {
        block: 256,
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

/// `speech_direction`'s tested setting, blocks of 256, read over the outer
/// pair of [`test_array`]'s line, `(0, 3)`, at weight 1: the setting the
/// tests of that stage and of the stages fed by it run it at.
pub(crate) fn tested_speech_direction_config() -> SpeechDirectionConfig {
    SpeechDirectionConfig {
        block: 256,
        first_bin: 10,
        last_bin: 128,
        group: 2,
        min_marked: 3,
        noise_memory: 187.0,
        min_noise_blocks: 20,
        points: 401,
        apart: 15.0 * DEGREE,
        sources: 2,
        window: 64,
        min_voters: 3,
        observer: Observer(4),
    }
}

/// The label of `speech_direction`'s tested setting.
pub(crate) const TESTED_SPEECH_DIRECTION_LABEL: Label = Label {
    kind: Kind::Unclassified,
    subtract: true,
};

/// `sidelobe_noise`'s tested setting: blocks of 256 and one target.
pub(crate) fn tested_sidelobe_noise_config() -> SidelobeNoiseConfig {
    SidelobeNoiseConfig {
        block: 256,
        first_bin: 10,
        last_bin: 128,
        targets: 1,
        taps: 5,
        stretch: 16,
        ring: 62,
        warm: 8,
        share: 0.5,
        memory: 4,
        delay: 5,
        min_white_noise_gain: 0.1,
    }
}

/// The array the multi-microphone tests share: four microphones 1.54 frames
/// apart, 33 mm at 16 kHz.
pub(crate) fn test_array() -> LineArray {
    LineArray::new(4, 1.54).unwrap()
}

/// The direction at `degrees` from the axis of [`test_array`], width 0.
pub(crate) fn at(degrees: f32) -> Region {
    test_array()
        .cone(degrees * DEGREE, 0.0)
        .map(Region::from)
        .unwrap()
}

/// The direction at `degrees` from `x` towards `y` in the plane `z = 0`,
/// apex at the origin and width 0, as its mirror image across that plane.
pub(crate) fn in_plane(degrees: f32) -> Region {
    let a = f64::from(degrees * DEGREE);
    Region::from(
        Mirrored::new(
            Cone::new([0.0; 3], [a.cos() as f32, a.sin() as f32, 0.0], 0.0, 0.0)
                .unwrap()
                .into(),
            [0.0; 3],
            [0.0, 0.0, 1.0],
        )
        .unwrap(),
    )
}

/// Frames per metre at a nominal 16 kHz and 343 m/s.
pub(crate) const SCALE: f32 = 16000.0 / 343.0;

/// A layout whose microphones are at `frames` of travel from the origin.
pub(crate) fn in_frames(frames: &[[f64; 3]]) -> Layout {
    let metres: Vec<[f32; 3]> = frames.iter().map(|&p| metres(p)).collect();
    Layout::new(&metres, SCALE).unwrap()
}

/// `frames` of travel from the origin, in metres at [`SCALE`].
pub(crate) fn metres(frames: [f64; 3]) -> [f32; 3] {
    frames.map(|x| (x / f64::from(SCALE)) as f32)
}

/// The microphones of [`test_array`], in frames of travel from its centre.
pub(crate) fn line_frames() -> Vec<[f64; 3]> {
    (0..4)
        .map(|m| [(m as f64 - 1.5) * 1.54, 0.0, 0.0])
        .collect()
}

/// The beam designs' cases: a name, a layout and a region in it.
pub(crate) fn cases() -> Vec<(&'static str, Layout, Region)> {
    let line = test_array();
    let on_line = line.layout(SCALE).unwrap();
    let square = in_frames(&[
        [-1.2, -1.2, 0.0],
        [1.2, -1.2, 0.0],
        [1.2, 1.2, 0.0],
        [-1.2, 1.2, 0.0],
    ]);
    let tetrahedron = in_frames(&[
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ]);
    let uneven = in_frames(&[
        [-3.0, 0.0, 0.0],
        [-1.2, 0.0, 0.0],
        [0.4, 0.0, 0.0],
        [3.8, 0.0, 0.0],
    ]);
    let mut two = Vec::new();
    for p in line_frames() {
        two.push([p[0] - 60.0, p[1], p[2]]);
    }
    for p in line_frames() {
        two.push([p[1], p[0] + 80.0, p[2]]);
    }
    vec![
        (
            "line, along the axis",
            on_line.clone(),
            line.cone(0.0, 0.0).map(Region::from).unwrap(),
        ),
        (
            "line, broadside",
            on_line.clone(),
            line.cone(90.0 * DEGREE, 0.0).map(Region::from).unwrap(),
        ),
        (
            "line, 48 degrees",
            on_line,
            line.cone(48.0 * DEGREE, 0.0).map(Region::from).unwrap(),
        ),
        (
            "square",
            square.clone(),
            Region::from(Cone::new(square.centre(), [1.0, 0.3, 0.2], 0.0, 0.0).unwrap()),
        ),
        (
            "tetrahedron",
            tetrahedron.clone(),
            Region::from(Cone::new(tetrahedron.centre(), [0.2, 0.5, 0.8], 0.0, 0.0).unwrap()),
        ),
        (
            "uneven line",
            uneven.clone(),
            Region::from(Cone::new(uneven.centre(), [1.0, 0.0, 0.0], 0.0, 0.0).unwrap()),
        ),
        (
            "place 36 frames from the line",
            in_frames(&line_frames()),
            Region::from(Ball::new(metres([20.0, 30.0, 0.0]), 0.0).unwrap()),
        ),
        (
            "two lines at right angles",
            in_frames(&two),
            Region::from(Ball::new(metres([30.0, 40.0, 5.0]), 0.0).unwrap()),
        ),
    ]
}

/// Eight later arrivals of an interferer on the test line, as a room's
/// reflections: direction in degrees, lateness in frames and gain.
pub(crate) const LATER: [(f32, f64, f64); 8] = [
    (150.0, 90.0, 0.60),
    (60.0, 170.0, 0.50),
    (120.0, 260.0, 0.42),
    (10.0, 370.0, 0.35),
    (170.0, 500.0, 0.30),
    (75.0, 640.0, 0.25),
    (135.0, 800.0, 0.20),
    (45.0, 1000.0, 0.16),
];

/// What each microphone of `layout` hears from `region`.
pub(crate) fn arrivals(layout: &Layout, region: &Region) -> Vec<Arrival> {
    let mut out = vec![
        Arrival {
            advance: 0.0,
            gain: 1.0
        };
        layout.mics()
    ];
    layout.arrivals(region, &mut out).unwrap();
    out
}

/// The calibration of `mics` microphones that states no difference, at two
/// points.
pub(crate) fn identity(mics: usize) -> Calibration {
    Calibration::identity(mics, 2).unwrap()
}

/// The calibration at two points that states, per microphone, gain
/// `gains[m]` and a delay of `delays[m]` frames: phase 0 at `v = 0` and
/// `-pi delays[m]` at `v = 1/2`, which a two-point calibration states
/// exactly at every `v`.
pub(crate) fn gain_and_delay(gains: &[f32], delays: &[f64]) -> Calibration {
    let mics = gains.len();
    let gains: Vec<f32> = gains.iter().flat_map(|&g| [g, g]).collect();
    let phases: Vec<f32> = delays
        .iter()
        .flat_map(|&d| [0.0, (-PI * d) as f32])
        .collect();
    Calibration::new(mics, 2, &gains, &phases).unwrap()
}

/// The calibration of `mics` microphones that states gain `gain` for every
/// one and no phase: a gain common to every microphone.
pub(crate) fn common_gain(mics: usize, gain: f32) -> Calibration {
    gain_and_delay(&vec![gain; mics], &vec![0.0; mics])
}

/// `ρ(v) = sqrt((1 / M) Σ_m |c_m(v)|^2)`, the microphones' root-mean-square
/// gain at `v` cycles per frame as `calibration` states it.
pub(crate) fn rms_gain(calibration: &Calibration, v: f64) -> f64 {
    let mics = calibration.mics();
    let power: f64 = (0..mics)
        .map(|m| calibration.at(m, v).unwrap().gain.powi(2))
        .sum();
    (power / mics as f64).sqrt()
}

/// Microphone `m`'s response at `v` cycles per frame as the beams read it,
/// `r_m = c_m(v) / ρ(v)`, real and imaginary parts.
pub(crate) fn read_response(calibration: &Calibration, m: usize, v: f64) -> [f64; 2] {
    let [re, im] = calibration.at(m, v).unwrap().rectangular();
    let rho = rms_gain(calibration, v);
    [re / rho, im / rho]
}

/// Gains of about 20 % per microphone of four: the gains of [`mismatch`].
pub(crate) const MISMATCH_GAINS: [f32; 4] = [1.0, 0.8, 1.25, 0.9];

/// Whole-frame delays of up to two frames per microphone of four: the
/// delays of [`mismatch`].
pub(crate) const MISMATCH_DELAYS: [usize; 4] = [0, 1, 0, 2];

/// [`MISMATCH_DELAYS`] in frames, as [`gain_and_delay`] takes them.
pub(crate) fn mismatch_delays() -> [f64; 4] {
    MISMATCH_DELAYS.map(|d| d as f64)
}

/// The calibration that states [`MISMATCH_GAINS`] and [`MISMATCH_DELAYS`].
pub(crate) fn mismatch() -> Calibration {
    gain_and_delay(&MISMATCH_GAINS, &mismatch_delays())
}

/// The delays, in frames, that make a source at `from` on `layout` arrive at
/// each microphone as one at `to` does: `a_m(from) - a_m(to)`.
pub(crate) fn moving(layout: &Layout, from: &Region, to: &Region) -> Vec<f64> {
    let to = arrivals(layout, to);
    arrivals(layout, from)
        .iter()
        .zip(&to)
        .map(|(a, b)| a.advance - b.advance)
        .collect()
}

/// `calibration` with `-2 pi v delays[m]` added to microphone `m`'s phase at
/// each grid point `v`: a delay of `delays[m]` frames on top of what it
/// states.
pub(crate) fn delayed(calibration: &Calibration, delays: &[f64]) -> Calibration {
    let (mics, points) = (calibration.mics(), calibration.points());
    let gains: Vec<f32> = (0..mics)
        .flat_map(|m| calibration.gains(m).to_vec())
        .collect();
    let phases: Vec<f32> = (0..mics)
        .flat_map(|m| {
            calibration
                .phases(m)
                .iter()
                .enumerate()
                .map(move |(j, &p)| {
                    let v = j as f64 / (2 * (points - 1)) as f64;
                    (f64::from(p) - 2.0 * PI * v * delays[m]) as f32
                })
                .collect::<Vec<f32>>()
        })
        .collect();
    Calibration::new(mics, points, &gains, &phases).unwrap()
}

/// The coefficients `(a_m, b_m, p_m)` of the shaped error's two sections per
/// microphone: microphone 0's are zero, leaving the all-pass's one frame.
const SHAPED: [(f64, f64, f64); 4] = [
    (0.0, 0.0, 0.0),
    (0.3, 0.1, 0.2),
    (0.1, 0.4, 0.45),
    (0.45, 0.2, 0.1),
];

/// The shaped error's response at `v` cycles per frame for microphone `m`
/// of at most four: a real, causal, stable filter of a shelf and an all-pass,
///
/// ```text
/// H_m(z) = (1 - b_m z^-1) / (1 - a_m z^-1)  *  (z^-1 - p_m) / (1 - p_m z^-1)
/// ```
///
/// as a gain and a phase that runs continuously from 0 at `v = 0` to `-pi`
/// at `v = 1/2`, a gain that varies with frequency and a phase that is not
/// linear in it.
pub(crate) fn shaped_response(m: usize, v: f64) -> Response {
    let (a, b, p) = SHAPED[m];
    let turn = -2.0 * PI * v;
    // `1 - c z^-1` for `c` within [0, 1) has a positive real part, so each
    // angle is continuous in `v`.
    let section = |c: f64| {
        let (re, im) = (1.0 - c * turn.cos(), -c * turn.sin());
        (re.hypot(im), im.atan2(re))
    };
    let ((zero, zero_phase), (pole, pole_phase), (_, pass_phase)) =
        (section(b), section(a), section(p));
    Response {
        gain: zero / pole,
        phase: zero_phase - pole_phase + turn - 2.0 * pass_phase,
    }
}

/// The calibration that states [`shaped_response`] for `mics` microphones at
/// `points` grid points.
pub(crate) fn shaped(mics: usize, points: usize) -> Calibration {
    let v = |j: usize| j as f64 / (2 * (points - 1)) as f64;
    let response = |m: usize| (0..points).map(move |j| shaped_response(m, v(j)));
    let gains: Vec<f32> = (0..mics)
        .flat_map(|m| response(m).map(|r| r.gain as f32))
        .collect();
    let phases: Vec<f32> = (0..mics)
        .flat_map(|m| response(m).map(|r| r.phase as f32))
        .collect();
    Calibration::new(mics, points, &gains, &phases).unwrap()
}

/// Microphone `m`'s frames through the shaped error's filter of
/// [`shaped_response`], causal and from rest, in `f64`, as long as `signal`:
/// the frames a microphone that differs as [`shaped`] states would give.
pub(crate) fn through_shaped(m: usize, signal: &[f32]) -> Vec<f32> {
    let (a, b, p) = SHAPED[m];
    // The shelf's input and output and the all-pass's output, one frame back.
    let (mut x1, mut shelf1, mut out1) = (0.0, 0.0, 0.0);
    signal
        .iter()
        .map(|&x| {
            let x = f64::from(x);
            let shelf = x - b * x1 + a * shelf1;
            let out = shelf1 - p * shelf + p * out1;
            (x1, shelf1, out1) = (x, shelf, out);
            out as f32
        })
        .collect()
}

/// Each microphone of `mics` multiplied by `gains[m]` and `delays[m]` frames
/// late, as long as it was, frames before the start counting as zero: the
/// frames of microphones that differ as [`gain_and_delay`] states.
pub(crate) fn late(mics: &[Vec<f32>], gains: &[f32], delays: &[usize]) -> Vec<Vec<f32>> {
    mics.iter()
        .zip(gains.iter().zip(delays))
        .map(|(c, (&gain, &delay))| {
            let mut out = vec![0.0; c.len()];
            for (y, x) in out[delay..].iter_mut().zip(c) {
                *y = gain * x;
            }
            out
        })
        .collect()
}

/// The corners, in hertz at a rate of 16 kHz, of four microphones that are
/// first-order high-passes.
const CORNERS: [f64; 4] = [50.0, 60.0, 40.0, 75.0];

/// The calibration at `points` grid points of four microphones that are
/// first-order high-passes with corners [`CORNERS`] at a rate of 16 kHz,
/// each stated against microphone 0, since a high-pass's own gain at `v = 0`
/// is a zero: at `f = 16000 v` Hz, `c_m = (f_0 + i f) / (f_m + i f)`, gain
/// `hypot(f_0, f) / hypot(f_m, f)` and phase `atan2(f, f_0) - atan2(f, f_m)`,
/// in `f64`. Microphone 0's is identity; the phases are zero at `v = 0`,
/// within a few thousandths of a radian of it at `v = 1/2`, and about 0.2
/// rad at most between.
pub(crate) fn corners(points: usize) -> Calibration {
    let f = |j: usize| 16000.0 * j as f64 / (2 * (points - 1)) as f64;
    let f0 = CORNERS[0];
    let gains: Vec<f32> = CORNERS
        .iter()
        .flat_map(|&fm| (0..points).map(move |j| (f0.hypot(f(j)) / fm.hypot(f(j))) as f32))
        .collect();
    let phases: Vec<f32> = CORNERS
        .iter()
        .flat_map(|&fm| (0..points).map(move |j| (f(j).atan2(f0) - f(j).atan2(fm)) as f32))
        .collect();
    Calibration::new(4, points, &gains, &phases).unwrap()
}

/// Multiplies bin `k` of each channel of `values`, `block + 1` bins a
/// channel, channel after channel, by the response `calibration` states for
/// that channel's microphone at `k / (2 block)`, in `f64`: spectra as
/// microphones that differ as it states would give them.
pub(crate) fn erred(values: &mut [Complex], block: usize, calibration: &Calibration) {
    let bins = block + 1;
    for (c, channel) in values.chunks_mut(bins).enumerate() {
        for (k, x) in channel.iter_mut().enumerate() {
            let [cr, ci] = calibration
                .at(c, k as f64 / (2 * block) as f64)
                .unwrap()
                .rectangular();
            let (re, im) = (f64::from(x.re), f64::from(x.im));
            *x = Complex::new((re * cr - im * ci) as f32, (re * ci + im * cr) as f32);
        }
    }
}

/// `mics`, each with independent white noise of mean power `power` added,
/// microphone `m`'s from seed `seed + m`.
pub(crate) fn with_noise(mics: &[Vec<f32>], power: f64, seed: u64) -> Vec<Vec<f32>> {
    mics.iter()
        .enumerate()
        .map(|(m, c)| sum(c, &white(c.len(), power, seed + m as u64)))
        .collect()
}

/// Each microphone's copy of the unit sine at `frequency` cycles per frame
/// arriving from `angle`, `len` frames: microphone `m` is
/// `sin(2 pi frequency (t + advance))`, the array's centre hearing
/// `sin(2 pi frequency t)`.
pub(crate) fn plane_tone(
    array: &LineArray,
    angle: f32,
    frequency: f64,
    len: usize,
) -> Vec<Vec<f32>> {
    arriving_tone(&line_arrivals(array, angle), frequency, len)
}

/// Each microphone's copy of the unit sine at `frequency` cycles per frame,
/// `len` frames, for a source that reaches microphone `m` `arrivals[m]`
/// ahead of the centre and at its gain: microphone `m` is
/// `gain sin(2 pi frequency (t + advance))`, the centre hearing
/// `sin(2 pi frequency t)`.
pub(crate) fn arriving_tone(arrivals: &[Arrival], frequency: f64, len: usize) -> Vec<Vec<f32>> {
    arrivals
        .iter()
        .map(|&Arrival { advance, gain }| {
            (0..len)
                .map(|t| (gain * (2.0 * PI * frequency * (t as f64 + advance)).sin()) as f32)
                .collect()
        })
        .collect()
}

/// A line's arrivals from `angle`, by [`advance`], each at gain 1.
fn line_arrivals(array: &LineArray, angle: f32) -> Vec<Arrival> {
    (0..array.mics())
        .map(|m| Arrival {
            advance: advance(array, m, angle),
            gain: 1.0,
        })
        .collect()
}

/// A source heard by an array: what the array's centre hears, and each
/// microphone's copy.
pub(crate) struct PlaneWave {
    pub(crate) centre: Vec<f32>,
    pub(crate) mics: Vec<Vec<f32>>,
}

/// A random-phase source of flat spectrum arriving from `angle`, `len`
/// frames, a power of two: every bin from `band.0` to `band.1` cycles per
/// frame holds unit magnitude, the others zero, and microphone `m`'s copy is
/// the spectrum times the exact phase ramp of its advance, so that a delay
/// of any fraction of a frame is exact for the signal taken as periodic in
/// `len`. Bins 0 and `len / 2` are zero. Scaled so that the centre's mean
/// power is `power`. The same seed gives the same phases whatever the band.
pub(crate) fn plane_wave(
    array: &LineArray,
    angle: f32,
    band: (f64, f64),
    len: usize,
    power: f64,
    seed: u64,
) -> PlaneWave {
    arriving_wave(&line_arrivals(array, angle), band, len, power, seed)
}

/// As [`plane_wave`], for a source that reaches microphone `m`
/// `arrivals[m]` ahead of the centre and at its gain: microphone `m`'s copy
/// is the centre's advanced by the advance and multiplied by the gain. The
/// centre's mean power is `power`.
pub(crate) fn arriving_wave(
    arrivals: &[Arrival],
    band: (f64, f64),
    len: usize,
    power: f64,
    seed: u64,
) -> PlaneWave {
    shaped_wave(
        arrivals,
        |f| (f >= band.0 && f <= band.1).then_some(1.0),
        len,
        power,
        seed,
    )
}

/// A flat source in `band` at `region` on `layout`, `len` frames: the
/// microphones of [`arriving_wave`] at the region's arrivals.
pub(crate) fn source(
    layout: &Layout,
    region: &Region,
    band: (f64, f64),
    len: usize,
    power: f64,
    seed: u64,
) -> Vec<Vec<f32>> {
    arriving_wave(&arrivals(layout, region), band, len, power, seed).mics
}

/// As [`plane_wave`] over the whole band, with the speech-like tilt of
/// [`low_passed`]: bin magnitudes follow the one-pole low-pass
/// `1 / |1 - 0.9 e^(-2 pi i f)|`, 25 dB down from the lowest frequencies to
/// half the rate.
pub(crate) fn tilted_plane_wave(
    array: &LineArray,
    angle: f32,
    len: usize,
    power: f64,
    seed: u64,
) -> PlaneWave {
    shaped_wave(
        &line_arrivals(array, angle),
        |f| Some(1.0 / (1.81 - 1.8 * (2.0 * PI * f).cos()).sqrt()),
        len,
        power,
        seed,
    )
}

/// A random-phase source of `len` frames, a power of two, reaching
/// microphone `m` `arrivals[m]` ahead of the centre and at its gain, bin
/// `k`'s magnitude being `magnitude(k / len)` and `None` an empty bin. Bins 0
/// and `len / 2` are zero. Scaled so that the centre's mean power is
/// `power`.
fn shaped_wave(
    arrivals: &[Arrival],
    magnitude: impl Fn(f64) -> Option<f64>,
    len: usize,
    power: f64,
    seed: u64,
) -> PlaneWave {
    let mut noise = Noise(seed);
    let bins: Vec<Option<(f64, f64)>> = (0..len / 2)
        .map(|k| {
            let phase = PI * f64::from(noise.next());
            let size = magnitude(k as f64 / len as f64);
            if k == 0 {
                None
            } else {
                size.map(|s| (s, phase))
            }
        })
        .collect();
    let delayed = |lead: f64| -> Vec<f32> {
        let mut spectrum = vec![Complex::ZERO; len];
        for (k, bin) in bins.iter().enumerate() {
            if let Some((size, phase)) = bin {
                let turn = phase + 2.0 * PI * k as f64 * lead / len as f64;
                let bin = Complex::new((size * turn.cos()) as f32, (size * turn.sin()) as f32);
                spectrum[k] = bin;
                spectrum[len - k] = bin.conj();
            }
        }
        fft::inverse(&mut spectrum);
        spectrum.iter().map(|x| x.re).collect()
    };
    let centre = delayed(0.0);
    let gain = (power / mean_square(&centre)).sqrt() as f32;
    PlaneWave {
        centre: amplified(&centre, gain),
        mics: arrivals
            .iter()
            .map(|a| amplified(&delayed(a.advance), (f64::from(gain) * a.gain) as f32))
            .collect(),
    }
}

// TODO(quality-protocol-test-harness-copied-from-beam): `beam`'s test module
// keeps its own copies of `run_stage`, `views` and `two_blocks`.

/// The stream the stage harness hands microphones on.
pub(crate) const STREAM: StreamKey = StreamKey(5);

/// The microphones a stage is handed by [`run_stage`], in pieces.
pub(crate) type StageSource<'a> = Pieces<Planar<'a, f32>>;

/// The output a stage writes to under [`run_stage`], in pieces.
pub(crate) type StageSink<'a, 'b> = Pieces<PlanarMut<'a, 'b, f32>>;

/// Each channel as a slice.
pub(crate) fn views(mics: &[Vec<f32>]) -> Vec<&[f32]> {
    mics.iter().map(Vec::as_slice).collect()
}

/// What a stage of `outputs` channels and lag `lag` writes for `mics`, a
/// stream from frame 0 on [`STREAM`], consumed by `process` over
/// `[from, to)` in spans of at most `step` frames, read and written through
/// pieces of at most `most` frames: the frame the first span written starts
/// at, and from there one vector per output channel as long as what was
/// written. Asserts that each span written starts where the last ended.
pub(crate) fn run_stage<E: fmt::Debug>(
    outputs: usize,
    lag: u64,
    mics: &[Vec<f32>],
    (from, to): (u64, u64),
    (step, most): (u64, u64),
    mut process: impl FnMut(&StageSource<'_>, Span, &mut StageSink<'_, '_>) -> Result<Span, E>,
) -> (u64, Vec<Vec<f32>>) {
    let views = views(mics);
    let source = Pieces::new(Planar::new(STREAM, 0, &views).unwrap(), most);
    let room = from.saturating_sub(lag);
    let mut out = vec![vec![0.0; (to - room) as usize]; outputs];
    let mut slices: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
    let mut sink = Pieces::new(PlanarMut::new(room, &mut slices).unwrap(), most);
    let mut first = None;
    let mut end = 0;
    let mut at = from;
    while at < to {
        let next = (at + step).min(to);
        let written = process(&source, Span::new(at, next).unwrap(), &mut sink).unwrap();
        if first.is_some() {
            assert_eq!(written.start(), end, "spans written follow on");
        }
        first.get_or_insert(written.start());
        end = written.end();
        at = next;
    }
    let first = first.unwrap();
    let out = out
        .iter()
        .map(|c| c[(first - room) as usize..(end - room) as usize].to_vec())
        .collect();
    (first, out)
}

/// Four microphones: frames 0 to 100 from seeds 461 on, 100 to 200 from
/// seeds 471 on.
pub(crate) fn two_blocks() -> Vec<Vec<f32>> {
    (0..4)
        .map(|m| {
            let mut channel = white(100, 0.1, 461 + m);
            channel.extend(white(100, 0.1, 471 + m));
            channel
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The line's advances from `angle`, worked here from the formula, each
    /// at gain 1.
    fn by_hand(array: &LineArray, angle: f32) -> Vec<Arrival> {
        (0..array.mics())
            .map(|m| Arrival {
                advance: (m as f64 - 1.5) * f64::from(array.spacing()) * f64::from(angle).cos(),
                gain: 1.0,
            })
            .collect()
    }

    #[test]
    fn the_generators_by_arrival_give_the_line_generators_to_the_bit() {
        let array = test_array();
        for angle in [0.0, 50.0 * DEGREE, 90.0 * DEGREE, 170.0 * DEGREE] {
            let arrivals = by_hand(&array, angle);
            let tones = arriving_tone(&arrivals, 0.07, 500);
            for (got, want) in tones.iter().zip(&plane_tone(&array, angle, 0.07, 500)) {
                assert_eq!(bits(got), bits(want), "tone from {angle}");
            }
            let wave = arriving_wave(&arrivals, (0.01, 0.4), 1024, 0.1, 7);
            let line = plane_wave(&array, angle, (0.01, 0.4), 1024, 0.1, 7);
            assert_eq!(bits(&wave.centre), bits(&line.centre), "wave from {angle}");
            for (got, want) in wave.mics.iter().zip(&line.mics) {
                assert_eq!(bits(got), bits(want), "wave from {angle}");
            }
        }
    }

    #[test]
    fn a_gain_scales_a_microphone_copy() {
        let arrivals = [
            Arrival {
                advance: 0.3,
                gain: 1.0,
            },
            Arrival {
                advance: -0.3,
                gain: 0.5,
            },
        ];
        let wave = arriving_wave(&arrivals, (0.01, 0.4), 1024, 0.1, 7);
        let ratio = mean_square(&wave.mics[1]) / mean_square(&wave.mics[0]);
        assert!((ratio - 0.25).abs() < 1e-4, "{ratio}");
        let tones = arriving_tone(&arrivals, 0.07, 2000);
        assert!((amplitude(&tones[1], 0.07, 0) - 0.5).abs() < 1e-4);
    }
}
