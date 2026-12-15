//! Where the microphones of an array are, for any layout, and how a source's
//! sound reaches each of them.
//!
//! **Channels.** The microphones are the channels of one
//! `brenn_stage::FrameSource<f32>`: channel `m` is microphone `m`.
//!
//! **The frame.** A [`Layout`] holds each microphone's position as Cartesian
//! coordinates `[x, y, z]` in metres, right-handed, in a frame whose origin
//! and axes are chosen by whoever gives the positions. The crate fixes no
//! origin and no "up". Every [`Region`] handed to a layout is in that
//! layout's frame; converting into it from a room's or a camera's frame is
//! the caller's.
//!
//! **The scale.** Beside its positions a layout holds its frames per metre:
//! how many frames of the microphones' clock sound takes to travel one metre,
//! that clock's nominal rate over the speed of sound. A nominal 16 kHz at
//! 343 m/s is 46.65, and 33.3 mm is then 1.553 frames. Whoever builds the
//! layout hands it; the crate holds no default and no speed of sound. Every
//! time the crate takes from a layout is a distance multiplied by the scale.
//!
//! **The relation.** [`Layout::arrivals`] says, for a region, how many
//! frames before the layout's centre each microphone hears the source and
//! at what level ([`Arrival`]). It reads the region's centre and never its
//! width. A cone is a plane wave; a ball's centre and a ring's circle spread
//! spherically.
//!
//! - *A direction needs an apex among the microphones.* A cone is accepted
//!   only where its apex is no farther from the layout's centre than the
//!   farthest microphone; [`Layout::centre`] is the apex every layout
//!   accepts. A direction said from the frame's origin on a layout off that
//!   origin is refused.
//! - *A bearing from among the microphones is a direction.* A cone at angle
//!   0 whose apex is among the microphones is accepted as the plane wave of
//!   its axis. A cone whose apex is away from them is refused: its places
//!   reach the microphones differently along its length.
//! - *A line's arrivals take `cos(angle)` in `f64`*, the angle as the cone
//!   states it.
//!
//! **A line in its own terms.** [`LineArray`] is an interface for a line of
//! evenly spaced microphones in the line's own terms: its spacing as a travel
//! time in frames, and a direction as the angle from its axis.
//! [`LineArray::layout`] and [`LineArray::cone`] translate both into the
//! general terms above. The line interface's conventions:
//!
//! - *The angle.* A direction is the angle from the line's axis, in radians,
//!   within `[0, pi]`. Angle zero is the direction from the first microphone
//!   towards the last: a source at angle 0 lies on the axis beyond the last
//!   microphone and its sound reaches the last microphone first. `pi / 2` is
//!   broadside.
//! - *What a line cannot tell.* A line gives the angle from its axis and
//!   nothing more: every direction on the cone at that angle, both sides of
//!   the line included, is the same to it. Its reading is a [`Cone`] about
//!   its axis.
//! - *Far field.* An angle is a direction, so its wavefront is plane:
//!   microphone `m` hears it `m * spacing * cos(angle)` frames before
//!   microphone 0.

use std::fmt;

use crate::region::{Cone, Region, RegionError, Side};
use crate::vec3::{cross, distance, dot, norm, off_line, sub, unit, widen};

/// The fewest and most microphones a [`LineArray`] or a [`Layout`] accepts.
pub(crate) const MIN_MICS: usize = 2;
pub(crate) const MAX_MICS: usize = 64;
/// The longest line accepted, first microphone to last, in frames.
const MAX_LENGTH: f32 = 1024.0;
/// The greatest travel time between two microphones of a [`Layout`], in
/// frames.
const MAX_TRAVEL: f64 = 1024.0;
/// How far from a line or a plane, as travel time in frames, a microphone may
/// lie and still be taken to be on it.
const SYMMETRY_TOLERANCE: f64 = 0.001;

/// Why a [`LineArray`] or a [`Layout`] refused its geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrayError {
    /// The count of microphones is not within 2..=64.
    MicsOutOfRange { mics: usize },
    /// The spacing, in frames of the microphones' clock, is not finite and
    /// above zero.
    SpacingOutOfRange,
    /// The line is longer than 1024 frames of the microphones' clock from its
    /// first microphone to its last.
    TooLong,
    /// The frames per metre is not finite and above zero.
    ScaleOutOfRange,
    /// A coordinate of microphone `mic` is not finite.
    PositionNotFinite { mic: usize },
    /// Microphones `first` and `second` are at one position.
    Coincident { first: usize, second: usize },
    /// Sound takes more than 1024 frames of the microphones' clock from
    /// microphone `first` to microphone `second`.
    TooFarApart { first: usize, second: usize },
    /// A line's angle is not finite or not within `[0, pi]`.
    AngleOutOfRange,
    /// A line's half width is not finite or not within `[0, pi]`.
    WidthOutOfRange,
}

impl fmt::Display for ArrayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ArrayError::MicsOutOfRange { mics } => write!(
                f,
                "{mics} microphones is not within {MIN_MICS}..={MAX_MICS}"
            ),
            ArrayError::SpacingOutOfRange => {
                write!(f, "the spacing is not finite and above zero")
            }
            ArrayError::TooLong => write!(
                f,
                "the line is longer than {MAX_LENGTH} frames from end to end"
            ),
            ArrayError::ScaleOutOfRange => {
                write!(f, "the frames per metre is not finite and above zero")
            }
            ArrayError::PositionNotFinite { mic } => {
                write!(f, "microphone {mic}'s position is not finite")
            }
            ArrayError::Coincident { first, second } => {
                write!(f, "microphones {first} and {second} are at one position")
            }
            ArrayError::TooFarApart { first, second } => write!(
                f,
                "microphones {first} and {second} are more than {MAX_TRAVEL} frames of travel apart"
            ),
            ArrayError::AngleOutOfRange => {
                write!(f, "the angle is not finite and within [0, pi]")
            }
            ArrayError::WidthOutOfRange => {
                write!(f, "the half width is not finite and within [0, pi]")
            }
        }
    }
}

impl std::error::Error for ArrayError {}

/// Why [`Layout::arrivals`] refused a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrivalError {
    /// The output holds `got` entries where the layout has `expected`
    /// microphones.
    Count { expected: usize, got: usize },
    /// A ball's centre, or a place of a ring's circle, is at microphone
    /// `mic`'s position.
    PlaceAtMicrophone { mic: usize },
    /// The region's centre is not one arrival at these microphones: its
    /// shape is not a symmetry of their positions, or it is a cone whose
    /// apex is away from them.
    NotOnePlace,
}

impl fmt::Display for ArrivalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ArrivalError::Count { expected, got } => write!(
                f,
                "{got} arrivals asked of a layout of {expected} microphones"
            ),
            ArrivalError::PlaceAtMicrophone { mic } => {
                write!(f, "the place is at microphone {mic}")
            }
            ArrivalError::NotOnePlace => write!(
                f,
                "the region stands for places this layout hears differently"
            ),
        }
    }
}

impl std::error::Error for ArrivalError {}

/// How a source's sound reaches one microphone of a [`Layout`], relative to
/// the layout's centre.
///
/// `advance` is in frames of the microphones' clock at its nominal rate,
/// taken through the layout's frames per metre; `gain` is a ratio on no
/// clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arrival {
    /// How many frames before the centre this microphone hears the source.
    pub advance: f64,
    /// Its level relative to the microphone that hears the source loudest:
    /// in (0, 1].
    pub gain: f64,
}

/// The microphones of an array, anywhere.
///
/// Positions are metres in a frame of the giver's choosing (the module
/// documentation) and are on no clock. The frames per metre is frames of the
/// microphones' clock at its nominal rate, per metre, at the speed of sound
/// its giver assumed: 46.65 for a nominal 16 kHz at 343 m/s. Every
/// microphone is on that one clock. The scale is handed and nothing reads or
/// measures a rate. A clock off its nominal rate by a fraction, or a room off
/// the assumed speed of sound by one (about 0.17 % per kelvin), moves every
/// time taken from the layout by that fraction; the remedy is a layout built
/// with another scale. A layout's scale does not change.
///
/// The caps, 64 microphones and 1024 frames of travel between any two,
/// bound every allocation a stage makes from a layout. A layout allocates at
/// construction only.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    positions: Vec<[f32; 3]>,
    frames_per_metre: f32,
    centre: [f64; 3],
}

impl Layout {
    /// Microphone `m` at `positions[m]`, in metres, with `frames_per_metre`
    /// frames of the microphones' clock at its nominal rate per metre of
    /// travel (46.65 for a nominal 16 kHz at 343 m/s). A scale that is finite
    /// and above zero is taken as stated: one handed as metres per frame, or
    /// with the rate in kilohertz, gives a layout whose times are wrong by
    /// that factor.
    ///
    /// Refuses fewer than 2 or more than 64 microphones, a scale that is not
    /// finite and above zero, a coordinate that is not finite, two
    /// microphones at one position, and two microphones more than 1024 frames
    /// of travel apart (their distance times the scale).
    pub fn new(positions: &[[f32; 3]], frames_per_metre: f32) -> Result<Layout, ArrayError> {
        let layout = Layout::checked(positions, frames_per_metre)?;
        for first in 0..positions.len() {
            for second in first + 1..positions.len() {
                if layout.travel(first, second) > MAX_TRAVEL {
                    return Err(ArrayError::TooFarApart { first, second });
                }
            }
        }
        Ok(layout)
    }

    /// Every refusal of [`Layout::new`] but the cap on travel.
    fn checked(positions: &[[f32; 3]], frames_per_metre: f32) -> Result<Layout, ArrayError> {
        let mics = positions.len();
        if !(MIN_MICS..=MAX_MICS).contains(&mics) {
            return Err(ArrayError::MicsOutOfRange { mics });
        }
        if !(frames_per_metre.is_finite() && frames_per_metre > 0.0) {
            return Err(ArrayError::ScaleOutOfRange);
        }
        if let Some(mic) = positions
            .iter()
            .position(|p| !p.iter().all(|c| c.is_finite()))
        {
            return Err(ArrayError::PositionNotFinite { mic });
        }
        for first in 0..mics {
            for second in first + 1..mics {
                if positions[first] == positions[second] {
                    return Err(ArrayError::Coincident { first, second });
                }
            }
        }
        let mut centre = [0.0f64; 3];
        for p in positions {
            for (c, &x) in centre.iter_mut().zip(p) {
                *c += f64::from(x);
            }
        }
        let centre = centre.map(|c| c / mics as f64);
        Ok(Layout {
            positions: positions.to_vec(),
            frames_per_metre,
            centre,
        })
    }

    /// The count of microphones.
    pub fn mics(&self) -> usize {
        self.positions.len()
    }

    /// Each microphone's position, in metres in the layout's frame; on no
    /// clock.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }

    /// Frames of the microphones' clock at its nominal rate per metre of
    /// travel, as handed to [`Layout::new`].
    pub fn frames_per_metre(&self) -> f32 {
        self.frames_per_metre
    }

    /// The mean of the positions, in metres; on no clock. The point a beam's
    /// output is timed at.
    pub fn centre(&self) -> [f32; 3] {
        self.centre.map(|c| c as f32)
    }

    /// The greatest distance of a microphone from the centre, in metres; on
    /// no clock.
    pub fn radius(&self) -> f32 {
        self.radius_f64() as f32
    }

    /// The time sound takes to travel [`Layout::radius`], in frames of the
    /// microphones' clock: the radius times the frames per metre, worked in
    /// `f64` and rounded up to an `f32`. No arrival's advance is greater in
    /// magnitude, so a stage sizes its filters as `reach().ceil()` frames.
    pub fn reach(&self) -> f32 {
        let reach = self.radius_f64() * f64::from(self.frames_per_metre);
        let rounded = reach as f32;
        if f64::from(rounded) < reach {
            rounded.next_up()
        } else {
            rounded
        }
    }

    /// Whether twice [`Layout::reach`] is at most a quarter of `block`
    /// frames of the microphones' clock: the bound to which every stage that
    /// works on blocks' spectra holds a layout, the same for all of them.
    pub(crate) fn fits_block(&self, block: usize) -> bool {
        2.0 * f64::from(self.reach()) <= block as f64 / 4.0
    }

    /// The time sound takes from microphone `first` to microphone `second`,
    /// in frames of the microphones' clock at its nominal rate: their
    /// distance times the frames per metre, worked in `f64`.
    ///
    /// # Panics
    ///
    /// Where `first` or `second` is not below [`Layout::mics`].
    pub fn travel(&self, first: usize, second: usize) -> f64 {
        distance(self.positions[first], self.positions[second]) * f64::from(self.frames_per_metre)
    }

    /// The unit vector along the line every microphone lies on, from
    /// microphone 0 towards the last, or `None` where they lie on no line.
    /// The microphones are on a line where each lies within 0.001 frame of
    /// travel, the tolerance [`Layout::arrivals`] holds a symmetry to, both
    /// of the line through microphones 0 and 1 and of the line through the
    /// centre along the vector returned. The second is the line a cone about
    /// it from the centre is read on, so every such cone is one place to
    /// [`Layout::arrivals`]. Worked in `f64`; on no clock.
    pub fn line(&self) -> Option<[f32; 3]> {
        let first = widen(self.positions[0]);
        let along = unit(sub(widen(self.positions[1]), first));
        if !self.on_line(first, along) {
            return None;
        }
        let last = widen(self.positions[self.mics() - 1]);
        let line = unit(sub(last, first)).map(|c| c as f32);
        self.on_line(self.centre, widen(line)).then_some(line)
    }

    /// The unit normal of the plane every microphone lies in, or `None`
    /// where they lie on one line ([`Layout::line`]) or in no plane. The
    /// normal is along `(x_1 - x_0) × (x_j - x_0)` for the lowest `j` whose
    /// microphone lies farther than 0.001 frame of travel from the line
    /// through microphones 0 and 1. The microphones are in the plane where
    /// each lies within that tolerance both of the plane through microphone
    /// 0 and of the plane through [`Layout::centre`] with the normal
    /// returned. The second is the plane a [`Mirrored`] through the centre
    /// is read on, so every such region of a cone at angle 0 is one place to
    /// [`Layout::arrivals`]. Microphones within the tolerance of the line
    /// through microphones 0 and 1 and not of the line through the centre
    /// are on no line and in no plane. Worked in `f64`; on no clock.
    ///
    /// [`Mirrored`]: crate::region::Mirrored
    pub fn plane(&self) -> Option<[f32; 3]> {
        let first = widen(self.positions[0]);
        let along = sub(widen(self.positions[1]), first);
        let unit_along = unit(along);
        let off = self
            .positions
            .iter()
            .find(|&&x| !self.within(norm(off_line(sub(widen(x), first), unit_along))))?;
        let normal = unit(cross(along, sub(widen(*off), first)));
        let held = normal.map(|c| c as f32);
        (self.in_plane(first, normal) && self.in_plane(widen(self.centre()), widen(held)))
            .then_some(held)
    }

    fn radius_f64(&self) -> f64 {
        self.positions
            .iter()
            .map(|&p| norm(sub(widen(p), self.centre)))
            .fold(0.0, f64::max)
    }

    /// Writes into `out`, per microphone, how the sound of a source in
    /// `region` reaches it relative to the centre: the advance in frames of
    /// the microphones' clock, taken through the frames per metre, and the
    /// gain. `region` is in this layout's frame, in metres. The layout reads
    /// the region's place ([`Region::place`]), the set at no extent, and
    /// nothing else of it: never its extents, nor an angle box's `up`. Two
    /// regions with equal places arrive alike to the bit.
    ///
    /// - A [`Cone`] says nothing of how far, and its source is taken as far:
    ///   a plane wave. It is accepted where its apex is among the
    ///   microphones, no farther from the centre than the farthest of them
    ///   ([`Layout::radius`]), and every direction on it at its angle reaches
    ///   the microphones alike: `scale * sin(angle) * d` within 0.001 frame
    ///   for every microphone, `d` its distance from the line through the
    ///   centre along the axis. At angle 0 that holds on any layout, so a
    ///   cone at angle 0 with its apex at [`Layout::centre`] is the direction
    ///   of its axis; at any other angle it holds on a line of microphones
    ///   along the axis. Microphone `m` at `x_m` is
    ///   `scale * cos(angle) * (x_m - centre) . axis` frames ahead, at a
    ///   gain of 1. A cone whose apex is away from the microphones is
    ///   refused: its places reach them differently along its length.
    /// - An [`AngleBox`](crate::region::AngleBox) is placed as the cone at
    ///   angle 0 about its axis from its apex, its place.
    /// - A [`Ball`] is its centre `p`, spreading spherically:
    ///   `scale * (|p - centre| - |p - x_m|)` frames ahead, at the nearest
    ///   microphone's distance over its own. Accepted on any layout.
    /// - A [`Ring`] is accepted where every microphone lies on its line,
    ///   within 0.001 frame of travel. Every place on its circle is then as
    ///   far from a microphone, `sqrt(radius^2 + t_m^2)` with `t_m` the
    ///   microphone's offset along the line from the ring's centre, and the
    ///   arrival is a point's at that distance, as for a ball.
    /// - A [`Mirrored`] is accepted where every microphone lies in its plane,
    ///   within 0.001 frame of travel, and its side is accepted; the arrival
    ///   is the side's.
    ///
    /// Worked in `f64`. No advance exceeds [`Layout::reach`] in magnitude:
    /// none can in exact arithmetic, and one that rounding carries past it is
    /// held at it.
    ///
    /// Refuses `out` of other than [`Layout::mics`] entries, a region that is
    /// not one arrival at these microphones, and a ball's centre or a ring's
    /// circle at a microphone's position, and then writes nothing. Allocates
    /// nothing.
    pub fn arrivals(&self, region: &Region, out: &mut [Arrival]) -> Result<(), ArrivalError> {
        if out.len() != self.mics() {
            return Err(ArrivalError::Count {
                expected: self.mics(),
                got: out.len(),
            });
        }
        let source = self.source(region).ok_or(ArrivalError::NotOnePlace)?;
        let scale = f64::from(self.frames_per_metre);
        let reach = f64::from(self.reach());
        let bound = |advance: f64| advance.clamp(-reach, reach);
        let c = self.centre;
        match source {
            Source::Plane { axis, cos } => {
                for (arrival, &x) in out.iter_mut().zip(&self.positions) {
                    *arrival = Arrival {
                        advance: bound(scale * cos * dot(sub(widen(x), c), axis)),
                        gain: 1.0,
                    };
                }
            }
            Source::Point(p) => {
                if let Some(mic) = self.positions.iter().position(|&x| widen(x) == p) {
                    return Err(ArrivalError::PlaceAtMicrophone { mic });
                }
                let r_c = norm(sub(p, c));
                let nearest = self
                    .positions
                    .iter()
                    .map(|&x| norm(sub(p, widen(x))))
                    .fold(f64::INFINITY, f64::min);
                // 2p - c
                let far = sub(p.map(|v| 2.0 * v), c);
                for (arrival, &x) in out.iter_mut().zip(&self.positions) {
                    let x = widen(x);
                    let r_m = norm(sub(p, x));
                    *arrival = Arrival {
                        // r_c - r_m, as (r_c² - r_m²) / (r_c + r_m), which keeps
                        // its precision for a distant place.
                        advance: bound(scale * dot(sub(x, c), sub(far, x)) / (r_c + r_m)),
                        gain: nearest / r_m,
                    };
                }
            }
            Source::Circle {
                centre,
                axis,
                radius,
            } => {
                let along = |x: [f64; 3]| dot(sub(x, centre), axis);
                let at = |t: f64| (radius * radius + t * t).sqrt();
                if let Some(mic) = self
                    .positions
                    .iter()
                    .position(|&x| at(along(widen(x))) == 0.0)
                {
                    return Err(ArrivalError::PlaceAtMicrophone { mic });
                }
                let t_c = along(c);
                let r_c = at(t_c);
                let nearest = self
                    .positions
                    .iter()
                    .map(|&x| at(along(widen(x))))
                    .fold(f64::INFINITY, f64::min);
                for (arrival, &x) in out.iter_mut().zip(&self.positions) {
                    let t_m = along(widen(x));
                    let r_m = at(t_m);
                    *arrival = Arrival {
                        // r_c - r_m, as (t_c² - t_m²) / (r_c + r_m).
                        advance: bound(scale * (t_c - t_m) * (t_c + t_m) / (r_c + r_m)),
                        gain: nearest / r_m,
                    };
                }
            }
        }
        Ok(())
    }

    /// What `region`'s place ([`Region::place`]) is to these microphones, or
    /// `None` where the place's bearings or points reach them differently.
    /// Nothing else of the region is read.
    fn source(&self, region: &Region) -> Option<Source> {
        match region.place() {
            Region::Cone(cone) => self.cone_source(&cone),
            Region::Ball(ball) => Some(Source::Point(widen(ball.centre()))),
            Region::Ring(ring) => {
                let centre = widen(ring.centre());
                let axis = widen(ring.axis());
                self.on_line(centre, axis).then_some(Source::Circle {
                    centre,
                    axis,
                    radius: f64::from(ring.radius()),
                })
            }
            Region::Mirrored(mirrored) => {
                if !self.in_plane(widen(mirrored.through()), widen(mirrored.normal())) {
                    return None;
                }
                match mirrored.side() {
                    Side::Cone(cone) => self.cone_source(&cone),
                    Side::Ball(ball) => Some(Source::Point(widen(ball.centre()))),
                    Side::AngleBox(_) => unreachable!("a place's side is no angle box"),
                }
            }
            Region::AngleBox(_) => unreachable!("a place is no angle box"),
        }
    }

    /// The plane wave of bearings at `cone`'s angle from its axis seen from
    /// its apex, where they reach the microphones alike.
    fn cone_source(&self, cone: &Cone) -> Option<Source> {
        let apex = widen(cone.apex());
        if !self.within(norm(sub(apex, self.centre)) - self.radius_f64()) {
            return None;
        }
        let axis = widen(cone.axis());
        let angle = f64::from(cone.angle());
        let sin = angle.sin();
        let alike = self
            .positions
            .iter()
            .all(|&x| self.within(sin.abs() * norm(off_line(sub(widen(x), self.centre), axis))));
        alike.then_some(Source::Plane {
            axis,
            cos: angle.cos(),
        })
    }

    /// Whether every microphone lies on the line through `through` along the
    /// unit vector `along`, within the tolerance.
    fn on_line(&self, through: [f64; 3], along: [f64; 3]) -> bool {
        self.positions
            .iter()
            .all(|&x| self.within(norm(off_line(sub(widen(x), through), along))))
    }

    /// Whether every microphone lies in the plane through `through` with the
    /// unit normal `normal`, within the tolerance.
    fn in_plane(&self, through: [f64; 3], normal: [f64; 3]) -> bool {
        self.positions
            .iter()
            .all(|&x| self.within(dot(sub(widen(x), through), normal).abs()))
    }

    /// Whether `metres` of travel is within [`SYMMETRY_TOLERANCE`] frames.
    fn within(&self, metres: f64) -> bool {
        metres * f64::from(self.frames_per_metre) <= SYMMETRY_TOLERANCE
    }
}

/// What a region accepted by [`Layout::arrivals`] is to the microphones.
enum Source {
    /// A plane wave along the unit vector `axis`, scaled by `cos`.
    Plane { axis: [f64; 3], cos: f64 },
    /// A point, in metres.
    Point([f64; 3]),
    /// The circle of `radius` metres about the line through `centre` along
    /// the unit vector `axis`, every microphone on that line.
    Circle {
        centre: [f64; 3],
        axis: [f64; 3],
        radius: f64,
    },
}

/// Microphones evenly spaced on a line.
///
/// `spacing` is the time sound takes from one microphone to the next along
/// the line, in frames of the microphones' clock, computed at that clock's
/// nominal rate: 33 mm at a nominal 16 kHz is 1.54. The caps on the count and
/// on the line's length bound every allocation the crate makes from an array.
///
/// A stage built from an array assumes every microphone channel is on that
/// one clock and that the clock runs at its nominal rate to within what the
/// geometry tolerates: a clock 100 parts per million off moves the figure by
/// that fraction. The spacing is a property of the array and the nominal rate
/// and is not re-derived from a measured rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineArray {
    mics: usize,
    spacing: f32,
}

impl LineArray {
    /// `mics` microphones `spacing` frames apart. Refuses fewer than 2 or
    /// more than 64 microphones, a spacing that is not finite and above
    /// zero, and a line longer than 1024 frames end to end.
    pub fn new(mics: usize, spacing: f32) -> Result<LineArray, ArrayError> {
        if !(MIN_MICS..=MAX_MICS).contains(&mics) {
            return Err(ArrayError::MicsOutOfRange { mics });
        }
        if !(spacing.is_finite() && spacing > 0.0) {
            return Err(ArrayError::SpacingOutOfRange);
        }
        if f64::from(spacing) * (mics - 1) as f64 > f64::from(MAX_LENGTH) {
            return Err(ArrayError::TooLong);
        }
        Ok(LineArray { mics, spacing })
    }

    /// The count of microphones.
    pub fn mics(&self) -> usize {
        self.mics
    }

    /// The time from one microphone to the next, in frames of the
    /// microphones' clock at its nominal rate.
    pub fn spacing(&self) -> f32 {
        self.spacing
    }

    /// The line in the general terms: microphone `m` at
    /// `((m - (M - 1) / 2) * spacing / frames_per_metre, 0, 0)`, in metres, in
    /// a layout of that scale. The line's frame has its origin at the line's
    /// centre and `x` along the axis from the first microphone towards the
    /// last, so angle 0 is `+x`.
    ///
    /// The line knows its spacing as a travel time and holds no scale; its
    /// length in metres is that time over the scale handed here. The spacing
    /// and the scale are two statements of one clock and one speed of sound,
    /// and the caller keeps them so. Every time taken from the layout is the
    /// line's own whatever the scale, since the scale divides the positions
    /// and multiplies them back: a scale that disagrees with the spacing
    /// harms no beam, and leaves the positions wrong as metres by the
    /// disagreement. The positions are in metres and on no clock; the scale
    /// is frames of the microphones' clock at its nominal rate per metre.
    ///
    /// Refuses a scale that is not finite and above zero, and one so far from
    /// any real scale that the positions it gives are not finite or not
    /// distinct in `f32`.
    pub fn layout(&self, frames_per_metre: f32) -> Result<Layout, ArrayError> {
        if !(frames_per_metre.is_finite() && frames_per_metre > 0.0) {
            return Err(ArrayError::ScaleOutOfRange);
        }
        let middle = (self.mics - 1) as f64 / 2.0;
        let step = f64::from(self.spacing) / f64::from(frames_per_metre);
        let positions: Vec<[f32; 3]> = (0..self.mics)
            .map(|m| [((m as f64 - middle) * step) as f32, 0.0, 0.0])
            .collect();
        // The line's own cap holds its travel times, which rounding the
        // positions to f32 may put a hair over the layout's.
        Layout::checked(&positions, frames_per_metre)
    }

    /// The line's reading in the general terms: the [`Cone`] at `angle`
    /// about the `x` axis of the frame of [`LineArray::layout`], its apex at
    /// that frame's origin, the line's centre, with `half_width`, both in
    /// radians. A cone holds no length and is on no clock, so no scale is
    /// taken. Refuses an angle that is not finite or not within `[0, pi]`
    /// ([`ArrayError::AngleOutOfRange`]) and a half width that is not
    /// ([`ArrayError::WidthOutOfRange`]).
    pub fn cone(&self, angle: f32, half_width: f32) -> Result<Cone, ArrayError> {
        Cone::new([0.0; 3], [1.0, 0.0, 0.0], angle, half_width).map_err(|error| match error {
            RegionError::AngleOutOfRange => ArrayError::AngleOutOfRange,
            RegionError::WidthOutOfRange => ArrayError::WidthOutOfRange,
            RegionError::NotFinite
            | RegionError::ZeroVector
            | RegionError::ConfidenceOutOfRange
            | RegionError::ExtentsOfAnotherShape => {
                unreachable!(
                    "the origin and the x axis are accepted and a cone has no confidence nor floor"
                )
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_array_keeps_its_geometry() {
        let array = LineArray::new(4, 1.54).unwrap();
        assert_eq!(array.mics(), 4);
        assert_eq!(array.spacing(), 1.54);
        assert!(LineArray::new(2, 1024.0).is_ok());
        assert!(LineArray::new(64, 16.0).is_ok());
    }

    #[test]
    fn a_count_out_of_range_is_refused() {
        for mics in [0, 1, 65, usize::MAX] {
            assert_eq!(
                LineArray::new(mics, 1.0).err(),
                Some(ArrayError::MicsOutOfRange { mics }),
                "{mics} microphones"
            );
        }
    }

    #[test]
    fn a_spacing_out_of_range_is_refused() {
        for spacing in [0.0, -0.0, -1.54, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                LineArray::new(4, spacing).err(),
                Some(ArrayError::SpacingOutOfRange),
                "spacing {spacing}"
            );
        }
    }

    #[test]
    fn a_line_too_long_is_refused() {
        for (mics, spacing) in [(2, 1024.01), (64, 16.3), (4, 400.0), (2, f32::MAX)] {
            assert_eq!(
                LineArray::new(mics, spacing).err(),
                Some(ArrayError::TooLong),
                "{mics} microphones {spacing} apart"
            );
        }
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use crate::region::{AngleBox, Ball, Mirrored, Ring};

    /// Frames per metre at a nominal 16 kHz and 343 m/s.
    const K: f32 = 16000.0 / 343.0;
    const FAR: Arrival = Arrival {
        advance: f64::NAN,
        gain: f64::NAN,
    };

    fn square() -> Layout {
        let a = 0.026;
        Layout::new(&[[a, a, 0.0], [-a, a, 0.0], [-a, -a, 0.0], [a, -a, 0.0]], K).unwrap()
    }

    fn tetrahedron() -> Layout {
        let a = 0.02;
        Layout::new(&[[a, a, a], [a, -a, -a], [-a, a, -a], [-a, -a, a]], K).unwrap()
    }

    fn line() -> Layout {
        LineArray::new(4, 1.54).unwrap().layout(K).unwrap()
    }

    fn arrivals(layout: &Layout, region: &Region) -> Vec<Arrival> {
        let mut out = vec![FAR; layout.mics()];
        layout.arrivals(region, &mut out).unwrap();
        out
    }

    /// The direction `towards` as a cone at angle 0 from `layout`'s centre.
    fn direction(layout: &Layout, towards: [f32; 3]) -> Region {
        Cone::new(layout.centre(), towards, 0.0, 0.0)
            .unwrap()
            .into()
    }

    fn place(at: [f32; 3]) -> Region {
        Ball::new(at, 0.0).unwrap().into()
    }

    fn assert_close(a: &[Arrival], b: &[Arrival], within: f64) {
        assert_eq!(a.len(), b.len());
        for (m, (a, b)) in a.iter().zip(b).enumerate() {
            assert!(
                (a.advance - b.advance).abs() <= within && (a.gain - b.gain).abs() <= within,
                "microphone {m}: {a:?} against {b:?}"
            );
        }
    }

    /// The plane wave along `axis` (a unit vector) scaled by `cos`, worked
    /// by hand.
    fn plane_wave(layout: &Layout, axis: [f32; 3], cos: f64) -> Vec<Arrival> {
        let c = layout.centre();
        layout
            .positions()
            .iter()
            .map(|x| Arrival {
                advance: f64::from(K)
                    * cos
                    * (0..3)
                        .map(|i| f64::from(x[i] - c[i]) * f64::from(axis[i]))
                        .sum::<f64>(),
                gain: 1.0,
            })
            .collect()
    }

    #[test]
    fn a_layout_keeps_its_positions_and_scale() {
        let positions = [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.6, 0.0]];
        let layout = Layout::new(&positions, K).unwrap();
        assert_eq!(layout.mics(), 3);
        assert_eq!(layout.positions(), &positions);
        assert_eq!(layout.frames_per_metre(), K);
        assert_eq!(layout.centre(), [0.1, 0.2, 0.0]);
        // The farthest microphone from (0.1, 0.2, 0) is (0, 0.6, 0).
        let radius = (0.1f64 * 0.1 + 0.4 * 0.4).sqrt();
        assert!((f64::from(layout.radius()) - radius).abs() < 1e-7);
        assert!((f64::from(layout.reach()) - radius * f64::from(K)).abs() < 1e-5);
    }

    #[test]
    fn a_count_out_of_range_is_refused() {
        for mics in [0, 1, 65] {
            let positions: Vec<[f32; 3]> = (0..mics).map(|m| [m as f32 * 0.01, 0.0, 0.0]).collect();
            assert_eq!(
                Layout::new(&positions, K),
                Err(ArrayError::MicsOutOfRange { mics })
            );
        }
    }

    #[test]
    fn a_scale_out_of_range_is_refused() {
        let positions = [[0.0; 3], [0.1, 0.0, 0.0]];
        for scale in [0.0, -0.0, -K, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                Layout::new(&positions, scale),
                Err(ArrayError::ScaleOutOfRange),
                "{scale}"
            );
        }
    }

    #[test]
    fn a_position_not_finite_is_refused() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                Layout::new(&[[0.0; 3], [0.1, 0.0, 0.0], [0.0, bad, 0.0]], K),
                Err(ArrayError::PositionNotFinite { mic: 2 }),
                "{bad}"
            );
        }
    }

    #[test]
    fn microphones_at_one_position_are_refused() {
        assert_eq!(
            Layout::new(
                &[[0.0; 3], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.1, 0.0, 0.0]],
                K
            ),
            Err(ArrayError::Coincident {
                first: 1,
                second: 3
            })
        );
    }

    #[test]
    fn the_cap_on_travel_is_in_frames() {
        let positions = [[0.0; 3], [0.1, 0.0, 0.0], [25.0, 0.0, 0.0]];
        assert_eq!(
            Layout::new(&positions, K),
            Err(ArrayError::TooFarApart {
                first: 0,
                second: 2
            })
        );
        assert!(Layout::new(&positions, 8000.0 / 343.0).is_ok());
    }

    #[test]
    fn a_direction_arrives_as_a_plane_wave() {
        for layout in [square(), tetrahedron(), line()] {
            let region = direction(&layout, [0.3, -0.5, 0.8]);
            let Region::Cone(cone) = region else {
                unreachable!()
            };
            assert_close(
                &arrivals(&layout, &region),
                &plane_wave(&layout, cone.axis(), 1.0),
                1e-6,
            );
        }
    }

    #[test]
    fn a_place_arrives_as_worked_by_hand() {
        // Microphones at x = -0.1 and x = 0.1, centre at the origin, a place
        // at (0.1, 1, 0): 1.01^0.5 m from the centre, 1.04^0.5 m from
        // microphone 0 and 1 m from microphone 1.
        let layout = Layout::new(&[[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0]], K).unwrap();
        let out = arrivals(&layout, &place([0.1, 1.0, 0.0]));
        let k = f64::from(K);
        let (r_c, r_0, r_1) = (1.01f64.sqrt(), 1.04f64.sqrt(), 1.0);
        let expected = [
            Arrival {
                advance: k * (r_c - r_0),
                gain: r_1 / r_0,
            },
            Arrival {
                advance: k * (r_c - r_1),
                gain: 1.0,
            },
        ];
        // f32 positions put 0.1 off by up to 1.5e-9 m.
        assert_close(&out, &expected, 1e-6);
    }

    #[test]
    fn a_distant_place_arrives_as_its_direction() {
        for layout in [square(), tetrahedron(), line()] {
            let u = [0.48f32, -0.6, 0.64];
            let towards = arrivals(&layout, &direction(&layout, u));
            for (range, within) in [(1e4f32, 1e-3), (1e30, 1e-3)] {
                let out = arrivals(&layout, &place(u.map(|c| c * range)));
                assert!(
                    out.iter()
                        .all(|a| a.advance.is_finite() && a.gain.is_finite()),
                    "{out:?}"
                );
                assert_close(&out, &towards, within);
            }
        }
    }

    #[test]
    fn the_scale_turns_metres_into_frames() {
        let base = [[0.02, 0.01, 0.0], [-0.03, 0.02, 0.01], [0.0, -0.04, 0.02]];
        let layout = Layout::new(&base, K).unwrap();
        let tripled = Layout::new(&base.map(|p| p.map(|c| c * 3.0)), K / 3.0).unwrap();
        let doubled = Layout::new(&base, 2.0 * K).unwrap();
        let towards = [1.0, 2.0, -0.5];
        let at = [0.4f32, -0.7, 0.3];
        assert_close(
            &arrivals(&layout, &direction(&layout, towards)),
            &arrivals(&tripled, &direction(&tripled, towards)),
            1e-4,
        );
        assert_close(
            &arrivals(&layout, &place(at)),
            &arrivals(&tripled, &place(at.map(|c| c * 3.0))),
            1e-4,
        );
        for region in [direction(&layout, towards), place(at)] {
            let once = arrivals(&layout, &region);
            let twice = arrivals(&doubled, &region);
            for (a, b) in once.iter().zip(&twice) {
                assert!((2.0 * a.advance - b.advance).abs() < 1e-6, "{a:?} {b:?}");
                assert_eq!(a.gain, b.gain);
            }
        }
    }

    #[test]
    fn no_advance_exceeds_the_reach() {
        let layout = tetrahedron();
        let reach = f64::from(layout.reach());
        for region in [
            direction(&layout, [1.0, 1.0, 1.0]),
            place([0.05, 0.03, -0.01]),
            place([0.0; 3]),
        ] {
            for a in arrivals(&layout, &region) {
                assert!(a.advance.abs() <= reach, "{a:?} beyond {reach}");
                assert!(a.gain > 0.0 && a.gain <= 1.0, "{a:?}");
            }
        }
    }

    /// Lines whose reach in `f64` falls just above an `f32`, such as two
    /// microphones 2 frames apart, where rounding to nearest would leave the
    /// end microphones' advances past it.
    #[test]
    fn no_line_along_its_axis_advances_past_the_reach() {
        let two = LineArray::new(2, 2.0).unwrap();
        let layout = two.layout(K).unwrap();
        assert!(layout.reach() > 1.0, "{}", layout.reach());
        for mics in 2..=8 {
            for tenths in 1..400 {
                let line = LineArray::new(mics, tenths as f32 / 10.0).unwrap();
                let layout = line.layout(K).unwrap();
                let reach = f64::from(layout.reach());
                for angle in [0.0, std::f32::consts::PI] {
                    for a in arrivals(&layout, &line.cone(angle, 0.0).unwrap().into()) {
                        assert!(
                            a.advance.abs() <= reach,
                            "{mics} at {tenths}/10, angle {angle}: {a:?} beyond {reach}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_refused_region_writes_nothing() {
        let layout = square();
        let towards = direction(&layout, [1.0, 0.0, 0.0]);
        for len in [3, 5] {
            let mut out = vec![FAR; len];
            assert_eq!(
                layout.arrivals(&towards, &mut out),
                Err(ArrivalError::Count {
                    expected: 4,
                    got: len
                })
            );
            assert!(out.iter().all(|a| a.advance.is_nan() && a.gain.is_nan()));
        }
        let mut out = vec![FAR; 4];
        assert_eq!(
            layout.arrivals(&place(layout.positions()[2]), &mut out),
            Err(ArrivalError::PlaceAtMicrophone { mic: 2 })
        );
        assert!(out.iter().all(|a| a.advance.is_nan() && a.gain.is_nan()));
        let from_away: Region = Cone::new([1.0, 1.0, 0.0], [1.0, 1.0, 0.0], 0.0, 0.0)
            .unwrap()
            .into();
        assert_eq!(
            layout.arrivals(&from_away, &mut out),
            Err(ArrivalError::NotOnePlace)
        );
        assert!(out.iter().all(|a| a.advance.is_nan() && a.gain.is_nan()));
    }

    #[test]
    fn a_line_translates_into_a_layout() {
        for scale in [K, 1.0] {
            let array = LineArray::new(4, 1.54).unwrap();
            let layout = array.layout(scale).unwrap();
            assert_eq!(layout.frames_per_metre(), scale);
            for (m, x) in layout.positions().iter().enumerate() {
                let expected = (m as f64 - 1.5) * 1.54 / f64::from(scale);
                assert!((f64::from(x[0]) - expected).abs() <= expected.abs() * 1e-6);
                assert_eq!((x[1], x[2]), (0.0, 0.0));
            }
            for angle in [
                0.0f32,
                0.3,
                0.84,
                std::f32::consts::FRAC_PI_2,
                2.4,
                std::f32::consts::PI,
            ] {
                let out = arrivals(&layout, &array.cone(angle, 0.0).unwrap().into());
                for (m, a) in out.iter().enumerate() {
                    let expected = (m as f64 - 1.5) * 1.54 * f64::from(angle).cos();
                    assert!(
                        (a.advance - expected).abs() < 1e-4,
                        "scale {scale} angle {angle} microphone {m}: {a:?} against {expected}"
                    );
                    assert_eq!(a.gain, 1.0);
                }
            }
        }
        assert!(LineArray::new(2, 1024.0).unwrap().layout(K).is_ok());
        assert!(LineArray::new(64, 16.0).unwrap().layout(K).is_ok());
    }

    #[test]
    fn a_line_states_its_cone() {
        let array = LineArray::new(4, 1.54).unwrap();
        let cone = array.cone(0.9, 0.2).unwrap();
        assert_eq!(cone.apex(), [0.0; 3]);
        assert_eq!(cone.axis(), [1.0, 0.0, 0.0]);
        assert_eq!(cone.angle(), 0.9);
        assert_eq!((cone.toward_axis(), cone.from_axis()), (0.2, 0.2));
        for half_width in [0.0, std::f32::consts::PI] {
            assert!(array.cone(0.0, half_width).is_ok(), "{half_width}");
        }
    }

    #[test]
    fn a_line_refuses_a_bad_scale_angle_or_width() {
        let array = LineArray::new(4, 1.54).unwrap();
        for scale in [0.0, -0.0, -K, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                array.layout(scale),
                Err(ArrayError::ScaleOutOfRange),
                "{scale}"
            );
        }
        for bad in [
            -0.01,
            std::f32::consts::PI + 0.01,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert_eq!(
                array.cone(bad, 0.0),
                Err(ArrayError::AngleOutOfRange),
                "{bad}"
            );
            assert_eq!(
                array.cone(1.0, bad),
                Err(ArrayError::WidthOutOfRange),
                "{bad}"
            );
        }
    }

    #[test]
    fn a_line_hears_any_turn_about_its_axis_alike() {
        let array = LineArray::new(4, 1.54).unwrap();
        let layout = array.layout(K).unwrap();
        let angle = 0.9f32;
        let stated = arrivals(&layout, &array.cone(angle, 0.0).unwrap().into());
        for turn in [0.0f32, 0.7, 2.0, 4.0] {
            let (c, s) = (angle.cos(), angle.sin());
            let turned = direction(&layout, [c, s * turn.cos(), s * turn.sin()]);
            assert_close(&arrivals(&layout, &turned), &stated, 1e-5);
        }
    }

    #[test]
    fn a_cone_off_angle_zero_is_one_place_to_a_line_along_its_axis_only() {
        let array = LineArray::new(4, 1.54).unwrap();
        let reading: Region = array.cone(0.9, 0.0).unwrap().into();
        let mut out = vec![FAR; 4];
        assert_eq!(
            square().arrivals(&reading, &mut out),
            Err(ArrivalError::NotOnePlace)
        );
        let across = Layout::new(
            &array
                .layout(K)
                .unwrap()
                .positions()
                .iter()
                .map(|x| [0.0, x[0], 0.0])
                .collect::<Vec<_>>(),
            K,
        )
        .unwrap();
        assert_eq!(
            across.arrivals(&reading, &mut out),
            Err(ArrivalError::NotOnePlace)
        );
        // A line along a slanted axis, off the frame's origin, hears a cone
        // about its own axis from its centre.
        let axis = [0.6f32, 0.0, 0.8];
        let slanted = Layout::new(
            &(0..4)
                .map(|m| {
                    let t = (m as f32 - 1.5) * 0.033;
                    [1.0 + t * axis[0], 2.0, -0.5 + t * axis[2]]
                })
                .collect::<Vec<_>>(),
            K,
        )
        .unwrap();
        let about: Region = Cone::new(slanted.centre(), axis, 1.1, 0.0).unwrap().into();
        let Region::Cone(cone) = about else {
            unreachable!()
        };
        assert_close(
            &arrivals(&slanted, &about),
            &plane_wave(&slanted, cone.axis(), 1.1f64.cos()),
            1e-5,
        );
    }

    #[test]
    fn a_cone_needs_its_apex_among_the_microphones() {
        for layout in [line(), square(), tetrahedron()] {
            let mut out = vec![FAR; layout.mics()];
            let towards = [0.3f32, 0.2, -0.9];
            // An apex at a microphone is among them, and the arrival is the
            // plane wave of the axis whatever the apex.
            let at_mic: Region = Cone::new(layout.positions()[1], towards, 0.0, 0.0)
                .unwrap()
                .into();
            assert_close(
                &arrivals(&layout, &at_mic),
                &arrivals(&layout, &direction(&layout, towards)),
                1e-12,
            );
            let c = layout.centre();
            let beyond = 1.5 * layout.radius();
            let away: Region = Cone::new([c[0], c[1], c[2] + beyond], towards, 0.0, 0.0)
                .unwrap()
                .into();
            assert_eq!(
                layout.arrivals(&away, &mut out),
                Err(ArrivalError::NotOnePlace)
            );
        }
    }

    #[test]
    fn a_layout_off_its_origin_takes_a_direction_from_its_centre() {
        let a = 0.026;
        let off = Layout::new(
            &[[a, a, 0.0], [-a, a, 0.0], [-a, -a, 0.0], [a, -a, 0.0]]
                .map(|p| [p[0] + 1.0, p[1] + 2.0, p[2]]),
            K,
        )
        .unwrap();
        let towards = [0.3f32, -0.5, 0.8];
        let from_centre = direction(&off, towards);
        let Region::Cone(cone) = from_centre else {
            unreachable!()
        };
        assert_close(
            &arrivals(&off, &from_centre),
            &plane_wave(&off, cone.axis(), 1.0),
            1e-6,
        );
        let from_origin: Region = Cone::new([0.0; 3], towards, 0.0, 0.0).unwrap().into();
        let mut out = vec![FAR; 4];
        assert_eq!(
            off.arrivals(&from_origin, &mut out),
            Err(ArrivalError::NotOnePlace)
        );
    }

    #[test]
    fn a_ring_on_a_line_arrives_as_a_point_of_its_circle() {
        let layout = line();
        let at = [0.3f32, 0.4, 0.0];
        let ring: Region = Ring::about(at, [0.0; 3], [1.0, 0.0, 0.0], 0.0)
            .unwrap()
            .into();
        assert_close(
            &arrivals(&layout, &ring),
            &arrivals(&layout, &place(at)),
            1e-9,
        );
        let mut out = vec![FAR; 4];
        assert_eq!(
            square().arrivals(&ring, &mut out),
            Err(ArrivalError::NotOnePlace)
        );
        let through_mic: Region =
            Ring::about(layout.positions()[2], [0.0; 3], [1.0, 0.0, 0.0], 0.0)
                .unwrap()
                .into();
        assert_eq!(
            layout.arrivals(&through_mic, &mut out),
            Err(ArrivalError::PlaceAtMicrophone { mic: 2 })
        );
        assert!(out.iter().all(|a| a.advance.is_nan() && a.gain.is_nan()));
    }

    #[test]
    fn a_ring_is_refused_where_it_is_not_a_symmetry() {
        let ring: Region = Ring::about([0.5, 0.3, 0.2], [0.1, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0)
            .unwrap()
            .into();
        let across = Layout::new(
            &line()
                .positions()
                .iter()
                .map(|x| [0.0, x[0], 0.0])
                .collect::<Vec<_>>(),
            K,
        )
        .unwrap();
        let mut out = vec![FAR; 4];
        assert!(line().arrivals(&ring, &mut out).is_ok());
        assert_eq!(
            across.arrivals(&ring, &mut out),
            Err(ArrivalError::NotOnePlace)
        );
        assert_eq!(
            square().arrivals(&ring, &mut out),
            Err(ArrivalError::NotOnePlace)
        );
    }

    #[test]
    fn a_mirror_image_is_one_place_to_a_planar_layout_only() {
        let mut out = vec![FAR; 4];
        let cone = Cone::new([0.0; 3], [0.3, 0.4, 0.5], 0.0, 0.0).unwrap();
        let ball = Ball::new([0.3, 0.4, 0.5], 0.0).unwrap();
        let mirrored_cone: Region = Mirrored::new(cone.into(), [0.0; 3], [0.0, 0.0, 1.0])
            .unwrap()
            .into();
        let mirrored_ball: Region = Mirrored::new(ball.into(), [0.0; 3], [0.0, 0.0, -1.0])
            .unwrap()
            .into();
        let image = |z: f32| direction(&square(), [0.3, 0.4, z]);
        assert_close(
            &arrivals(&square(), &image(0.5)),
            &arrivals(&square(), &image(-0.5)),
            1e-9,
        );
        assert_eq!(
            arrivals(&square(), &mirrored_cone),
            arrivals(&square(), &cone.into())
        );
        assert_eq!(
            arrivals(&square(), &mirrored_ball),
            arrivals(&square(), &ball.into())
        );
        for region in [mirrored_cone, mirrored_ball] {
            assert_eq!(
                tetrahedron().arrivals(&region, &mut out),
                Err(ArrivalError::NotOnePlace)
            );
        }
        // The plane is the one stated: the square's plane moved off it is no
        // symmetry.
        let off: Region = Mirrored::new(ball.into(), [0.0, 0.0, 0.01], [0.0, 0.0, 1.0])
            .unwrap()
            .into();
        assert_eq!(
            square().arrivals(&off, &mut out),
            Err(ArrivalError::NotOnePlace)
        );
        // A side the layout refuses is refused in the mirror too.
        let off_angle = Cone::new([0.0; 3], [1.0, 0.0, 0.0], 0.9, 0.0).unwrap();
        let refused: Region = Mirrored::new(off_angle.into(), [0.0; 3], [0.0, 0.0, 1.0])
            .unwrap()
            .into();
        assert_eq!(
            square().arrivals(&refused, &mut out),
            Err(ArrivalError::NotOnePlace)
        );
    }

    #[test]
    fn the_symmetry_tolerance_is_in_frames() {
        let line_with_offset = |frames: f32, scale: f32| {
            let mut positions: Vec<[f32; 3]> = (0..4)
                .map(|m| [(m as f32 - 1.5) * 0.033, 0.0, 0.0])
                .collect();
            positions[0][1] = frames / K;
            Layout::new(&positions, scale).unwrap()
        };
        let ring: Region = Ring::about([0.5, 0.5, 0.0], [0.0; 3], [1.0, 0.0, 0.0], 0.0)
            .unwrap()
            .into();
        let mut out = vec![FAR; 4];
        assert!(
            line_with_offset(0.0005, K)
                .arrivals(&ring, &mut out)
                .is_ok()
        );
        assert_eq!(
            line_with_offset(0.002, K).arrivals(&ring, &mut out),
            Err(ArrivalError::NotOnePlace)
        );
        assert_eq!(
            line_with_offset(0.0005, 10.0 * K).arrivals(&ring, &mut out),
            Err(ArrivalError::NotOnePlace)
        );
    }

    #[test]
    fn a_width_is_never_read() {
        let array = LineArray::new(4, 1.54).unwrap();
        let line = array.layout(K).unwrap();
        let narrow_ball = Ball::new([0.3, 0.4, 0.5], 0.0).unwrap();
        let wide_ball = Ball::new([0.3, 0.4, 0.5], 0.7).unwrap();
        let narrow_cone = Cone::new([0.0; 3], [0.3, 0.4, 0.5], 0.0, 0.0).unwrap();
        let wide_cone = Cone::new([0.0; 3], [0.3, 0.4, 0.5], 0.0, 1.2).unwrap();
        let flat = [0.3, 0.4, 0.0];
        let angle_box = |up, extents: [f32; 4]| {
            let [a, b, t, f] = extents;
            AngleBox::new([0.0; 3], flat, up, a, b, t, f).unwrap()
        };
        let narrow_box = angle_box([0.0, 0.0, 1.0], [0.0; 4]);
        let wide_box = angle_box([1.0, -1.0, 2.0], [1.0, 0.2, 0.7, 1.5]);
        let pairs: [(Layout, Region, Region); 8] = [
            (
                line.clone(),
                array.cone(0.9, 0.0).unwrap().into(),
                array.cone(0.9, 0.4).unwrap().into(),
            ),
            (
                line.clone(),
                array.cone(0.9, 0.0).unwrap().into(),
                Cone::sided([0.0; 3], [1.0, 0.0, 0.0], 0.9, 0.1, 0.6)
                    .unwrap()
                    .into(),
            ),
            (
                square(),
                Cone::new([0.0; 3], flat, 0.0, 0.0).unwrap().into(),
                wide_box.into(),
            ),
            (
                square(),
                Mirrored::new(narrow_box.into(), [0.0; 3], [0.0, 0.0, 1.0])
                    .unwrap()
                    .into(),
                Mirrored::new(wide_box.into(), [0.0; 3], [0.0, 0.0, 1.0])
                    .unwrap()
                    .into(),
            ),
            (square(), narrow_ball.into(), wide_ball.into()),
            (
                line.clone(),
                Ring::about([0.3, 0.4, 0.0], [0.0; 3], [1.0, 0.0, 0.0], 0.0)
                    .unwrap()
                    .into(),
                Ring::about([0.3, 0.4, 0.0], [0.0; 3], [1.0, 0.0, 0.0], 0.2)
                    .unwrap()
                    .into(),
            ),
            (
                square(),
                Mirrored::new(narrow_cone.into(), [0.0; 3], [0.0, 0.0, 1.0])
                    .unwrap()
                    .into(),
                Mirrored::new(wide_cone.into(), [0.0; 3], [0.0, 0.0, 1.0])
                    .unwrap()
                    .into(),
            ),
            (
                square(),
                Mirrored::new(narrow_ball.into(), [0.0; 3], [0.0, 0.0, 1.0])
                    .unwrap()
                    .into(),
                Mirrored::new(wide_ball.into(), [0.0; 3], [0.0, 0.0, 1.0])
                    .unwrap()
                    .into(),
            ),
        ];
        for (layout, narrow, wide) in pairs {
            // Each region arrives as its place does.
            let place = arrivals(&layout, &wide.place());
            let narrow = arrivals(&layout, &narrow);
            let wide = arrivals(&layout, &wide);
            for ((a, b), c) in narrow.iter().zip(&wide).zip(&place) {
                assert_eq!(a.advance.to_bits(), b.advance.to_bits(), "{a:?} {b:?}");
                assert_eq!(a.gain.to_bits(), b.gain.to_bits(), "{a:?} {b:?}");
                assert_eq!(b.advance.to_bits(), c.advance.to_bits(), "{b:?} {c:?}");
                assert_eq!(b.gain.to_bits(), c.gain.to_bits(), "{b:?} {c:?}");
            }
        }
    }

    #[test]
    fn a_cone_from_away_is_refused_by_every_layout() {
        let from_away: Region = Cone::new([0.0, 0.0, 0.3], [1.0, 2.0, 0.2], 0.0, 0.0)
            .unwrap()
            .into();
        for layout in [line(), square(), tetrahedron()] {
            let mut out = vec![FAR; layout.mics()];
            assert_eq!(
                layout.arrivals(&from_away, &mut out),
                Err(ArrivalError::NotOnePlace)
            );
        }
    }

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < 1e-6)
    }

    #[test]
    fn a_layout_says_whether_it_is_a_line_or_a_plane() {
        assert_eq!(line().line(), Some([1.0, 0.0, 0.0]));
        assert_eq!(line().plane(), None);
        // An uneven line along a slant, read from microphone 0 to the last.
        let slant = [0.3, -0.4, 0.5].map(|c: f32| c / 0.5f32.sqrt());
        let uneven = Layout::new(
            &[0.0, 0.01, 0.025, 0.06].map(|t| slant.map(|c| 0.1 + t * c)),
            K,
        )
        .unwrap();
        assert!(close(uneven.line().unwrap(), slant), "{:?}", uneven.line());
        let backwards = Layout::new(&[[0.05, 0.0, 0.0], [0.0, 0.0, 0.0]], K).unwrap();
        assert_eq!(backwards.line(), Some([-1.0, 0.0, 0.0]));

        // The square's normal is along (x_1 - x_0) × (x_2 - x_0).
        assert_eq!(square().line(), None);
        assert!(close(square().plane().unwrap(), [0.0, 0.0, 1.0]));
        let turned = Layout::new(
            &[
                [0.026, 0.026, 0.0],
                [0.026, -0.026, 0.0],
                [-0.026, -0.026, 0.0],
                [-0.026, 0.026, 0.0],
            ],
            K,
        )
        .unwrap();
        assert!(close(turned.plane().unwrap(), [0.0, 0.0, -1.0]));
        // Microphone 2 on the line through 0 and 1 is passed over.
        let on_first_line = Layout::new(
            &[
                [0.0, 0.0, 0.0],
                [0.02, 0.0, 0.0],
                [0.05, 0.0, 0.0],
                [0.0, 0.0, 0.03],
            ],
            K,
        )
        .unwrap();
        assert!(close(on_first_line.plane().unwrap(), [0.0, -1.0, 0.0]));
        assert_eq!(tetrahedron().line(), None);
        assert_eq!(tetrahedron().plane(), None);

        // Within the tolerance a microphone is on the line or the plane, and
        // beyond it is not.
        let within = 0.0009 / f64::from(K);
        let beyond = 0.0011 / f64::from(K);
        let bent = |off: f64| {
            Layout::new(&[[0.0; 3], [0.02, 0.0, 0.0], [0.04, off as f32, 0.0]], K).unwrap()
        };
        assert!(bent(within).line().is_some());
        assert!(bent(beyond).line().is_none());
        assert!(bent(beyond).plane().is_some());
        let lifted = |off: f64| {
            Layout::new(
                &[
                    [0.0; 3],
                    [0.02, 0.0, 0.0],
                    [0.0, 0.02, 0.0],
                    [0.02, 0.02, off as f32],
                ],
                K,
            )
            .unwrap()
        };
        assert!(lifted(within).plane().is_some());
        assert!(lifted(beyond).plane().is_none());
    }

    #[test]
    fn a_line_or_a_plane_is_one_its_places_through_the_centre_are_read_on() {
        // Within the tolerance of the plane through microphone 0, and beyond
        // it of the plane through the centre with the same normal.
        let z = (0.00095 / f64::from(K)) as f32;
        let tilted = Layout::new(
            &[
                [0.0, 0.0, 0.0],
                [0.02, 0.0, 0.0],
                [0.0, 0.02, 0.0],
                [0.02, 0.02, z],
                [0.01, 0.03, z],
                [0.03, 0.01, -z],
            ],
            K,
        )
        .unwrap();
        assert_eq!(tilted.line(), None);
        assert_eq!(tilted.plane(), None);
        // Within the tolerance of the line through microphones 0 and 1, and
        // beyond it of the line through the centre from microphone 0 to the
        // last.
        let y = (0.00099 / f64::from(K)) as f32;
        let bowed = Layout::new(
            &[
                [0.0, 0.0, 0.0],
                [0.001, 0.0, 0.0],
                [0.05, y, 0.0],
                [0.06, -y, 0.0],
            ],
            K,
        )
        .unwrap();
        assert_eq!(bowed.line(), None);
        assert_eq!(bowed.plane(), None);

        // Wherever a layout is a line, a cone about it from the centre is one
        // place at every angle, and wherever it is a plane, a cone at angle 0
        // through the centre and its mirror image are.
        let lift = |off: f64| {
            let off = (off / f64::from(K)) as f32;
            Layout::new(
                &[
                    [0.0, 0.0, 0.0],
                    [0.02, 0.0, 0.0],
                    [0.0, 0.02, 0.0],
                    [0.02, 0.02, off],
                    [0.01, 0.03, off],
                    [0.03, 0.01, -off],
                ],
                K,
            )
            .unwrap()
        };
        let bow = |off: f64| {
            let off = (off / f64::from(K)) as f32;
            Layout::new(
                &[
                    [0.0, 0.0, 0.0],
                    [0.001, 0.0, 0.0],
                    [0.05, off, 0.0],
                    [0.06, -off, 0.0],
                ],
                K,
            )
            .unwrap()
        };
        let (mut lines, mut planes) = (0, 0);
        for step in 0..=24 {
            let off = 0.0001 * f64::from(step) / 2.0;
            let layout = bow(off);
            let mut out = vec![FAR; layout.mics()];
            if let Some(axis) = layout.line() {
                lines += 1;
                for degrees in [0.0f32, 30.0, 60.0, 90.0, 120.0, 180.0] {
                    let cone: Region = Cone::new(layout.centre(), axis, degrees.to_radians(), 0.0)
                        .unwrap()
                        .into();
                    assert!(layout.arrivals(&cone, &mut out).is_ok(), "{off} {degrees}");
                }
            }
            let layout = lift(off);
            let mut out = vec![FAR; layout.mics()];
            if let Some(normal) = layout.plane() {
                planes += 1;
                for u in [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.6, 0.8]] {
                    let cone = Cone::new(layout.centre(), u, 0.0, 0.0).unwrap();
                    let place: Region = Mirrored::new(cone.into(), layout.centre(), normal)
                        .unwrap()
                        .into();
                    assert!(layout.arrivals(&place, &mut out).is_ok(), "{off} {u:?}");
                }
            }
        }
        assert!(lines > 0 && lines < 25 && planes > 0 && planes < 25);
    }

    #[test]
    fn travel_is_the_distance_at_the_scale() {
        let layout = square();
        assert!((layout.travel(0, 2) - 0.052 * 2f64.sqrt() * f64::from(K)).abs() < 1e-5);
        assert_eq!(layout.travel(1, 3), layout.travel(3, 1));
    }
}
