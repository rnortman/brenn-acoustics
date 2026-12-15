//! Where a source is: the one vocabulary in which a source is said to be
//! somewhere with the whole of what its observer does not know about where,
//! and to be a talker, not one or not classified, with how sure and from
//! whom.
//!
//! A [`Region`] is one of a few explicit primitives, each a struct that says
//! what shape of set it is and how far it reaches: a [`Cone`], an
//! [`AngleBox`], a [`Ball`], a [`Ring`], or a [`Mirrored`] cone, angle box or
//! ball. A [`Sighting`] is a region with what its extents claim, the kind of
//! source, a confidence and the observer that says so. Every type is plain
//! and `Copy`, so it can be the body of a `brenn_stage::Message` in a stage
//! that allocates nothing. Each keeps its fields private behind a checking
//! constructor, so no other value can be built, and is read through its
//! methods.
//!
//! **What a region is.** A set of places: a centre, which is the set at no
//! extent ([`Region::place`]), and every place within the region's extents of
//! it in the primitive's own coordinates. What its observer's geometry can
//! never tell, a turn about a line, a mirror image in a plane, how far along
//! a bearing, is in the primitive's shape: microphones on one line hear any
//! turn of a source about that line alike and say a [`Cone`] about it or a
//! [`Ring`]; microphones in one plane hear a source and its mirror image alike
//! and say a [`Mirrored`]. How far off the observer may be is the region's
//! [`Extents`], each the reach of the set from its centre in one coordinate
//! and one sense: a cone's two sides in angle, toward its axis and away from
//! it; an angle box's four extents in angle, two along each of its two axes;
//! a ball's radius and a ring's half width in metres.
//!
//! **What a sighting says.** A region is a set; a bare region claims nothing
//! of an error. A region handed as a prior, a watched place or a beam's
//! target is a set its giver drew. A [`Sighting`] says several things, each
//! its own claim:
//!
//! - *Its region*: where the source is said to be. Its centre is the
//!   observer's best estimate of the place ([`Region::place`]); its extents
//!   are everything the sighting states of where. A region is where its
//!   producer says the source may be, built by a rule the producer states,
//!   and it claims what that producer has measured of it and no more: each
//!   producer states its rule and, where it has read it, how often a source
//!   lay within its region and on what. A region of which nothing was
//!   measured claims its rule alone. No region is a bound.
//! - *Its deviation* ([`Deviation`]), where the observer states one: how far
//!   the place may be off on the evidence it rests on, one figure in the unit
//!   of the region's extents with its basis. A [`Deviation::Scatter`] is
//!   measured from the producer's own separate estimates of the place, its
//!   looks, with the count of them; it is the scatter of one look and not
//!   the error of the place stated. A [`Deviation::Modelled`] is one standard
//!   deviation of the place's error by the producer's own model.
//! - *Its resolution* ([`Resolution`]), where the observer states one: what
//!   its geometry cannot tell apart at the place, the lobe one point source
//!   would make there and the merge reach. Each is a model of the observer
//!   and no statement about the sighting's own sources. This vocabulary sets
//!   no relation between a region and its sighting's resolution: each
//!   producer states in its own documentation what its region does with one.
//! - *The peak it observed*, where the sighting is of one: the extents of the
//!   peak in the observer's map at the place, cut at half the peak's value,
//!   in the region's shape. It is measured on one reading, and is no bound,
//!   no error and no model. A peak wider than its lobe is a sign of a source
//!   far from an ideal point or of more than one source in the peak, in
//!   degrees and not at a threshold; a peak no wider is no sign of one
//!   source.
//! - *Its kind, its confidence and its observer.* How a sighting's confidence
//!   goes with the rest is each producer's to state, in its own
//!   documentation, as each states how it sets a confidence.
//!
//! A sighting names no earlier sighting and no source. A reader that joins
//! sightings goes by what each states and by its envelope: the stream and
//! the span of evidence it was read from, so that sightings whose spans
//! overlap share evidence; the basis of each deviation, a scatter of more
//! looks resting on more evidence; and what its producer reports beside its
//! sightings. A reader that combines sightings states, in its own
//! documentation, how it reads these claims together: this vocabulary fixes
//! no reader's rule.
//!
//! **Frame and units.** A region's coordinates are in the frame of whoever
//! states it, and a region names no frame: that frame may be a layout's
//! ([`crate::array::Layout`]) or one that is no layout's, a room's or a
//! camera's. Lengths are metres and angles are radians. A region is on no
//! clock: it names no stream and no frame index, and holds no speed of
//! sound. It becomes times only in a layout, through that layout's frames per
//! metre, and a region handed to a layout is in that layout's frame. The
//! crate converts nothing between frames.
//!
//! **An extent of zero is allowed.** It says the observer states no error. A
//! test's made-up source and a simulated one are such observers.
//!
//! **The saved form.** [`Region`] and [`Sighting`] save and restore by the
//! layout rules of `brenn_stage::saved`, each opening with a mark of its own;
//! a sighting's bytes hold its region's, mark included. Restoring checks and
//! does not adjust: a restored value equals the saved one to the bit.

use brenn_stage::saved::{Put, Refused, Take};
use std::f32::consts::{FRAC_PI_2, PI};
use std::fmt;

use crate::vec3::{add, between, cross, dot, mirror, narrow, norm, off_line, sub, widen};

/// The mark a saved [`Region`] opens with.
const REGION_MARK: u32 = u32::from_le_bytes(*b"rgn2");

/// The mark a saved [`Sighting`] opens with.
const SIGHTING_MARK: u32 = u32::from_le_bytes(*b"sgt4");

/// How far from 1 the length of a restored axis or normal may be, and how
/// far from 0 the dot product of a restored angle box's axis and `up`.
const UNIT_TOLERANCE: f64 = 1e-6;

/// The least share of an angle box's `up` that must lie square to its axis.
const SQUARE_PART: f64 = 1e-6;

/// Why a region or a [`Sighting`] was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionError {
    /// A coordinate is not finite.
    NotFinite,
    /// A vector that must have a direction is zero: an axis or a normal.
    ZeroVector,
    /// A cone's angle is not within `[0, pi]`.
    AngleOutOfRange,
    /// An extent is out of its range: a cone's side or an angle box's
    /// `ahead` or `behind` not within `[0, pi]`, an angle box's `to_side` or
    /// `from_side` not within `[0, pi / 2]`, a radius or half width in metres
    /// that is not finite or is below zero; or of a [`Sighting`], a
    /// deviation's figure that is not finite, is below zero or is above its
    /// region's widest extent, or a figure of its resolution or observed
    /// peak out of the range of its kind.
    WidthOutOfRange,
    /// A confidence is not within `[0, 1]`.
    ConfidenceOutOfRange,
    /// A [`Sighting`]'s lobe, merge reach or observed peak is [`Extents`] of
    /// another shape than its region's.
    ExtentsOfAnotherShape,
}

impl fmt::Display for RegionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RegionError::NotFinite => write!(f, "a coordinate is not finite"),
            RegionError::ZeroVector => write!(f, "a vector that needs a direction is zero"),
            RegionError::AngleOutOfRange => write!(f, "the angle is not within [0, pi]"),
            RegionError::WidthOutOfRange => write!(f, "the width is out of its range"),
            RegionError::ConfidenceOutOfRange => {
                write!(f, "the confidence is not within [0, 1]")
            }
            RegionError::ExtentsOfAnotherShape => {
                write!(
                    f,
                    "the sighting's extents are of another shape than its region"
                )
            }
        }
    }
}

impl std::error::Error for RegionError {}

/// Every place, other than the apex, whose bearing from the apex makes an
/// angle with the axis of at least `angle - toward_axis` and at most
/// `angle + from_axis`: at any distance from the apex and any turn about the
/// axis.
///
/// One nappe: an angle above `pi / 2` is the side the axis points away from.
/// An angle from the axis is within `[0, pi]` of itself, so a side that
/// reaches past 0 or `pi` holds the axis there and no more. At angle 0 the
/// set is the cap within `from_axis` of the axis, whatever `toward_axis` is.
/// The sides are kept as given: neither is clipped to the range of the angle
/// nor put in a canonical form. The apex is in metres, the axis a unit
/// vector, the angle and the sides radians; all in the frame of whoever
/// states the cone, and on no clock.
///
/// A line of microphones or a pair says one about their line; an observer
/// that knows a direction and its error says one at angle 0 about that
/// direction; a camera without depth says one from where it stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cone {
    apex: [f32; 3],
    axis: [f32; 3],
    angle: f32,
    toward_axis: f32,
    from_axis: f32,
}

impl Cone {
    /// The cone from `apex` (metres) about `axis`, at `angle` from it with
    /// `half_width` either side (radians): [`Cone::sided`] with both sides
    /// `half_width`, refusing what it refuses.
    pub fn new(
        apex: [f32; 3],
        axis: [f32; 3],
        angle: f32,
        half_width: f32,
    ) -> Result<Cone, RegionError> {
        Cone::sided(apex, axis, angle, half_width, half_width)
    }

    /// The cone from `apex` (metres) about `axis`, at `angle` from it,
    /// reaching `toward_axis` toward the axis and `from_axis` away from it
    /// (radians). `axis` is any finite vector that is not zero and is kept as
    /// a unit vector, worked in `f64`. Refuses a coordinate that is not
    /// finite ([`RegionError::NotFinite`]), a zero axis
    /// ([`RegionError::ZeroVector`]), an angle not within `[0, pi]`
    /// ([`RegionError::AngleOutOfRange`]) and a side not within `[0, pi]`
    /// ([`RegionError::WidthOutOfRange`]); NaN is outside every range.
    pub fn sided(
        apex: [f32; 3],
        axis: [f32; 3],
        angle: f32,
        toward_axis: f32,
        from_axis: f32,
    ) -> Result<Cone, RegionError> {
        Cone::checked(apex, unit(axis)?, angle, toward_axis, from_axis)
    }

    /// The cone with these fields as given, `axis` already a unit vector.
    fn checked(
        apex: [f32; 3],
        axis: [f32; 3],
        angle: f32,
        toward_axis: f32,
        from_axis: f32,
    ) -> Result<Cone, RegionError> {
        finite(apex)?;
        if !(0.0..=PI).contains(&angle) {
            return Err(RegionError::AngleOutOfRange);
        }
        if !sides_in_range(toward_axis, from_axis) {
            return Err(RegionError::WidthOutOfRange);
        }
        Ok(Cone {
            apex,
            axis,
            angle,
            toward_axis,
            from_axis,
        })
    }

    /// Where the bearings are taken from, in metres.
    pub fn apex(&self) -> [f32; 3] {
        self.apex
    }

    /// The axis the angle is taken from, a unit vector.
    pub fn axis(&self) -> [f32; 3] {
        self.axis
    }

    /// The angle from the axis of the cone's centre, in radians within
    /// `[0, pi]`.
    pub fn angle(&self) -> f32 {
        self.angle
    }

    /// How far below [`Cone::angle`], toward the axis, the set reaches, in
    /// radians within `[0, pi]`.
    pub fn toward_axis(&self) -> f32 {
        self.toward_axis
    }

    /// How far above [`Cone::angle`], away from the axis, the set reaches,
    /// in radians within `[0, pi]`.
    pub fn from_axis(&self) -> f32 {
        self.from_axis
    }

    /// Whether a place in `direction` from the apex, any vector that is not
    /// zero, is in the set. Worked in `f64`; a zero `direction` is in no
    /// set.
    pub fn holds(&self, direction: [f64; 3]) -> bool {
        let length = norm(direction);
        if length == 0.0 {
            return false;
        }
        let d = if length == 1.0 {
            direction
        } else {
            direction.map(|c| c / length)
        };
        let delta = between(widen(self.axis), d) - f64::from(self.angle);
        -f64::from(self.toward_axis) <= delta && delta <= f64::from(self.from_axis)
    }

    /// The cone of the same apex, axis and angle with both sides 0.
    fn place(&self) -> Cone {
        Cone {
            toward_axis: 0.0,
            from_axis: 0.0,
            ..*self
        }
    }

    fn save(&self, put: &mut Put<'_>) {
        put.f32s(&self.apex);
        put.f32s(&self.axis);
        put.f32(self.angle);
        put.f32(self.toward_axis);
        put.f32(self.from_axis);
    }

    fn restored(take: &mut Take<'_>) -> Result<Cone, Refused> {
        let apex = point(take)?;
        let axis = unit_as_read(take, "cone axis")?;
        let angle = take.f32()?;
        let toward_axis = take.f32()?;
        let from_axis = take.f32()?;
        Cone::checked(apex, axis, angle, toward_axis, from_axis)
            .map_err(|_| Refused::Value { what: "cone" })
    }
}

/// Every place, other than the apex, whose bearing from the apex lies
/// within four extents of the axis, two along each of two angles: a
/// rectangle of angles about the axis.
///
/// With `u` the axis, `t` the `up`, a unit vector square to it, and
/// `s = u × t` the box's **side**, a bearing `d` from the apex, a unit
/// vector, has two angles:
///
/// ```text
/// along  =  atan2(d · t, d · u)        in (-pi, pi]
/// aside  =  asin(d · s)                in [-pi/2, pi/2]
/// ```
///
/// It is in the set where `-behind <= along <= ahead` and
/// `-from_side <= aside <= to_side`. `along` is the angle within the plane of
/// the axis and `up`, from the axis toward `up`; `aside` the angle out of that
/// plane, toward the side. Where `d` is `±s` both dot products are zero and
/// `along` is 0. The bearing opposite the axis is in the set where `ahead` or
/// `behind` is `pi`. The whole sphere is `ahead = behind = pi`,
/// `to_side = from_side = pi / 2`. A cap of radius `w` up to `pi / 2` about
/// the axis lies inside the angle box whose four extents are `w`.
///
/// The set is a box in two angles, as a patch of a globe between two
/// meridians through `s` and two parallels about it, and no pyramid: its
/// limits `ahead` and `behind` are half-planes through `s`, and each of
/// `to_side` and `from_side` a cone about `s`.
///
/// The sense is held once: the side is `axis × up` in the right-handed frame
/// every vector of a region is in. A rotation and a translation keep it; a
/// mirror image reverses it, and [`AngleBox::image`] gives a box's mirror
/// image with `to_side` and `from_side` exchanged.
///
/// The apex is in metres, the axis and `up` unit vectors, the extents
/// radians; all in the frame of whoever states the box, and on no clock.
/// Microphones in one plane say one inside a [`Mirrored`], with `up` toward
/// the plane's normal; an observer whose error differs along two axes across
/// its bearing says one of its own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleBox {
    apex: [f32; 3],
    axis: [f32; 3],
    up: [f32; 3],
    ahead: f32,
    behind: f32,
    to_side: f32,
    from_side: f32,
}

impl AngleBox {
    /// The angle box from `apex` (metres) about `axis`, oriented by `up`,
    /// with its four extents (radians). `axis` is any finite vector that is
    /// not zero, kept as a unit vector. `up` is any finite vector with a part
    /// square to the axis; that part is kept, as a unit vector. Both are
    /// worked in `f64`. Refuses a coordinate that is not finite
    /// ([`RegionError::NotFinite`]), a zero axis and an `up` whose part
    /// square to the axis is under `1e-6` of its length
    /// ([`RegionError::ZeroVector`]), and `ahead` or `behind` not within
    /// `[0, pi]` or `to_side` or `from_side` not within `[0, pi / 2]`
    /// ([`RegionError::WidthOutOfRange`]); NaN is outside every range.
    pub fn new(
        apex: [f32; 3],
        axis: [f32; 3],
        up: [f32; 3],
        ahead: f32,
        behind: f32,
        to_side: f32,
        from_side: f32,
    ) -> Result<AngleBox, RegionError> {
        let axis = unit(axis)?;
        finite(up)?;
        let wide = widen(up);
        let square = off_line(wide, widen(axis));
        let part = norm(square);
        if part == 0.0 || part < SQUARE_PART * norm(wide) {
            return Err(RegionError::ZeroVector);
        }
        let up = narrow(square.map(|c| c / part));
        AngleBox::checked(apex, axis, up, ahead, behind, to_side, from_side)
    }

    /// This box with the four extents given (radians) in place of its own,
    /// its apex, axis and `up` kept to the bit. Refuses an extent out of its
    /// range as [`AngleBox::new`] does ([`RegionError::WidthOutOfRange`]).
    pub fn with_extents(
        &self,
        ahead: f32,
        behind: f32,
        to_side: f32,
        from_side: f32,
    ) -> Result<AngleBox, RegionError> {
        AngleBox::checked(
            self.apex, self.axis, self.up, ahead, behind, to_side, from_side,
        )
    }

    /// The box with these fields as given, `axis` and `up` already unit
    /// vectors square to each other.
    fn checked(
        apex: [f32; 3],
        axis: [f32; 3],
        up: [f32; 3],
        ahead: f32,
        behind: f32,
        to_side: f32,
        from_side: f32,
    ) -> Result<AngleBox, RegionError> {
        finite(apex)?;
        if !rectangle_in_range(ahead, behind, to_side, from_side) {
            return Err(RegionError::WidthOutOfRange);
        }
        Ok(AngleBox {
            apex,
            axis,
            up,
            ahead,
            behind,
            to_side,
            from_side,
        })
    }

    /// Where the bearings are taken from, in metres.
    pub fn apex(&self) -> [f32; 3] {
        self.apex
    }

    /// The box's centre bearing, a unit vector.
    pub fn axis(&self) -> [f32; 3] {
        self.axis
    }

    /// The direction `ahead` is counted toward, a unit vector square to the
    /// axis.
    pub fn up(&self) -> [f32; 3] {
        self.up
    }

    /// How far from the axis toward `up` the set reaches, in radians within
    /// `[0, pi]`.
    pub fn ahead(&self) -> f32 {
        self.ahead
    }

    /// How far from the axis away from `up` the set reaches, in radians
    /// within `[0, pi]`.
    pub fn behind(&self) -> f32 {
        self.behind
    }

    /// How far out of the plane of the axis and `up` toward the side,
    /// `axis × up`, the set reaches, in radians within `[0, pi / 2]`.
    pub fn to_side(&self) -> f32 {
        self.to_side
    }

    /// How far out of the plane of the axis and `up` away from the side the
    /// set reaches, in radians within `[0, pi / 2]`.
    pub fn from_side(&self) -> f32 {
        self.from_side
    }

    /// Whether a place in `direction` from the apex, any vector that is not
    /// zero, is in the set, by the rule [`AngleBox`] states. Worked in
    /// `f64`; a zero `direction` is in no set.
    pub fn holds(&self, direction: [f64; 3]) -> bool {
        let length = norm(direction);
        if length == 0.0 {
            return false;
        }
        let d = direction.map(|c| c / length);
        let (u, t) = (widen(self.axis), widen(self.up));
        let s = cross(u, t);
        let (on_up, on_axis) = (dot(d, t), dot(d, u));
        let along = if on_up == 0.0 && on_axis == 0.0 {
            0.0
        } else {
            on_up.atan2(on_axis)
        };
        let aside = dot(d, s).clamp(-1.0, 1.0).asin();
        let (ahead, behind) = (f64::from(self.ahead), f64::from(self.behind));
        // The bearing opposite the axis is at `pi` and at `-pi` alike.
        let opposite = along.abs() == std::f64::consts::PI && (ahead.max(behind) >= along.abs());
        let in_along = (-behind <= along && along <= ahead) || opposite;
        in_along && -f64::from(self.from_side) <= aside && aside <= f64::from(self.to_side)
    }

    /// The box of this one's mirror images in the plane through `through`
    /// (metres) with unit normal `normal`, as [`Mirrored::normal`] gives
    /// one. The apex is mirrored as a point, the axis and `up` as
    /// directions; `ahead` and `behind` are kept, and `to_side` and
    /// `from_side` are exchanged, since a mirror image reverses `axis × up`.
    /// A bearing is in the image exactly where its own mirror image is in
    /// the box. Worked in `f64`.
    pub fn image(&self, through: [f32; 3], normal: [f32; 3]) -> AngleBox {
        let (p, n) = (widen(through), widen(normal));
        AngleBox {
            apex: narrow(add(p, mirror(sub(widen(self.apex), p), n))),
            axis: narrow(mirror(widen(self.axis), n)),
            up: narrow(mirror(widen(self.up), n)),
            ahead: self.ahead,
            behind: self.behind,
            to_side: self.from_side,
            from_side: self.to_side,
        }
    }

    /// The cone at angle 0 about the axis from the apex, of no extent.
    fn place(&self) -> Cone {
        Cone {
            apex: self.apex,
            axis: self.axis,
            angle: 0.0,
            toward_axis: 0.0,
            from_axis: 0.0,
        }
    }

    fn save(&self, put: &mut Put<'_>) {
        put.f32s(&self.apex);
        put.f32s(&self.axis);
        put.f32s(&self.up);
        put.f32(self.ahead);
        put.f32(self.behind);
        put.f32(self.to_side);
        put.f32(self.from_side);
    }

    fn restored(take: &mut Take<'_>) -> Result<AngleBox, Refused> {
        let apex = point(take)?;
        let axis = unit_as_read(take, "angle box axis")?;
        let up = unit_as_read(take, "angle box up")?;
        if dot(widen(axis), widen(up)).abs() > UNIT_TOLERANCE {
            return Err(Refused::Value {
                what: "angle box up",
            });
        }
        let ahead = take.f32()?;
        let behind = take.f32()?;
        let to_side = take.f32()?;
        let from_side = take.f32()?;
        AngleBox::checked(apex, axis, up, ahead, behind, to_side, from_side)
            .map_err(|_| Refused::Value { what: "angle box" })
    }
}

/// Every place within `radius` metres of `centre`.
///
/// Its lengths are metres in the frame of whoever states it, and it is on no
/// clock. An observer that knows a place and its error says one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ball {
    centre: [f32; 3],
    radius: f32,
}

impl Ball {
    /// The ball about `centre` (metres) of `radius` (metres). Refuses a
    /// coordinate that is not finite ([`RegionError::NotFinite`]) and a
    /// radius that is not finite or is below zero
    /// ([`RegionError::WidthOutOfRange`]).
    pub fn new(centre: [f32; 3], radius: f32) -> Result<Ball, RegionError> {
        finite(centre)?;
        length(radius)?;
        Ok(Ball { centre, radius })
    }

    /// The centre, in metres.
    pub fn centre(&self) -> [f32; 3] {
        self.centre
    }

    /// How far from the centre the set reaches, in metres.
    pub fn radius(&self) -> f32 {
        self.radius
    }

    fn save(&self, put: &mut Put<'_>) {
        put.f32s(&self.centre);
        put.f32(self.radius);
    }

    fn restored(take: &mut Take<'_>) -> Result<Ball, Refused> {
        let centre = point(take)?;
        let radius = take.f32()?;
        Ball::new(centre, radius).map_err(|_| Refused::Value { what: "ball" })
    }
}

/// Every place within `half_width` metres of a circle: the circle of
/// `radius` metres about the line through `centre` along `axis`, lying in
/// the plane through `centre` square to the axis.
///
/// Its lengths are metres in the frame of whoever states it, its axis a unit
/// vector, and it is on no clock. A line of microphones that tells a near
/// source's range and its angle from the line, and nothing of the turn about
/// the line, says one about that line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ring {
    centre: [f32; 3],
    axis: [f32; 3],
    radius: f32,
    half_width: f32,
}

impl Ring {
    /// The ring through `place` about the line through `through` along
    /// `along`, with `half_width` (metres) either side of its circle; all
    /// lengths metres. The centre is the foot of `place` on the line and the
    /// radius its distance from the line, worked in `f64`; `along` is kept
    /// as a unit vector. A place on the line gives radius 0. Refuses a
    /// coordinate that is not finite, or a centre or radius too large for
    /// an `f32` ([`RegionError::NotFinite`]), a zero `along`
    /// ([`RegionError::ZeroVector`]) and a half width that is not finite or
    /// is below zero ([`RegionError::WidthOutOfRange`]).
    pub fn about(
        place: [f32; 3],
        through: [f32; 3],
        along: [f32; 3],
        half_width: f32,
    ) -> Result<Ring, RegionError> {
        finite(place)?;
        finite(through)?;
        let axis = unit(along)?;
        let (place, through, a) = (widen(place), widen(through), widen(axis));
        let t = dot(sub(place, through), a);
        let foot: [f64; 3] = std::array::from_fn(|k| through[k] + t * a[k]);
        let radius = norm(sub(place, foot)) as f32;
        let centre = foot.map(|c| c as f32);
        finite(centre)?;
        if !radius.is_finite() {
            return Err(RegionError::NotFinite);
        }
        Ring::checked(centre, axis, radius, half_width)
    }

    /// The ring with these fields as given, `axis` already a unit vector.
    fn checked(
        centre: [f32; 3],
        axis: [f32; 3],
        radius: f32,
        half_width: f32,
    ) -> Result<Ring, RegionError> {
        finite(centre)?;
        length(radius)?;
        length(half_width)?;
        Ok(Ring {
            centre,
            axis,
            radius,
            half_width,
        })
    }

    /// The centre of the circle, on the line, in metres.
    pub fn centre(&self) -> [f32; 3] {
        self.centre
    }

    /// The line's direction, a unit vector.
    pub fn axis(&self) -> [f32; 3] {
        self.axis
    }

    /// The circle's distance from the line, in metres.
    pub fn radius(&self) -> f32 {
        self.radius
    }

    /// How far from the circle the set reaches, in metres.
    pub fn half_width(&self) -> f32 {
        self.half_width
    }

    fn save(&self, put: &mut Put<'_>) {
        put.f32s(&self.centre);
        put.f32s(&self.axis);
        put.f32(self.radius);
        put.f32(self.half_width);
    }

    fn restored(take: &mut Take<'_>) -> Result<Ring, Refused> {
        let centre = point(take)?;
        let axis = unit_as_read(take, "ring axis")?;
        let radius = take.f32()?;
        let half_width = take.f32()?;
        Ring::checked(centre, axis, radius, half_width).map_err(|_| Refused::Value { what: "ring" })
    }
}

/// What a [`Mirrored`] region holds on one side of its plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Side {
    /// A cone and its mirror image.
    Cone(Cone),
    /// A ball and its mirror image.
    Ball(Ball),
    /// An angle box and its mirror image, [`AngleBox::image`].
    AngleBox(AngleBox),
}

impl From<Cone> for Side {
    fn from(cone: Cone) -> Side {
        Side::Cone(cone)
    }
}

impl From<AngleBox> for Side {
    fn from(angle_box: AngleBox) -> Side {
        Side::AngleBox(angle_box)
    }
}

impl From<Ball> for Side {
    fn from(ball: Ball) -> Side {
        Side::Ball(ball)
    }
}

/// A side and its mirror image in the plane through `through` with normal
/// `normal`; the observer cannot tell which.
///
/// Microphones in one plane say one. `through` is in metres, `normal` a unit
/// vector, both in the frame of whoever states it, and it is on no clock. A
/// [`Ring`] is never a side: microphones on a line lie in every plane through
/// it, and a ring about that line is its own mirror image in each.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mirrored {
    side: Side,
    through: [f32; 3],
    normal: [f32; 3],
}

impl Mirrored {
    /// `side` and its mirror image in the plane through `through` (metres)
    /// with normal `normal`, which is kept as a unit vector, worked in
    /// `f64`. Refuses a coordinate that is not finite
    /// ([`RegionError::NotFinite`]) and a zero normal
    /// ([`RegionError::ZeroVector`]).
    pub fn new(side: Side, through: [f32; 3], normal: [f32; 3]) -> Result<Mirrored, RegionError> {
        finite(through)?;
        Ok(Mirrored {
            side,
            through,
            normal: unit(normal)?,
        })
    }

    /// The side as stated; its mirror image is as likely.
    pub fn side(&self) -> Side {
        self.side
    }

    /// A point of the plane, in metres.
    pub fn through(&self) -> [f32; 3] {
        self.through
    }

    /// The plane's normal, a unit vector.
    pub fn normal(&self) -> [f32; 3] {
        self.normal
    }

    fn save(&self, put: &mut Put<'_>) {
        match &self.side {
            Side::Cone(cone) => {
                put.u8(0);
                cone.save(put);
            }
            Side::Ball(ball) => {
                put.u8(1);
                ball.save(put);
            }
            Side::AngleBox(angle_box) => {
                put.u8(2);
                angle_box.save(put);
            }
        }
        put.f32s(&self.through);
        put.f32s(&self.normal);
    }

    fn restored(take: &mut Take<'_>) -> Result<Mirrored, Refused> {
        let side = match take.u8()? {
            0 => Side::Cone(Cone::restored(take)?),
            1 => Side::Ball(Ball::restored(take)?),
            2 => Side::AngleBox(AngleBox::restored(take)?),
            _ => {
                return Err(Refused::Value {
                    what: "mirrored side",
                });
            }
        };
        let through = point(take)?;
        let normal = unit_as_read(take, "mirrored normal")?;
        finite(through).map_err(|_| Refused::Value { what: "mirrored" })?;
        Ok(Mirrored {
            side,
            through,
            normal,
        })
    }
}

/// Where a source is said to be, with the whole of what its observer does
/// not know about where: one of the primitives, in the frame of whoever
/// states it, on no clock.
///
/// A primitive for an observer none of these describes is a new struct and a
/// new variant, with its extents; a reader outside the crate that matches on
/// the variants decides what it does with one it does not know.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Region {
    /// A cone: a bearing from an apex, with its two sides.
    Cone(Cone),
    /// A ball: a place, with its radius.
    Ball(Ball),
    /// A ring: a circle about a line, with its half width.
    Ring(Ring),
    /// A cone, an angle box or a ball, or its mirror image in a plane.
    Mirrored(Mirrored),
    /// An angle box: a bearing from an apex, with four extents along two
    /// axes.
    AngleBox(AngleBox),
}

impl From<Cone> for Region {
    fn from(cone: Cone) -> Region {
        Region::Cone(cone)
    }
}

impl From<AngleBox> for Region {
    fn from(angle_box: AngleBox) -> Region {
        Region::AngleBox(angle_box)
    }
}

/// What a region says of how far it reaches, apart from where it is: a
/// cone's two sides, an angle box's four extents, or a ball's radius or a
/// ring's half width. Plain data that checks nothing itself: the
/// constructors and [`Sighting::new`] check what they are handed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Extents {
    /// A cone's two sides, radians: [`Cone::toward_axis`] and
    /// [`Cone::from_axis`].
    Sides {
        /// Toward the cone's axis.
        toward_axis: f32,
        /// Away from the cone's axis.
        from_axis: f32,
    },
    /// An angle box's four extents, radians, as [`AngleBox`] names them.
    Rectangle {
        /// Toward `up`.
        ahead: f32,
        /// Away from `up`.
        behind: f32,
        /// Toward the side, `axis × up`.
        to_side: f32,
        /// Away from the side.
        from_side: f32,
    },
    /// A ball's radius or a ring's half width, metres.
    Metres(f32),
}

impl Extents {
    /// Each extent the larger of itself and `spread`, held to its range, in
    /// the extents' own unit. Never under the original in any extent, and,
    /// of a region of these extents, holds every bearing or place within
    /// `spread` of its centre.
    ///
    /// - `Sides`: each side `min(max(side, spread), pi)`.
    /// - `Rectangle`, `spread` at most `pi / 2`: each extent the larger of
    ///   itself and `spread`. Above `pi / 2`: the whole sphere, `ahead` and
    ///   `behind` `pi` and both sides `pi / 2`, since a cap wider than a
    ///   quarter turn fits in no smaller angle box.
    /// - `Metres(r)`: `max(r, spread)`.
    pub fn widened(self, spread: f32) -> Extents {
        match self {
            Extents::Sides {
                toward_axis,
                from_axis,
            } => Extents::Sides {
                toward_axis: toward_axis.max(spread).min(PI),
                from_axis: from_axis.max(spread).min(PI),
            },
            Extents::Rectangle { .. } if spread > FRAC_PI_2 => Extents::Rectangle {
                ahead: PI,
                behind: PI,
                to_side: FRAC_PI_2,
                from_side: FRAC_PI_2,
            },
            Extents::Rectangle {
                ahead,
                behind,
                to_side,
                from_side,
            } => Extents::Rectangle {
                ahead: ahead.max(spread),
                behind: behind.max(spread),
                to_side: to_side.max(spread),
                from_side: from_side.max(spread),
            },
            Extents::Metres(r) => Extents::Metres(r.max(spread)),
        }
    }

    /// The figures, in the order of the variant's fields.
    fn figures(&self) -> ([f32; 4], usize) {
        match *self {
            Extents::Sides {
                toward_axis,
                from_axis,
            } => ([toward_axis, from_axis, 0.0, 0.0], 2),
            Extents::Rectangle {
                ahead,
                behind,
                to_side,
                from_side,
            } => ([ahead, behind, to_side, from_side], 4),
            Extents::Metres(r) => ([r, 0.0, 0.0, 0.0], 1),
        }
    }

    /// A `u8` naming the kind: 0 sides, 1 rectangle, 2 metres.
    fn kind(&self) -> u8 {
        match self {
            Extents::Sides { .. } => 0,
            Extents::Rectangle { .. } => 1,
            Extents::Metres(_) => 2,
        }
    }
}

/// The largest of `extents`' figures: the bound of a sighting's deviation.
fn widest(extents: &Extents) -> f32 {
    let (figures, n) = extents.figures();
    figures[..n].iter().copied().fold(0.0, f32::max)
}

impl From<Ball> for Region {
    fn from(ball: Ball) -> Region {
        Region::Ball(ball)
    }
}

impl From<Ring> for Region {
    fn from(ring: Ring) -> Region {
        Region::Ring(ring)
    }
}

impl From<Mirrored> for Region {
    fn from(mirrored: Mirrored) -> Region {
        Region::Mirrored(mirrored)
    }
}

impl Region {
    /// How far the region reaches, in its own shape: a cone's two sides, an
    /// angle box's four extents, a ball's radius, a ring's half width, a
    /// mirrored region's side's. It is the shape a [`Sighting`]'s lobe, merge
    /// reach and observed peak are stated in, and its widest the bound
    /// [`Sighting::new`] holds the deviation to.
    pub fn extents(&self) -> Extents {
        let sides = |cone: &Cone| Extents::Sides {
            toward_axis: cone.toward_axis,
            from_axis: cone.from_axis,
        };
        let rectangle = |b: &AngleBox| Extents::Rectangle {
            ahead: b.ahead,
            behind: b.behind,
            to_side: b.to_side,
            from_side: b.from_side,
        };
        match self {
            Region::Cone(cone) => sides(cone),
            Region::AngleBox(b) => rectangle(b),
            Region::Ball(ball) => Extents::Metres(ball.radius),
            Region::Ring(ring) => Extents::Metres(ring.half_width),
            Region::Mirrored(mirrored) => match &mirrored.side {
                Side::Cone(cone) => sides(cone),
                Side::AngleBox(b) => rectangle(b),
                Side::Ball(ball) => Extents::Metres(ball.radius),
            },
        }
    }

    /// The region at no extent: a cone's apex, axis and angle with both
    /// sides 0; an angle box's cone at angle 0 about its axis from its apex,
    /// since at no extent its `up` orients nothing; a ball of radius 0 about
    /// its centre; a ring of half width 0; a mirrored region's side's place,
    /// mirrored as it is. It is what a layout reads of a region
    /// ([`crate::array::Layout::arrivals`]), and a place's place is itself.
    pub fn place(&self) -> Region {
        match self {
            Region::Cone(cone) => Region::Cone(cone.place()),
            Region::AngleBox(b) => Region::Cone(b.place()),
            Region::Ball(ball) => Region::Ball(Ball {
                radius: 0.0,
                ..*ball
            }),
            Region::Ring(ring) => Region::Ring(Ring {
                half_width: 0.0,
                ..*ring
            }),
            Region::Mirrored(mirrored) => Region::Mirrored(Mirrored {
                side: match &mirrored.side {
                    Side::Cone(cone) => Side::Cone(cone.place()),
                    Side::AngleBox(b) => Side::Cone(b.place()),
                    Side::Ball(ball) => Side::Ball(Ball {
                        radius: 0.0,
                        ..*ball
                    }),
                },
                ..*mirrored
            }),
        }
    }

    /// Saves the region by the layout rules of `brenn_stage::saved`: its
    /// mark, a `u8` naming the variant (0 cone, 1 ball, 2 ring, 3 mirrored,
    /// 4 angle box), then the variant's fields as `f32`s by their bits in
    /// the order of their accessors: a cone's apex, axis, angle,
    /// `toward_axis` and `from_axis`; an angle box's apex, axis, `up`,
    /// `ahead`, `behind`, `to_side` and `from_side`. A mirrored region
    /// writes a `u8` naming its side (0 cone, 1 ball, 2 angle box), the
    /// side's fields, then the plane's point and normal. Allocates only
    /// where `put`'s vector is short of room.
    pub fn save(&self, put: &mut Put<'_>) {
        put.mark(REGION_MARK);
        match self {
            Region::Cone(cone) => {
                put.u8(0);
                cone.save(put);
            }
            Region::Ball(ball) => {
                put.u8(1);
                ball.save(put);
            }
            Region::Ring(ring) => {
                put.u8(2);
                ring.save(put);
            }
            Region::Mirrored(mirrored) => {
                put.u8(3);
                mirrored.save(put);
            }
            Region::AngleBox(angle_box) => {
                put.u8(4);
                angle_box.save(put);
            }
        }
    }

    /// A region [`Region::save`] saved, equal to it to the bit. Checks and
    /// does not adjust. Refuses another mark ([`Refused::Mark`]), bytes that
    /// end early ([`Refused::Short`]), and as a value ([`Refused::Value`]) an
    /// unknown variant or side, whatever a constructor refuses, an axis,
    /// normal or `up` whose length is not within `1e-6` of 1, and an angle
    /// box's `up` whose dot product with its axis is above `1e-6` in size
    /// (`"angle box up"`). Where it refuses,
    /// how far `take` has read is not stated: a caller that needs it
    /// unmoved reads through a copy. Allocates nothing.
    pub fn restored(take: &mut Take<'_>) -> Result<Region, Refused> {
        take.mark(REGION_MARK)?;
        Ok(match take.u8()? {
            0 => Region::Cone(Cone::restored(take)?),
            1 => Region::Ball(Ball::restored(take)?),
            2 => Region::Ring(Ring::restored(take)?),
            3 => Region::Mirrored(Mirrored::restored(take)?),
            4 => Region::AngleBox(AngleBox::restored(take)?),
            _ => {
                return Err(Refused::Value {
                    what: "region variant",
                });
            }
        })
    }
}

/// What kind of source a [`Sighting`] says is there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A person talking.
    Talker,
    /// A source that is not a talker: a television, a fan, a refrigerator.
    NotTalker,
    /// A source its observer located and did not classify: sound that may be
    /// a talker, a television or a fan.
    Unclassified,
}

impl Kind {
    /// The kind as a saved form writes it: 0 talker, 1 not talker, 2
    /// unclassified.
    pub(crate) fn byte(self) -> u8 {
        match self {
            Kind::Talker => 0,
            Kind::NotTalker => 1,
            Kind::Unclassified => 2,
        }
    }

    /// The kind [`Kind::byte`] gives `byte`, if any.
    pub(crate) fn from_byte(byte: u8) -> Option<Kind> {
        match byte {
            0 => Some(Kind::Talker),
            1 => Some(Kind::NotTalker),
            2 => Some(Kind::Unclassified),
            _ => None,
        }
    }
}

/// How far a [`Sighting`]'s place may be off on the evidence it rests on:
/// one figure, with its basis, in the unit of the region's extents (radians
/// for a cone or an angle box, metres for a ball or a ring, a mirrored
/// region's being its side's), the same on every side.
///
/// Neither basis is a bound. Like a region, a deviation is on no clock: it
/// names no stream, no frame index and no span, and the evidence it rests
/// on is the sighting's envelope's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Deviation {
    /// Measured from the producer's own separate estimates of the place, its
    /// looks: 1.4826 times their median absolute deviation about their
    /// middle, or the distance from that middle to the region's centre where
    /// that is larger. `looks` is how many estimates it is of. It is the
    /// scatter of one look, not the error of the place stated: for looks
    /// that err independently the place they are summed into errs by less,
    /// and a producer that does not state its looks err independently claims
    /// no such thing. It is not a standard error.
    Scatter {
        /// The scatter, in the unit of the region's extents.
        spread: f32,
        /// How many looks it is of.
        looks: u32,
    },
    /// One standard deviation of the stated place's error by its producer's
    /// own model: a filter's variance. It already accounts for the evidence,
    /// by that model, and states no count.
    Modelled {
        /// The standard deviation, in the unit of the region's extents.
        sd: f32,
    },
}

impl Deviation {
    /// The figure: a scatter's `spread` or a modelled `sd`.
    pub fn figure(&self) -> f32 {
        match *self {
            Deviation::Scatter { spread, .. } => spread,
            Deviation::Modelled { sd } => sd,
        }
    }
}

/// What a [`Sighting`]'s observer's geometry cannot tell apart at its place.
/// Each figure is [`Extents`] in the region's own shape, about its own axes,
/// so a rigid motion keeps them as stated. Each is a model of the observer
/// and no statement about the sighting's own sources, and neither is a bound;
/// each producer states its model.
///
/// Like a region, a resolution is on no clock: it names no stream, no frame
/// index and no span.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resolution {
    /// The extents of the peak one point source at the place would make in
    /// the observer's map, at half its value.
    pub lobe: Extents,
    /// How far to each side of the place the two of a pair of equal sources
    /// lie at the widest separation that still makes one sighting there;
    /// `None` where the observer states none.
    pub merge: Option<Extents>,
}

/// Refuses `extents` not of `shape`'s kind
/// ([`RegionError::ExtentsOfAnotherShape`]) or with a figure that is not
/// finite, is below zero or is out of the range of its kind: `[0, pi]` for a
/// side, `ahead` or `behind`, `[0, pi / 2]` for `to_side` or `from_side`, any
/// length for metres ([`RegionError::WidthOutOfRange`]).
fn check_extents(extents: &Extents, shape: &Extents) -> Result<(), RegionError> {
    if extents.kind() != shape.kind() {
        return Err(RegionError::ExtentsOfAnotherShape);
    }
    let fits = match *extents {
        Extents::Sides {
            toward_axis,
            from_axis,
        } => sides_in_range(toward_axis, from_axis),
        Extents::Rectangle {
            ahead,
            behind,
            to_side,
            from_side,
        } => rectangle_in_range(ahead, behind, to_side, from_side),
        Extents::Metres(r) => return length(r),
    };
    if fits {
        Ok(())
    } else {
        Err(RegionError::WidthOutOfRange)
    }
}

/// Whether a cone's two sides are each within `[0, pi]`; NaN is not.
fn sides_in_range(toward_axis: f32, from_axis: f32) -> bool {
    (0.0..=PI).contains(&toward_axis) && (0.0..=PI).contains(&from_axis)
}

/// Whether an angle box's `ahead` and `behind` are each within `[0, pi]`
/// and its `to_side` and `from_side` each within `[0, pi / 2]`; NaN is not.
fn rectangle_in_range(ahead: f32, behind: f32, to_side: f32, from_side: f32) -> bool {
    (0.0..=PI).contains(&ahead)
        && (0.0..=PI).contains(&behind)
        && (0.0..=FRAC_PI_2).contains(&to_side)
        && (0.0..=FRAC_PI_2).contains(&from_side)
}

/// Saves `extents` as a sighting's saved form writes them: a `u8` naming
/// the kind, then the figures as `f32`s by their bits in the order of the
/// variant's fields.
fn save_extents(extents: &Extents, put: &mut Put<'_>) {
    put.u8(extents.kind());
    let (figures, n) = extents.figures();
    put.f32s(&figures[..n]);
}

/// Extents [`save_extents`] saved, as written; an unknown kind is refused as
/// `what`.
fn restored_extents(take: &mut Take<'_>, what: &'static str) -> Result<Extents, Refused> {
    Ok(match take.u8()? {
        0 => Extents::Sides {
            toward_axis: take.f32()?,
            from_axis: take.f32()?,
        },
        1 => Extents::Rectangle {
            ahead: take.f32()?,
            behind: take.f32()?,
            to_side: take.f32()?,
            from_side: take.f32()?,
        },
        2 => Extents::Metres(take.f32()?),
        _ => return Err(Refused::Value { what }),
    })
}

/// Who says so. Opaque: glue assigns the numbers and a stage compares none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Observer(pub u32);

/// A source of a kind, said by an observer to be within a region, with how
/// sure it is.
///
/// The region is where the observer says a source of that kind is, with all
/// it states of where; beside it the sighting states, each as its own claim
/// and each where the observer has one, its [`Deviation`], its
/// [`Resolution`] and the extents of the peak it observed, as the
/// [module documentation](self) states; and the confidence how sure it is,
/// each producer stating how it sets the confidence. A sighting's region
/// need not be of its observer's measuring: a stage that answers with a
/// region its caller gave states no deviation, no resolution and no observed
/// peak, and the observer on the sighting is who chose the region, not who
/// drew it.
///
/// As an observation a sighting is the body of a `brenn_stage::Message`,
/// whose envelope carries the stream and the span it describes. As a prior
/// it is an argument to an operation on a stage's state and takes effect by
/// the order of calls. A sighting itself holds no frame index and no stream;
/// its region's coordinates are in the frame of whoever states it, as
/// [`Region`] states.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sighting {
    region: Region,
    deviation: Option<Deviation>,
    resolution: Option<Resolution>,
    observed: Option<Extents>,
    kind: Kind,
    confidence: f32,
    observer: Observer,
}

impl Sighting {
    /// A sighting. `deviation` is how far the place may be off on the
    /// evidence it rests on, `resolution` what the observer's geometry
    /// cannot tell apart at the place, and `observed` the extents of the
    /// peak the observer saw there, at half its value; each `None` where the
    /// observer states none. `confidence` is how sure the observer is that a
    /// source of `kind` is within `region`, 1 being certain and 0 no better
    /// than not knowing; each producer states how it sets the figure.
    ///
    /// Checks and does not adjust. Refuses a confidence that is not within
    /// `[0, 1]`, NaN included ([`RegionError::ConfidenceOutOfRange`]); a
    /// deviation whose figure is not finite, is below zero or is above the
    /// region's widest extent ([`RegionError::WidthOutOfRange`]), its
    /// `looks` unchecked; and a lobe, a merge reach or an observed peak not
    /// of the region's shape, [`Extents::Sides`] for a cone or a mirrored
    /// cone, [`Extents::Rectangle`] for an angle box or a mirrored one,
    /// [`Extents::Metres`] for a ball, a ring or a mirrored ball
    /// ([`RegionError::ExtentsOfAnotherShape`]), or with a figure that is
    /// not finite, is below zero or is out of the range of its kind,
    /// `[0, pi]` for a side, `ahead` or `behind`, `[0, pi / 2]` for
    /// `to_side` or `from_side`, any length in metres
    /// ([`RegionError::WidthOutOfRange`]). None of those three is held to
    /// the region's extents: what a region does with its sighting's
    /// resolution is its producer's rule.
    pub fn new(
        region: Region,
        deviation: Option<Deviation>,
        resolution: Option<Resolution>,
        observed: Option<Extents>,
        kind: Kind,
        confidence: f32,
        observer: Observer,
    ) -> Result<Sighting, RegionError> {
        if !(0.0..=1.0).contains(&confidence) {
            return Err(RegionError::ConfidenceOutOfRange);
        }
        let shape = region.extents();
        if let Some(deviation) = deviation {
            let figure = deviation.figure();
            if !(figure.is_finite() && (0.0..=widest(&shape)).contains(&figure)) {
                return Err(RegionError::WidthOutOfRange);
            }
        }
        if let Some(Resolution { lobe, merge }) = resolution {
            check_extents(&lobe, &shape)?;
            if let Some(merge) = merge {
                check_extents(&merge, &shape)?;
            }
        }
        if let Some(observed) = observed {
            check_extents(&observed, &shape)?;
        }
        Ok(Sighting {
            region,
            deviation,
            resolution,
            observed,
            kind,
            confidence,
            observer,
        })
    }

    /// Where the source is said to be, as its observer stated it: its centre
    /// the best estimate of the place, its extents all the sighting states
    /// of where.
    pub fn region(&self) -> Region {
        self.region
    }

    /// How far the place may be off on the evidence it rests on; `None`
    /// where the observer states no error of its own.
    pub fn deviation(&self) -> Option<Deviation> {
        self.deviation
    }

    /// What the observer's geometry cannot tell apart at the place; `None`
    /// where the observer states none.
    pub fn resolution(&self) -> Option<Resolution> {
        self.resolution
    }

    /// The extents of the peak the observer saw at the place, at half its
    /// value; `None` where the sighting is of no peak.
    pub fn observed(&self) -> Option<Extents> {
        self.observed
    }

    /// What kind of source is said to be there.
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// How sure the observer is, within `[0, 1]`.
    pub fn confidence(&self) -> f32 {
        self.confidence
    }

    /// Who says so.
    pub fn observer(&self) -> Observer {
        self.observer
    }

    /// Saves the sighting by the layout rules of `brenn_stage::saved`: its
    /// mark, the region as [`Region::save`] writes it, mark included; the
    /// deviation as a `u8`, 0 none, 1 a scatter followed by its `spread` as
    /// an `f32` by its bits and its `looks` as a `u32`, 2 modelled followed
    /// by its `sd`; the resolution as a `u8`, 0 none, 1 a lobe alone, 2 a
    /// lobe and a merge reach, followed by each; the observed peak as a
    /// `u8`, 0 none, 1 followed by it; each of those extents a `u8` naming
    /// its kind, 0 sides, 1 rectangle, 2 metres, and its figures as `f32`s
    /// by their bits in the order of the variant's fields; then the kind as
    /// a `u8` (0 talker, 1 not talker, 2 unclassified), the confidence as an
    /// `f32` by its bits and the observer as a `u32`. Allocates only where
    /// `put`'s vector is short of room.
    pub fn save(&self, put: &mut Put<'_>) {
        put.mark(SIGHTING_MARK);
        self.region.save(put);
        match self.deviation {
            None => put.u8(0),
            Some(Deviation::Scatter { spread, looks }) => {
                put.u8(1);
                put.f32(spread);
                put.u32(looks);
            }
            Some(Deviation::Modelled { sd }) => {
                put.u8(2);
                put.f32(sd);
            }
        }
        match self.resolution {
            None => put.u8(0),
            Some(Resolution { lobe, merge: None }) => {
                put.u8(1);
                save_extents(&lobe, put);
            }
            Some(Resolution {
                lobe,
                merge: Some(merge),
            }) => {
                put.u8(2);
                save_extents(&lobe, put);
                save_extents(&merge, put);
            }
        }
        match self.observed {
            None => put.u8(0),
            Some(observed) => {
                put.u8(1);
                save_extents(&observed, put);
            }
        }
        put.u8(self.kind.byte());
        put.f32(self.confidence);
        put.u32(self.observer.0);
    }

    /// A sighting [`Sighting::save`] saved, equal to it to the bit. Checks
    /// and does not adjust. Refuses what [`Region::restored`] refuses, another
    /// mark, bytes that end early, and as a value an unknown deviation,
    /// resolution, observed peak, kind of extents or kind of source
    /// (`"sighting deviation"`, `"sighting resolution"`, `"sighting
    /// observed"`, `"sighting kind"`), and whatever [`Sighting::new`]
    /// refuses: a confidence not within `[0, 1]` (`"sighting confidence"`),
    /// a deviation's or an extent's figure (`"sighting figures"`). Where it
    /// refuses, how far `take` has read is not stated: a caller that needs
    /// it unmoved reads through a copy. Allocates nothing.
    pub fn restored(take: &mut Take<'_>) -> Result<Sighting, Refused> {
        take.mark(SIGHTING_MARK)?;
        let region = Region::restored(take)?;
        let deviation = match take.u8()? {
            0 => None,
            1 => Some(Deviation::Scatter {
                spread: take.f32()?,
                looks: take.u32()?,
            }),
            2 => Some(Deviation::Modelled { sd: take.f32()? }),
            _ => {
                return Err(Refused::Value {
                    what: "sighting deviation",
                });
            }
        };
        const RESOLUTION: &str = "sighting resolution";
        let resolution = match take.u8()? {
            0 => None,
            1 => Some(Resolution {
                lobe: restored_extents(take, RESOLUTION)?,
                merge: None,
            }),
            2 => Some(Resolution {
                lobe: restored_extents(take, RESOLUTION)?,
                merge: Some(restored_extents(take, RESOLUTION)?),
            }),
            _ => return Err(Refused::Value { what: RESOLUTION }),
        };
        const OBSERVED: &str = "sighting observed";
        let observed = match take.u8()? {
            0 => None,
            1 => Some(restored_extents(take, OBSERVED)?),
            _ => return Err(Refused::Value { what: OBSERVED }),
        };
        let kind = Kind::from_byte(take.u8()?).ok_or(Refused::Value {
            what: "sighting kind",
        })?;
        let confidence = take.f32()?;
        let observer = Observer(take.u32()?);
        Sighting::new(
            region, deviation, resolution, observed, kind, confidence, observer,
        )
        .map_err(|error| Refused::Value {
            what: match error {
                RegionError::ConfidenceOutOfRange => "sighting confidence",
                _ => "sighting figures",
            },
        })
    }
}

fn finite(v: [f32; 3]) -> Result<(), RegionError> {
    if v.iter().all(|c| c.is_finite()) {
        Ok(())
    } else {
        Err(RegionError::NotFinite)
    }
}

/// A length in metres: finite and not below zero.
fn length(value: f32) -> Result<(), RegionError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(RegionError::WidthOutOfRange)
    }
}

/// `v` scaled to length 1, worked in `f64`.
fn unit(v: [f32; 3]) -> Result<[f32; 3], RegionError> {
    finite(v)?;
    let norm = norm(widen(v));
    if norm == 0.0 {
        return Err(RegionError::ZeroVector);
    }
    Ok(v.map(|c| (f64::from(c) / norm) as f32))
}

/// Three `f32`s, as written.
fn point(take: &mut Take<'_>) -> Result<[f32; 3], Refused> {
    Ok([take.f32()?, take.f32()?, take.f32()?])
}

/// Three `f32`s that must be a unit vector, kept as read; refused as `what`
/// where one is not finite or the length is not within `1e-6` of 1.
fn unit_as_read(take: &mut Take<'_>, what: &'static str) -> Result<[f32; 3], Refused> {
    let v = point(take)?;
    if finite(v).is_err() || (norm(widen(v)) - 1.0).abs() > UNIT_TOLERANCE {
        return Err(Refused::Value { what });
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOT_FINITE: [f32; 3] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];

    fn cone() -> Cone {
        Cone::new([0.1, -0.2, 0.3], [0.0, 3.0, 4.0], 0.7, 0.1).unwrap()
    }

    fn ball() -> Ball {
        Ball::new([1.5, -2.0, 0.25], 0.5).unwrap()
    }

    fn ring() -> Ring {
        Ring::about([1.0, 2.0, 3.0], [0.0; 3], [2.0, 0.0, 0.0], 0.05).unwrap()
    }

    fn mirrored(side: Side) -> Mirrored {
        Mirrored::new(side, [0.0, 0.0, 0.5], [0.0, 0.0, -2.0]).unwrap()
    }

    /// A cone whose two sides differ.
    fn sided() -> Cone {
        Cone::sided([0.1, -0.2, 0.3], [0.0, 3.0, 4.0], 0.7, 0.1, 0.25).unwrap()
    }

    /// An angle box whose four extents all differ, its `up` given with a
    /// part along the axis.
    fn angle_box() -> AngleBox {
        AngleBox::new(
            [0.2, 0.0, -0.1],
            [1.0, 0.0, 0.0],
            [0.5, 0.0, 2.0],
            0.4,
            0.2,
            0.3,
            0.1,
        )
        .unwrap()
    }

    /// One region of each variant, a two-sided cone, and a mirrored region
    /// of each side.
    fn regions() -> [Region; 8] {
        [
            cone().into(),
            sided().into(),
            angle_box().into(),
            ball().into(),
            ring().into(),
            mirrored(cone().into()).into(),
            mirrored(angle_box().into()).into(),
            mirrored(ball().into()).into(),
        ]
    }

    /// The bearing at `along` within the plane of `b`'s axis and `up` and
    /// `aside` out of it toward the side.
    fn bearing(b: &AngleBox, along: f64, aside: f64) -> [f64; 3] {
        let (u, t) = (widen(b.axis()), widen(b.up()));
        let s = cross(u, t);
        std::array::from_fn(|k| {
            aside.cos() * (along.cos() * u[k] + along.sin() * t[k]) + aside.sin() * s[k]
        })
    }

    /// The bearing at `angle` from `axis`, turned `turn` about it from
    /// `across`.
    fn at_angle(axis: [f64; 3], across: [f64; 3], angle: f64, turn: f64) -> [f64; 3] {
        let other = cross(axis, across);
        std::array::from_fn(|k| {
            angle.cos() * axis[k] + angle.sin() * (turn.cos() * across[k] + turn.sin() * other[k])
        })
    }

    fn saved_region(region: &Region) -> Vec<u8> {
        let mut bytes = Vec::new();
        region.save(&mut Put::new(&mut bytes));
        bytes
    }

    fn saved_sighting(sighting: &Sighting) -> Vec<u8> {
        let mut bytes = Vec::new();
        sighting.save(&mut Put::new(&mut bytes));
        bytes
    }

    /// `extents` with every figure times `factor`.
    fn scaled(extents: Extents, factor: f32) -> Extents {
        let (_, n) = extents.figures();
        (0..n).fold(extents, |e, k| {
            let (figures, _) = e.figures();
            with_figure(e, k, figures[k] * factor)
        })
    }

    /// The deviation and the resolution of each of the five combinations a
    /// sighting states, in the order: neither, a scatter alone, a modelled
    /// deviation alone, a scatter with a resolution, a modelled deviation
    /// with a resolution. Each figure is within `region`'s widest extent;
    /// the lobe is the region's own extents and the merge reach wider than
    /// them, held to no region.
    fn claims(region: &Region) -> [(Option<Deviation>, Option<Resolution>); 5] {
        let widest = widest(&region.extents());
        let scatter = Deviation::Scatter {
            spread: 0.3 * widest,
            looks: 7,
        };
        let modelled = Deviation::Modelled { sd: 0.6 * widest };
        let resolution = Resolution {
            lobe: region.extents(),
            merge: Some(scaled(region.extents(), 1.5)),
        };
        [
            (None, None),
            (Some(scatter), None),
            (Some(modelled), None),
            (Some(scatter), Some(resolution)),
            (Some(modelled), Some(resolution)),
        ]
    }

    /// An observed peak in `region`'s shape, a little wider than it.
    fn observed_of(region: &Region) -> Extents {
        scaled(region.extents(), 1.25)
    }

    fn sightings() -> Vec<Sighting> {
        let mut out = Vec::new();
        for (n, region) in regions().into_iter().enumerate() {
            for kind in [Kind::Talker, Kind::NotTalker, Kind::Unclassified] {
                for (deviation, resolution) in claims(&region) {
                    for observed in [None, Some(observed_of(&region))] {
                        out.push(
                            Sighting::new(
                                region,
                                deviation,
                                resolution,
                                observed,
                                kind,
                                0.125 * n as f32,
                                Observer(9 + n as u32),
                            )
                            .unwrap(),
                        );
                    }
                }
            }
        }
        out
    }

    /// A sighting of `region` stating `deviation`, `resolution` and
    /// `observed`, a talker at 0.5 from observer 1.
    fn stating(
        region: Region,
        deviation: Option<Deviation>,
        resolution: Option<Resolution>,
        observed: Option<Extents>,
    ) -> Result<Sighting, RegionError> {
        Sighting::new(
            region,
            deviation,
            resolution,
            observed,
            Kind::Talker,
            0.5,
            Observer(1),
        )
    }

    #[test]
    fn a_cone_keeps_what_it_was_given_its_axis_a_unit_vector() {
        let cone = cone();
        assert_eq!(cone.apex(), [0.1, -0.2, 0.3]);
        let axis = cone.axis();
        assert!((norm(widen(axis)) - 1.0).abs() < 1e-7, "{axis:?}");
        assert!(axis[0] == 0.0 && (axis[1] - 0.6).abs() < 1e-7 && (axis[2] - 0.8).abs() < 1e-7);
        assert_eq!(cone.angle(), 0.7);
        assert_eq!((cone.toward_axis(), cone.from_axis()), (0.1, 0.1));
        let sided = sided();
        assert_eq!((sided.toward_axis(), sided.from_axis()), (0.1, 0.25));
        assert_eq!(sided.axis(), cone.axis());
        // A vector too small to square in f32 still has a direction.
        assert!(Cone::new([0.0; 3], [1e-30, 0.0, 0.0], 0.0, 0.0).is_ok());
        // The ends of every range are in them, and a side is kept past the
        // angle's own range.
        for edge in [0.0, PI] {
            assert!(Cone::new([0.0; 3], [1.0, 0.0, 0.0], edge, edge).is_ok());
            assert!(Cone::sided([0.0; 3], [1.0, 0.0, 0.0], 0.0, edge, PI - edge).is_ok());
        }
        let past = Cone::sided([0.0; 3], [1.0, 0.0, 0.0], 0.0, 0.3, 0.2).unwrap();
        assert_eq!((past.toward_axis(), past.from_axis()), (0.3, 0.2));
    }

    #[test]
    fn a_cone_holds_from_one_side_to_the_other() {
        let x = [1.0, 0.0, 0.0];
        let y = [0.0, 1.0, 0.0];
        let x32 = [1.0, 0.0, 0.0];
        let cone = Cone::sided([0.0; 3], [2.0, 0.0, 0.0], 1.0, 0.2, 0.5).unwrap();
        for turn in [0.0, 1.0, 3.0] {
            let at = |angle: f64| cone.holds(at_angle(x, y, angle, turn).map(|c| 3.0 * c));
            assert!(at(1.0) && at(0.8 + 1e-6) && at(1.5 - 1e-6), "{turn}");
            assert!(!at(0.8 - 1e-6) && !at(1.5 + 1e-6), "{turn}");
        }
        assert!(!cone.holds([0.0; 3]));
        // At angle 0 a side toward the axis changes nothing: the cap within
        // `from_axis`.
        let cap = Cone::sided([0.0; 3], x32, 0.0, 0.7, 0.3).unwrap();
        assert!(cap.holds(x) && cap.holds(at_angle(x, y, 0.3 - 1e-6, 2.0)));
        assert!(!cap.holds(at_angle(x, y, 0.3 + 1e-6, 2.0)));
        // A side past 0 holds the axis there and no more; one past pi holds
        // the bearing opposite it.
        let near = Cone::sided([0.0; 3], x32, 0.2, 0.5, 0.1).unwrap();
        assert!(near.holds(x) && near.holds(at_angle(x, y, 0.3 - 1e-6, 1.0)));
        assert!(!near.holds(at_angle(x, y, 0.3 + 1e-6, 1.0)));
        let far = Cone::sided([0.0; 3], x32, 3.0, 0.1, 0.5).unwrap();
        assert!(far.holds([-1.0, 0.0, 0.0]) && !far.holds(at_angle(x, y, 2.9 - 1e-6, 1.0)));
    }

    #[test]
    fn an_angle_box_squares_its_up_and_refuses_what_is_out_of_range() {
        let b = angle_box();
        assert_eq!(b.apex(), [0.2, 0.0, -0.1]);
        assert_eq!(b.axis(), [1.0, 0.0, 0.0]);
        assert_eq!(b.up(), [0.0, 0.0, 1.0]);
        assert_eq!(
            (b.ahead(), b.behind(), b.to_side(), b.from_side()),
            (0.4, 0.2, 0.3, 0.1)
        );
        let x = [1.0, 0.0, 0.0];
        let new = |up: [f32; 3], extents: [f32; 4]| {
            let [a, b, t, f] = extents;
            AngleBox::new([0.0; 3], x, up, a, b, t, f)
        };
        let z = [0.0, 0.0, 1.0];
        assert_eq!(new([2.0, 0.0, 0.0], [0.0; 4]), Err(RegionError::ZeroVector));
        assert_eq!(
            new([1.0, 1e-7, 0.0], [0.0; 4]),
            Err(RegionError::ZeroVector)
        );
        assert_eq!(new([0.0; 3], [0.0; 4]), Err(RegionError::ZeroVector));
        assert!(new([1.0, 1e-5, 0.0], [0.0; 4]).is_ok());
        assert_eq!(
            AngleBox::new([0.0; 3], [0.0; 3], z, 0.0, 0.0, 0.0, 0.0),
            Err(RegionError::ZeroVector)
        );
        for bad in NOT_FINITE {
            assert_eq!(new([0.0, bad, 1.0], [0.0; 4]), Err(RegionError::NotFinite));
            assert_eq!(
                AngleBox::new([bad, 0.0, 0.0], x, z, 0.0, 0.0, 0.0, 0.0),
                Err(RegionError::NotFinite)
            );
            for k in 0..4 {
                let mut extents = [0.0; 4];
                extents[k] = bad;
                assert_eq!(new(z, extents), Err(RegionError::WidthOutOfRange), "{k}");
            }
        }
        for (k, out) in [
            (0, PI.next_up()),
            (1, PI.next_up()),
            (2, FRAC_PI_2.next_up()),
            (3, FRAC_PI_2.next_up()),
            (0, -0.1),
            (3, -f32::MIN_POSITIVE),
        ] {
            let mut extents = [0.0; 4];
            extents[k] = out;
            assert_eq!(new(z, extents), Err(RegionError::WidthOutOfRange), "{k}");
        }
        assert!(new(z, [PI, PI, FRAC_PI_2, FRAC_PI_2]).is_ok());
    }

    #[test]
    fn an_angle_box_with_other_extents_keeps_its_vectors_to_the_bit() {
        let b = AngleBox::new(
            [0.2, 0.0, -0.1],
            [1.0, 2.0, 3.0],
            [0.3, -1.0, 0.7],
            0.4,
            0.2,
            0.3,
            0.1,
        )
        .unwrap();
        let other = b.with_extents(PI, 0.0, FRAC_PI_2, 0.5).unwrap();
        assert_eq!(
            (other.apex(), other.axis(), other.up()),
            (b.apex(), b.axis(), b.up())
        );
        assert_eq!(
            (
                other.ahead(),
                other.behind(),
                other.to_side(),
                other.from_side()
            ),
            (PI, 0.0, FRAC_PI_2, 0.5)
        );
        assert_eq!(b.with_extents(0.4, 0.2, 0.3, 0.1), Ok(b));
        for (k, out) in [
            (0, PI.next_up()),
            (1, -0.1),
            (2, FRAC_PI_2.next_up()),
            (3, f32::NAN),
        ] {
            let mut e = [0.0; 4];
            e[k] = out;
            assert_eq!(
                b.with_extents(e[0], e[1], e[2], e[3]),
                Err(RegionError::WidthOutOfRange),
                "{k}"
            );
        }
    }

    #[test]
    fn an_angle_box_holds_to_each_of_its_four_extents() {
        let b = angle_box();
        let (ahead, behind, to_side, from_side) = (0.4, 0.2, 0.3, 0.1);
        let e = 1e-6;
        // The four ray ends lie on its edges, the end toward `axis × up` at
        // `to_side` and the opposite one at `from_side`.
        for (along, aside) in [
            (ahead - e, 0.0),
            (-behind + e, 0.0),
            (0.0, to_side - e),
            (0.0, -from_side + e),
        ] {
            assert!(b.holds(bearing(&b, along, aside)), "{along} {aside}");
        }
        assert_eq!(cross(widen(b.axis()), widen(b.up())), [0.0, -1.0, 0.0]);
        assert!(b.holds([1.0, -0.29, 0.0]) && !b.holds([1.0, 0.29, 0.0]));
        // Just past each of the four extents is out, here and at a corner.
        for (along, aside) in [
            (ahead + e, 0.0),
            (-behind - e, 0.0),
            (0.0, to_side + e),
            (0.0, -from_side - e),
            (ahead + e, to_side - e),
            (-behind + e, -from_side - e),
        ] {
            assert!(!b.holds(bearing(&b, along, aside)), "{along} {aside}");
        }
        assert!(b.holds(bearing(&b, ahead - e, to_side - e)));
        assert!(!b.holds([0.0; 3]));
        // `±s` has along 0, and is in where its side's extent is a quarter
        // turn.
        let s = cross(widen(b.axis()), widen(b.up()));
        let quarter =
            |t: f32, f: f32| AngleBox::new([0.0; 3], b.axis(), b.up(), 0.1, 0.1, t, f).unwrap();
        assert!(quarter(FRAC_PI_2, 0.0).holds(s) && !quarter(FRAC_PI_2, 0.0).holds(s.map(|c| -c)));
        assert!(quarter(0.0, FRAC_PI_2).holds(s.map(|c| -c)) && !quarter(0.0, 1.5).holds(s));
        // The bearing opposite the axis is in where `ahead` or `behind` is
        // pi, from either side of it.
        let back = [-1.0, 0.0, 0.0];
        let ends = |a: f32, b: f32| {
            AngleBox::new([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], a, b, 0.1, 0.1).unwrap()
        };
        for opposite in [back, [-1.0, 0.0, -0.0]] {
            assert!(ends(PI, 0.0).holds(opposite) && ends(0.0, PI).holds(opposite));
            assert!(!ends(3.0, 3.0).holds(opposite));
        }
        // Beside it, only the extent on its own side reaches it.
        let (toward_up, from_up) = ([-1.0, 0.0, 1e-9], [-1.0, 0.0, -1e-9]);
        assert!(ends(PI, 0.0).holds(toward_up) && !ends(0.0, PI).holds(toward_up));
        assert!(ends(0.0, PI).holds(from_up) && !ends(PI, 0.0).holds(from_up));
        // The whole sphere holds every bearing.
        let whole = AngleBox::new(
            [0.0; 3],
            [0.3, -1.0, 2.0],
            [1.0, 1.0, 0.0],
            PI,
            PI,
            FRAC_PI_2,
            FRAC_PI_2,
        )
        .unwrap();
        for k in 0..400 {
            let (along, aside) = (0.1 * k as f64, 0.37 * k as f64);
            let d = [
                along.cos() * aside.cos(),
                along.sin() * aside.cos(),
                aside.sin(),
            ];
            assert!(whole.holds(d), "{d:?}");
        }
        for d in [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
        ] {
            assert!(whole.holds(d), "{d:?}");
        }
    }

    #[test]
    fn a_cap_lies_inside_the_angle_box_of_its_radius() {
        let axis = [0.3, -0.5, 0.8];
        for w in [0.2, 1.0, FRAC_PI_2] {
            let b = AngleBox::new([0.0; 3], axis, [0.0, 0.0, 1.0], w, w, w, w).unwrap();
            let u = widen(b.axis());
            let t = widen(b.up());
            // Just inside the cap, all round.
            let r = f64::from(w) * (1.0 - 1e-6);
            for k in 0..72 {
                let d = at_angle(u, t, r, f64::from(k) * 5f64.to_radians());
                assert!(b.holds(d), "{w} {k}");
            }
        }
    }

    #[test]
    fn an_angle_boxs_image_holds_the_mirror_images_of_what_it_holds() {
        let b = angle_box();
        let (through, normal) = ([0.0, 0.0, 0.5], [0.0, 0.6, 0.8]);
        let image = b.image(through, normal);
        assert_eq!((image.ahead(), image.behind()), (b.ahead(), b.behind()));
        assert_eq!(
            (image.to_side(), image.from_side()),
            (b.from_side(), b.to_side())
        );
        let n = widen(normal);
        let mut checked = 0;
        for i in 0..36 {
            for j in 0..18 {
                let (a, e) = (f64::from(i) * 0.1745 + 0.01, f64::from(j) * 0.1745 - 1.55);
                let d = [a.cos() * e.cos(), a.sin() * e.cos(), e.sin()];
                assert_eq!(image.holds(d), b.holds(mirror(d, n)), "{d:?}");
                checked += usize::from(b.holds(mirror(d, n)));
            }
        }
        assert!(checked > 0, "the grid reaches into the box");
        let again = image.image(through, normal);
        for (got, want) in [
            (again.apex(), b.apex()),
            (again.axis(), b.axis()),
            (again.up(), b.up()),
        ] {
            for k in 0..3 {
                assert!((got[k] - want[k]).abs() < 1e-6, "{got:?} {want:?}");
            }
        }
        assert_eq!(Region::from(again).extents(), Region::from(b).extents());
    }

    #[test]
    fn widened_extents_are_never_narrower_and_hold_the_spread() {
        let sides = Extents::Sides {
            toward_axis: 0.1,
            from_axis: 0.5,
        };
        assert_eq!(
            sides.widened(0.3),
            Extents::Sides {
                toward_axis: 0.3,
                from_axis: 0.5
            }
        );
        assert_eq!(
            sides.widened(4.0),
            Extents::Sides {
                toward_axis: PI,
                from_axis: PI
            }
        );
        let rectangle = Extents::Rectangle {
            ahead: 1.2,
            behind: 0.0,
            to_side: 0.3,
            from_side: 0.6,
        };
        assert_eq!(
            rectangle.widened(0.4),
            Extents::Rectangle {
                ahead: 1.2,
                behind: 0.4,
                to_side: 0.4,
                from_side: 0.6
            }
        );
        let whole = Extents::Rectangle {
            ahead: PI,
            behind: PI,
            to_side: FRAC_PI_2,
            from_side: FRAC_PI_2,
        };
        assert_eq!(rectangle.widened(FRAC_PI_2.next_up()), whole);
        assert_eq!(rectangle.widened(FRAC_PI_2).figures().0[2], FRAC_PI_2);
        assert_eq!(Extents::Metres(0.2).widened(0.5), Extents::Metres(0.5));
        assert_eq!(Extents::Metres(0.7).widened(0.5), Extents::Metres(0.7));
        // Never under the original, and holding every bearing within the
        // spread of the centre.
        let u = [0.0, 1.0, 0.0];
        let t = [0.0, 0.0, 1.0];
        for spread in [0.0, 0.2, 0.45, 1.0, 1.6, 3.0] {
            for extents in [sides, rectangle] {
                let wide = extents.widened(spread);
                let ((a, n), (b, _)) = (extents.figures(), wide.figures());
                assert!((0..n).all(|k| b[k] >= a[k]), "{extents:?} {spread}");
                let region = match wide {
                    Extents::Sides {
                        toward_axis,
                        from_axis,
                    } => Region::from(
                        Cone::sided([0.0; 3], [0.0, 1.0, 0.0], 0.0, toward_axis, from_axis)
                            .unwrap(),
                    ),
                    Extents::Rectangle {
                        ahead,
                        behind,
                        to_side,
                        from_side,
                    } => AngleBox::new([0.0; 3], u, t, ahead, behind, to_side, from_side)
                        .unwrap()
                        .into(),
                    Extents::Metres(_) => unreachable!(),
                };
                let r = f64::from(spread.min(PI)) * (1.0 - 1e-6);
                for k in 0..36 {
                    let d = at_angle(widen(u), widen(t), r, f64::from(k) * 10f64.to_radians());
                    let held = match region {
                        Region::Cone(c) => c.holds(d),
                        Region::AngleBox(b) => b.holds(d),
                        _ => unreachable!(),
                    };
                    assert!(held, "{extents:?} {spread} {k}");
                }
            }
        }
    }

    #[test]
    fn a_regions_place_is_it_at_no_extent() {
        let places: Vec<Region> = regions().iter().map(Region::place).collect();
        for (region, place) in regions().iter().zip(&places) {
            assert_eq!(place.place(), *place, "{region:?}");
            let (figures, n) = place.extents().figures();
            assert!(figures[..n].iter().all(|&f| f == 0.0), "{place:?}");
        }
        // A cone's place keeps its apex, axis and angle; a two-sided cone
        // and a symmetric one about the same have one place.
        assert_eq!(places[0], places[1]);
        let Region::Cone(c) = places[0] else {
            panic!("{:?}", places[0]);
        };
        assert_eq!(
            (c.apex(), c.axis(), c.angle()),
            (cone().apex(), cone().axis(), 0.7)
        );
        // An angle box's is the cone at angle 0 about its axis, and another
        // `up` or other extents do not move it.
        let b = angle_box();
        let other = AngleBox::new(b.apex(), b.axis(), [0.0, 1.0, 0.0], 1.0, 0.0, 0.0, 1.5).unwrap();
        let at_zero = Region::from(Cone::new(b.apex(), b.axis(), 0.0, 0.0).unwrap());
        assert_eq!(Region::from(b).place(), at_zero);
        assert_eq!(Region::from(other).place(), at_zero);
        assert_eq!(
            places[6],
            Region::from(mirrored(
                Cone::new(b.apex(), b.axis(), 0.0, 0.0).unwrap().into()
            ))
        );
        assert_eq!(
            places[3],
            Region::from(Ball::new(ball().centre(), 0.0).unwrap())
        );
        let Region::Ring(r) = places[4] else {
            panic!("{:?}", places[4]);
        };
        assert_eq!(
            (r.centre(), r.radius(), r.half_width()),
            (ring().centre(), ring().radius(), 0.0)
        );
        assert_eq!(
            places[7],
            Region::from(mirrored(Ball::new(ball().centre(), 0.0).unwrap().into()))
        );
    }

    #[test]
    fn a_lobe_merge_reach_or_observed_peak_of_another_shape_is_refused() {
        let sides = Extents::Sides {
            toward_axis: 0.1,
            from_axis: 0.1,
        };
        let rectangle = Region::from(angle_box()).extents();
        for (region, wrong) in [
            (Region::from(sided()), rectangle),
            (Region::from(sided()), Extents::Metres(0.1)),
            (Region::from(angle_box()), sides),
            (
                Region::from(mirrored(angle_box().into())),
                Extents::Metres(0.0),
            ),
            (Region::from(ball()), sides),
            (Region::from(ring()), rectangle),
            (Region::from(mirrored(cone().into())), rectangle),
        ] {
            let right = region.extents();
            for (resolution, observed) in [
                (
                    Some(Resolution {
                        lobe: wrong,
                        merge: None,
                    }),
                    None,
                ),
                (
                    Some(Resolution {
                        lobe: right,
                        merge: Some(wrong),
                    }),
                    None,
                ),
                (None, Some(wrong)),
            ] {
                assert_eq!(
                    stating(region, None, resolution, observed),
                    Err(RegionError::ExtentsOfAnotherShape),
                    "{region:?} {resolution:?} {observed:?}"
                );
            }
        }
    }

    #[test]
    fn a_deviation_past_its_regions_widest_extent_is_refused() {
        // A deviation equal to the widest extent is taken, one above it
        // refused, of both bases; `looks` is not checked.
        for region in regions() {
            let widest = widest(&region.extents());
            for deviation in [
                |f| Deviation::Scatter {
                    spread: f,
                    looks: u32::MAX,
                },
                |f| Deviation::Modelled { sd: f },
            ] {
                assert!(stating(region, Some(deviation(widest)), None, None).is_ok());
                assert!(stating(region, Some(deviation(0.0)), None, None).is_ok());
                for bad in [
                    f32::NAN,
                    f32::INFINITY,
                    -f32::MIN_POSITIVE,
                    -0.1,
                    widest.next_up(),
                ] {
                    assert_eq!(
                        stating(region, Some(deviation(bad)), None, None),
                        Err(RegionError::WidthOutOfRange),
                        "{region:?} {bad}"
                    );
                }
            }
        }
    }

    #[test]
    fn extents_out_of_the_range_of_their_kind_are_refused_and_past_the_region_taken() {
        let full_sides = Extents::Sides {
            toward_axis: PI,
            from_axis: PI,
        };
        let full_rectangle = Extents::Rectangle {
            ahead: PI,
            behind: PI,
            to_side: FRAC_PI_2,
            from_side: FRAC_PI_2,
        };
        for region in regions() {
            let full = match region.extents() {
                Extents::Sides { .. } => full_sides,
                Extents::Rectangle { .. } => full_rectangle,
                Extents::Metres(_) => Extents::Metres(1e6),
            };
            let (tops, n) = full.figures();
            let places = |e: Extents| {
                [
                    (
                        Some(Resolution {
                            lobe: e,
                            merge: None,
                        }),
                        None,
                    ),
                    (
                        Some(Resolution {
                            lobe: region.extents(),
                            merge: Some(e),
                        }),
                        None,
                    ),
                    (None, Some(e)),
                ]
            };
            // Each at the top of its kind's range is taken, wider than the
            // region as it is.
            for (resolution, observed) in places(full) {
                assert!(
                    stating(region, None, resolution, observed).is_ok(),
                    "{region:?}"
                );
            }
            for (k, top) in tops[..n].iter().enumerate() {
                let mut bads = vec![f32::NAN, f32::INFINITY, -f32::MIN_POSITIVE, -0.1];
                if !matches!(full, Extents::Metres(_)) {
                    bads.push(top.next_up());
                }
                for bad in bads {
                    for (resolution, observed) in places(with_figure(full, k, bad)) {
                        assert_eq!(
                            stating(region, None, resolution, observed),
                            Err(RegionError::WidthOutOfRange),
                            "{region:?} {k} {bad}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_cone_out_of_range_or_not_finite_is_refused() {
        let x = [1.0, 0.0, 0.0];
        assert_eq!(
            Cone::new([0.0; 3], [0.0, -0.0, 0.0], 0.0, 0.0),
            Err(RegionError::ZeroVector)
        );
        for bad in NOT_FINITE {
            assert_eq!(
                Cone::new([0.0, bad, 0.0], x, 0.0, 0.0),
                Err(RegionError::NotFinite),
                "{bad}"
            );
            assert_eq!(
                Cone::new([0.0; 3], [1.0, 0.0, bad], 0.0, 0.0),
                Err(RegionError::NotFinite),
                "{bad}"
            );
            assert_eq!(
                Cone::new([0.0; 3], x, bad, 0.0),
                Err(RegionError::AngleOutOfRange),
                "{bad}"
            );
            assert_eq!(
                Cone::new([0.0; 3], x, 0.0, bad),
                Err(RegionError::WidthOutOfRange),
                "{bad}"
            );
        }
        for out in [-f32::MIN_POSITIVE, -0.1, PI.next_up(), 4.0] {
            assert_eq!(
                Cone::new([0.0; 3], x, out, 0.0),
                Err(RegionError::AngleOutOfRange),
                "{out}"
            );
            assert_eq!(
                Cone::new([0.0; 3], x, 0.0, out),
                Err(RegionError::WidthOutOfRange),
                "{out}"
            );
        }
    }

    #[test]
    fn a_ball_keeps_what_it_was_given() {
        let ball = ball();
        assert_eq!(ball.centre(), [1.5, -2.0, 0.25]);
        assert_eq!(ball.radius(), 0.5);
        assert_eq!(Ball::new([0.0; 3], 0.0).unwrap().radius(), 0.0);
    }

    #[test]
    fn a_ball_not_finite_or_of_negative_radius_is_refused() {
        for bad in NOT_FINITE {
            assert_eq!(
                Ball::new([bad, 0.0, 0.0], 0.0),
                Err(RegionError::NotFinite),
                "{bad}"
            );
            assert_eq!(
                Ball::new([0.0; 3], bad),
                Err(RegionError::WidthOutOfRange),
                "{bad}"
            );
        }
        for out in [-f32::MIN_POSITIVE, -1.0] {
            assert_eq!(
                Ball::new([0.0; 3], out),
                Err(RegionError::WidthOutOfRange),
                "{out}"
            );
        }
    }

    #[test]
    fn a_ring_is_about_the_foot_of_its_place_on_the_line() {
        let ring = ring();
        assert_eq!(ring.centre(), [1.0, 0.0, 0.0]);
        assert_eq!(ring.axis(), [1.0, 0.0, 0.0]);
        assert_eq!(ring.radius(), 13.0_f32.sqrt());
        assert_eq!(ring.half_width(), 0.05);
        let on_line = Ring::about([3.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0], 0.0).unwrap();
        assert_eq!(on_line.radius(), 0.0);
        assert_eq!(on_line.centre(), [3.0, 0.0, 0.0]);
        // A line that is not through the origin, along a slanted axis.
        let slanted = Ring::about([0.0, 2.0, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0], 0.0).unwrap();
        assert!((slanted.centre()[1] - 1.0).abs() < 1e-6, "{slanted:?}");
        assert!((slanted.centre()[2] - 2.0).abs() < 1e-6, "{slanted:?}");
        assert!(
            (slanted.radius() - 2.0_f32.sqrt()).abs() < 1e-6,
            "{slanted:?}"
        );
    }

    #[test]
    fn a_ring_zero_out_of_range_or_not_finite_is_refused() {
        let x = [1.0, 0.0, 0.0];
        assert_eq!(
            Ring::about([1.0; 3], [0.0; 3], [0.0; 3], 0.0),
            Err(RegionError::ZeroVector)
        );
        for bad in NOT_FINITE {
            assert_eq!(
                Ring::about([bad, 0.0, 0.0], [0.0; 3], x, 0.0),
                Err(RegionError::NotFinite),
                "{bad}"
            );
            assert_eq!(
                Ring::about([1.0; 3], [0.0, bad, 0.0], x, 0.0),
                Err(RegionError::NotFinite),
                "{bad}"
            );
            assert_eq!(
                Ring::about([1.0; 3], [0.0; 3], [0.0, 0.0, bad], 0.0),
                Err(RegionError::NotFinite),
                "{bad}"
            );
            assert_eq!(
                Ring::about([1.0; 3], [0.0; 3], x, bad),
                Err(RegionError::WidthOutOfRange),
                "{bad}"
            );
        }
        assert_eq!(
            Ring::about([1.0; 3], [0.0; 3], x, -0.1),
            Err(RegionError::WidthOutOfRange)
        );
        // A radius past f32's range is refused, not kept as infinite.
        assert_eq!(
            Ring::about([0.0, f32::MAX, f32::MAX], [0.0; 3], x, 0.0),
            Err(RegionError::NotFinite)
        );
    }

    #[test]
    fn a_mirrored_region_keeps_its_side_and_a_unit_normal() {
        for side in [Side::from(cone()), Side::from(ball())] {
            let mirrored = mirrored(side);
            assert_eq!(mirrored.side(), side);
            assert_eq!(mirrored.through(), [0.0, 0.0, 0.5]);
            assert_eq!(mirrored.normal(), [0.0, 0.0, -1.0]);
        }
    }

    #[test]
    fn a_mirrored_region_zero_or_not_finite_is_refused() {
        let side = Side::from(ball());
        assert_eq!(
            Mirrored::new(side, [0.0; 3], [0.0; 3]),
            Err(RegionError::ZeroVector)
        );
        for bad in NOT_FINITE {
            assert_eq!(
                Mirrored::new(side, [0.0, 0.0, bad], [0.0, 0.0, 1.0]),
                Err(RegionError::NotFinite),
                "{bad}"
            );
            assert_eq!(
                Mirrored::new(side, [0.0; 3], [bad, 0.0, 1.0]),
                Err(RegionError::NotFinite),
                "{bad}"
            );
        }
    }

    #[test]
    fn from_gives_the_matching_variant() {
        assert_eq!(Region::from(cone()), Region::Cone(cone()));
        assert_eq!(Region::from(ball()), Region::Ball(ball()));
        assert_eq!(Region::from(ring()), Region::Ring(ring()));
        assert_eq!(Region::from(angle_box()), Region::AngleBox(angle_box()));
        let m = mirrored(cone().into());
        assert_eq!(Region::from(m), Region::Mirrored(m));
        assert_eq!(Side::from(cone()), Side::Cone(cone()));
        assert_eq!(Side::from(ball()), Side::Ball(ball()));
        assert_eq!(Side::from(angle_box()), Side::AngleBox(angle_box()));
    }

    #[test]
    fn a_sighting_hands_back_what_it_was_given() {
        for region in regions() {
            for (n, (deviation, resolution)) in claims(&region).into_iter().enumerate() {
                let kind = [Kind::Talker, Kind::NotTalker, Kind::Unclassified][n % 3];
                for observed in [None, Some(observed_of(&region))] {
                    for confidence in [0.0, 0.5, 1.0] {
                        let sighting = Sighting::new(
                            region,
                            deviation,
                            resolution,
                            observed,
                            kind,
                            confidence,
                            Observer(7),
                        )
                        .unwrap();
                        assert_eq!(sighting.region(), region);
                        assert_eq!(sighting.deviation(), deviation);
                        assert_eq!(sighting.resolution(), resolution);
                        assert_eq!(sighting.observed(), observed);
                        assert_eq!(sighting.kind(), kind);
                        assert_eq!(sighting.confidence(), confidence);
                        assert_eq!(sighting.observer(), Observer(7));
                    }
                }
            }
        }
    }

    #[test]
    fn a_deviations_figure_is_its_spread_or_its_sd() {
        let scatter = Deviation::Scatter {
            spread: 0.25,
            looks: 3,
        };
        assert_eq!(scatter.figure(), 0.25);
        assert_eq!(Deviation::Modelled { sd: 0.125 }.figure(), 0.125);
    }

    #[test]
    fn a_confidence_out_of_range_is_refused() {
        let region = Region::from(ball());
        for confidence in [-0.01, -f32::MIN_POSITIVE, 1.0001, f32::NAN, f32::INFINITY] {
            assert_eq!(
                Sighting::new(
                    region,
                    None,
                    None,
                    None,
                    Kind::Talker,
                    confidence,
                    Observer(0)
                ),
                Err(RegionError::ConfidenceOutOfRange),
                "{confidence}"
            );
        }
    }

    #[test]
    fn a_figure_new_refuses_is_refused_restored() {
        // Every variant, a two-sided cone, and a mirrored region of each
        // side, stating a scatter, a lobe and a merge reach, and an observed
        // peak.
        for region in regions() {
            let extents = region.extents();
            let (bounds, n) = extents.figures();
            let fine = stating(
                region,
                Some(Deviation::Scatter {
                    spread: 0.0,
                    looks: 2,
                }),
                Some(Resolution {
                    lobe: extents,
                    merge: Some(extents),
                }),
                Some(extents),
            )
            .unwrap();
            let bytes = saved_sighting(&fine);
            // The deviation byte, its spread and its looks; the resolution
            // byte; the lobe's kind byte and figures; the merge reach's; the
            // observed byte; the observed peak's kind byte and figures.
            let spread_at = 4 + saved_region(&region).len() + 1;
            let lobe_at = spread_at + 8 + 1 + 1;
            let merge_at = lobe_at + 4 * n + 1;
            let observed_at = merge_at + 4 * n + 2;
            let mut cases = vec![(widest(&extents), spread_at)];
            for at in [lobe_at, merge_at, observed_at] {
                cases.extend((0..n).map(|k| (bounds[k], at + 4 * k)));
            }
            for (bound, at) in cases {
                let mut bads = vec![f32::NAN, f32::INFINITY, -f32::MIN_POSITIVE, -0.1];
                // The deviation is held to the region's widest extent.
                if at == spread_at {
                    bads.push(bound.next_up());
                }
                for bad in bads {
                    assert_eq!(
                        Sighting::restored(&mut Take::new(&with_float(&bytes, at, bad))),
                        Err(Refused::Value {
                            what: "sighting figures"
                        }),
                        "{region:?} {at} {bad}"
                    );
                }
            }
            // An unknown kind of extents in each place.
            for (at, what) in [
                (lobe_at - 1, "sighting resolution"),
                (merge_at - 1, "sighting resolution"),
                (observed_at - 1, "sighting observed"),
            ] {
                let mut unknown = bytes.clone();
                unknown[at] = 3;
                assert_eq!(
                    Sighting::restored(&mut Take::new(&unknown)),
                    Err(Refused::Value { what }),
                    "{region:?} {at}"
                );
            }
        }
    }

    #[test]
    fn a_sighting_saves_the_bytes_its_layout_states() {
        let region = Region::from(sided());
        let sighting = Sighting::new(
            region,
            Some(Deviation::Scatter {
                spread: 0.125,
                looks: 9,
            }),
            Some(Resolution {
                lobe: Extents::Sides {
                    toward_axis: 0.05,
                    from_axis: 0.0625,
                },
                merge: Some(Extents::Sides {
                    toward_axis: 0.5,
                    from_axis: 1.5,
                }),
            }),
            Some(Extents::Sides {
                toward_axis: 0.25,
                from_axis: 0.375,
            }),
            Kind::Unclassified,
            0.75,
            Observer(0x0102_0304),
        )
        .unwrap();
        let mut expected = b"sgt4".to_vec();
        expected.extend(saved_region(&region));
        let f = |v: f32| v.to_bits().to_le_bytes();
        expected.push(1);
        expected.extend(f(0.125));
        expected.extend(9u32.to_le_bytes());
        expected.extend([2, 0]);
        expected.extend(f(0.05));
        expected.extend(f(0.0625));
        expected.push(0);
        expected.extend(f(0.5));
        expected.extend(f(1.5));
        expected.extend([1, 0]);
        expected.extend(f(0.25));
        expected.extend(f(0.375));
        expected.push(2);
        expected.extend(f(0.75));
        expected.extend(0x0102_0304u32.to_le_bytes());
        assert_eq!(saved_sighting(&sighting), expected);
        // A modelled deviation, a lobe alone and no observed peak.
        let sighting = Sighting::new(
            Region::from(ball()),
            Some(Deviation::Modelled { sd: 0.5 }),
            Some(Resolution {
                lobe: Extents::Metres(0.25),
                merge: None,
            }),
            None,
            Kind::Talker,
            0.5,
            Observer(1),
        )
        .unwrap();
        let mut expected = b"sgt4".to_vec();
        expected.extend(saved_region(&ball().into()));
        expected.push(2);
        expected.extend(f(0.5));
        expected.extend([1, 2]);
        expected.extend(f(0.25));
        expected.extend([0, 0]);
        expected.extend(f(0.5));
        expected.extend(1u32.to_le_bytes());
        assert_eq!(saved_sighting(&sighting), expected);
    }

    /// `extents` with its figure `k`, in the order of its fields, `value`.
    fn with_figure(extents: Extents, k: usize, value: f32) -> Extents {
        let (mut figures, _) = extents.figures();
        figures[k] = value;
        let [a, b, c, d] = figures;
        match extents {
            Extents::Sides { .. } => Extents::Sides {
                toward_axis: a,
                from_axis: b,
            },
            Extents::Rectangle { .. } => Extents::Rectangle {
                ahead: a,
                behind: b,
                to_side: c,
                from_side: d,
            },
            Extents::Metres(_) => Extents::Metres(a),
        }
    }

    #[test]
    fn a_deviation_and_a_lobe_restore_their_figures_to_the_bit() {
        let region = Region::from(cone());
        let sighting = Sighting::new(
            region,
            Some(Deviation::Scatter {
                spread: 0.1_f32.next_down(),
                looks: 3,
            }),
            Some(Resolution {
                lobe: Extents::Sides {
                    toward_axis: 1e-30,
                    from_axis: 0.1,
                },
                merge: None,
            }),
            None,
            Kind::Talker,
            0.5,
            Observer(4),
        )
        .unwrap();
        let restored = Sighting::restored(&mut Take::new(&saved_sighting(&sighting))).unwrap();
        let Some(Deviation::Scatter { spread, looks }) = restored.deviation() else {
            panic!("{restored:?}");
        };
        assert_eq!(spread.to_bits(), 0.1_f32.next_down().to_bits());
        assert_eq!(looks, 3);
        let Some(Resolution {
            lobe:
                Extents::Sides {
                    toward_axis,
                    from_axis,
                },
            merge: None,
        }) = restored.resolution()
        else {
            panic!("{restored:?}");
        };
        assert_eq!(toward_axis.to_bits(), 1e-30_f32.to_bits());
        assert_eq!(from_axis.to_bits(), 0.1_f32.to_bits());
    }

    #[test]
    fn a_region_restores_to_the_bit_and_saves_the_same_bytes() {
        for region in regions() {
            let bytes = saved_region(&region);
            let mut take = Take::new(&bytes);
            let restored = Region::restored(&mut take).unwrap();
            assert_eq!(take.left(), 0, "{region:?}");
            assert_eq!(restored, region);
            // Every float is saved by its bits, so equal bytes are equal bits.
            assert_eq!(saved_region(&restored), bytes);
        }
    }

    #[test]
    fn a_sighting_restores_to_the_bit_and_saves_the_same_bytes() {
        for sighting in sightings() {
            let bytes = saved_sighting(&sighting);
            let mut take = Take::new(&bytes);
            let restored = Sighting::restored(&mut take).unwrap();
            assert_eq!(take.left(), 0, "{sighting:?}");
            assert_eq!(restored, sighting);
            assert_eq!(
                restored.confidence().to_bits(),
                sighting.confidence().to_bits()
            );
            assert_eq!(saved_sighting(&restored), bytes);
        }
    }

    #[test]
    fn saved_bytes_cut_short_are_refused() {
        for region in regions() {
            let bytes = saved_region(&region);
            for end in 0..bytes.len() {
                assert!(
                    matches!(
                        Region::restored(&mut Take::new(&bytes[..end])),
                        Err(Refused::Short { .. })
                    ),
                    "{region:?} cut at {end}"
                );
            }
        }
        for sighting in sightings() {
            let bytes = saved_sighting(&sighting);
            for end in 0..bytes.len() {
                assert!(
                    matches!(
                        Sighting::restored(&mut Take::new(&bytes[..end])),
                        Err(Refused::Short { .. })
                    ),
                    "{sighting:?} cut at {end}"
                );
            }
        }
    }

    #[test]
    fn another_mark_is_refused_and_a_sighting_is_no_region() {
        let region = Region::from(cone());
        let sighting = stating(
            region,
            Some(Deviation::Scatter {
                spread: 0.1,
                looks: 2,
            }),
            None,
            None,
        )
        .unwrap();
        let region_bytes = saved_region(&region);
        let sighting_bytes = saved_sighting(&sighting);
        // A sighting under an old mark is refused: `sgt1` carries no width,
        // `sgt2` a floor of one number and `sgt3` a width in place of the
        // claims.
        for old in [b"sgt1", b"sgt2", b"sgt3"] {
            let mut first = sighting_bytes.clone();
            first[..4].copy_from_slice(old);
            assert_eq!(
                Sighting::restored(&mut Take::new(&first)),
                Err(Refused::Mark {
                    expected: SIGHTING_MARK,
                    found: u32::from_le_bytes(*old)
                })
            );
        }
        // A region under `rgn1` is a cone of one half width, and is refused.
        let mut first = region_bytes.clone();
        first[..4].copy_from_slice(b"rgn1");
        assert_eq!(
            Region::restored(&mut Take::new(&first)),
            Err(Refused::Mark {
                expected: REGION_MARK,
                found: u32::from_le_bytes(*b"rgn1")
            })
        );
        assert_eq!(
            Region::restored(&mut Take::new(&sighting_bytes)),
            Err(Refused::Mark {
                expected: REGION_MARK,
                found: SIGHTING_MARK
            })
        );
        assert_eq!(
            Sighting::restored(&mut Take::new(&region_bytes)),
            Err(Refused::Mark {
                expected: SIGHTING_MARK,
                found: REGION_MARK
            })
        );
        let mut other = region_bytes.clone();
        other[3] ^= 1;
        assert!(matches!(
            Region::restored(&mut Take::new(&other)),
            Err(Refused::Mark { .. })
        ));
    }

    /// Where in a saved region's bytes each value sits: 4 for the mark, 1
    /// for the variant, then 4 per float.
    fn float_at(index: usize) -> usize {
        5 + 4 * index
    }

    fn with_float(bytes: &[u8], at: usize, value: f32) -> Vec<u8> {
        let mut out = bytes.to_vec();
        out[at..at + 4].copy_from_slice(&value.to_bits().to_le_bytes());
        out
    }

    fn refused_as_value(bytes: &[u8]) -> bool {
        matches!(
            Region::restored(&mut Take::new(bytes)),
            Err(Refused::Value { .. })
        )
    }

    #[test]
    fn an_unknown_variant_side_or_kind_is_refused() {
        let mut bytes = saved_region(&cone().into());
        bytes[4] = 5;
        assert!(refused_as_value(&bytes));
        let mut bytes = saved_region(&mirrored(cone().into()).into());
        bytes[5] = 3;
        assert!(refused_as_value(&bytes));
        let sighting = Sighting::new(
            ball().into(),
            None,
            None,
            None,
            Kind::NotTalker,
            0.5,
            Observer(3),
        )
        .unwrap();
        // The deviation, resolution and observed bytes, then the kind.
        let deviation_at = 4 + saved_region(&ball().into()).len();
        let mut bytes = saved_sighting(&sighting);
        bytes[deviation_at + 3] = 3;
        assert_eq!(
            Sighting::restored(&mut Take::new(&bytes)),
            Err(Refused::Value {
                what: "sighting kind"
            })
        );
        for (at, unknown, what) in [
            (0, 3, "sighting deviation"),
            (0, 255, "sighting deviation"),
            (1, 3, "sighting resolution"),
            (1, 255, "sighting resolution"),
            (2, 2, "sighting observed"),
            (2, 255, "sighting observed"),
        ] {
            let mut bytes = saved_sighting(&sighting);
            bytes[deviation_at + at] = unknown;
            assert_eq!(
                Sighting::restored(&mut Take::new(&bytes)),
                Err(Refused::Value { what }),
                "{at} {unknown}"
            );
        }
    }

    #[test]
    fn a_saved_value_out_of_range_is_refused() {
        // A cone: apex 0..3, axis 3..6, angle 6, toward the axis 7, from it
        // 8.
        let cone_bytes = saved_region(&cone().into());
        for bad in NOT_FINITE {
            assert!(refused_as_value(&with_float(&cone_bytes, float_at(1), bad)));
            assert!(refused_as_value(&with_float(&cone_bytes, float_at(4), bad)));
        }
        for (index, value) in [
            (6, -0.1),
            (6, 4.0),
            (7, -0.1),
            (7, 4.0),
            (8, -0.1),
            (8, 4.0),
            (6, f32::NAN),
            (8, f32::NAN),
        ] {
            assert!(
                refused_as_value(&with_float(&cone_bytes, float_at(index), value)),
                "{index} {value}"
            );
        }
        // An axis that is not a unit vector, a little short and a little long.
        assert!(refused_as_value(&with_float(
            &cone_bytes,
            float_at(3),
            0.01
        )));
        assert!(refused_as_value(&with_float(
            &cone_bytes,
            float_at(4),
            0.61
        )));
        // An angle box: apex 0..3, axis 3..6, up 6..9, then ahead, behind,
        // to the side and from it, 9..13. Its axis is x and its up z.
        let box_bytes = saved_region(&angle_box().into());
        let refused_up = |bytes: &[u8]| {
            Region::restored(&mut Take::new(bytes))
                == Err(Refused::Value {
                    what: "angle box up",
                })
        };
        // An up that is not a unit vector, one not square to the axis, and
        // one not finite.
        assert!(refused_up(&with_float(&box_bytes, float_at(8), 1.01)));
        assert!(refused_up(&with_float(
            &with_float(&box_bytes, float_at(6), 0.6),
            float_at(8),
            0.8
        )));
        assert!(refused_up(&with_float(&box_bytes, float_at(7), f32::NAN)));
        for (index, value) in [
            (9, -0.1),
            (10, 4.0),
            (11, FRAC_PI_2.next_up()),
            (12, -0.1),
            (12, f32::NAN),
        ] {
            assert!(
                refused_as_value(&with_float(&box_bytes, float_at(index), value)),
                "{index} {value}"
            );
        }
        // A ball: centre 0..3, radius 3.
        let ball_bytes = saved_region(&ball().into());
        assert!(refused_as_value(&with_float(
            &ball_bytes,
            float_at(3),
            -0.5
        )));
        assert!(refused_as_value(&with_float(
            &ball_bytes,
            float_at(0),
            f32::INFINITY
        )));
        // A ring: centre 0..3, axis 3..6, radius 6, half width 7.
        let ring_bytes = saved_region(&ring().into());
        assert!(refused_as_value(&with_float(
            &ring_bytes,
            float_at(6),
            -1.0
        )));
        assert!(refused_as_value(&with_float(
            &ring_bytes,
            float_at(7),
            f32::NAN
        )));
        assert!(refused_as_value(&with_float(&ring_bytes, float_at(4), 0.5)));
        // A mirrored ball: its side byte shifts the floats by one byte; then
        // the ball's four floats, the plane's point 4..7 and normal 7..10.
        let mirrored_bytes = saved_region(&mirrored(ball().into()).into());
        let at = |index| float_at(index) + 1;
        assert!(refused_as_value(&with_float(&mirrored_bytes, at(3), -1.0)));
        assert!(refused_as_value(&with_float(
            &mirrored_bytes,
            at(4),
            f32::NAN
        )));
        assert!(refused_as_value(&with_float(&mirrored_bytes, at(9), 0.5)));
        // A sighting's confidence.
        let sighting = Sighting::new(
            ball().into(),
            None,
            None,
            None,
            Kind::Talker,
            0.5,
            Observer(3),
        )
        .unwrap();
        let bytes = saved_sighting(&sighting);
        // After the deviation, resolution, observed and kind bytes.
        let confidence_at = 4 + ball_bytes.len() + 4;
        for value in [-0.1, 1.5, f32::NAN] {
            assert_eq!(
                Sighting::restored(&mut Take::new(&with_float(&bytes, confidence_at, value))),
                Err(Refused::Value {
                    what: "sighting confidence"
                }),
                "{value}"
            );
        }
    }
}
