//! Three-vectors in metres, or unit vectors, worked in `f64` whatever they
//! were given in.
//!
//! A vector names no frame: the arguments of one call share one, the
//! caller's, and a result is in that frame. A vector is on no clock: it
//! holds no frame index, no stream and no rate. None of these functions
//! checks that a coordinate is finite; NaN and infinities pass through by
//! the rules of `f64`.

/// `v`, an `f32` three-vector, as `f64`, each coordinate exactly.
pub fn widen(v: [f32; 3]) -> [f64; 3] {
    v.map(f64::from)
}

/// `v` as an `f32` three-vector, each coordinate rounded to the nearest
/// `f32`; a coordinate too large for an `f32` becomes infinite.
pub fn narrow(v: [f64; 3]) -> [f32; 3] {
    v.map(|c| c as f32)
}

/// The sum `a + b`, coordinate by coordinate.
pub fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// The difference `a − b`, coordinate by coordinate.
pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// The dot product `a · b`.
pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The length of `a`, `sqrt(a · a)`.
pub fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// `v` over its length, a unit vector along `v`. `v` must not be zero: a
/// zero vector gives NaN in every coordinate, and the caller checks for it
/// first.
pub fn unit(v: [f64; 3]) -> [f64; 3] {
    let n = norm(v);
    v.map(|c| c / n)
}

/// The cross product `a × b`, by the right hand.
pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The angle in radians, within `[0, pi]`, between two unit vectors:
/// `acos(a · b)`, the dot product held to `[-1, 1]` against rounding.
/// Vectors that are not unit give an angle that is not theirs.
pub fn between(a: [f64; 3], b: [f64; 3]) -> f64 {
    dot(a, b).clamp(-1.0, 1.0).acos()
}

/// `u`'s mirror image in the plane through the origin with unit normal `n`.
/// A caller mirroring a point in a plane through another point subtracts
/// that point first and adds it back after.
pub fn mirror(u: [f64; 3], n: [f64; 3]) -> [f64; 3] {
    let d = 2.0 * dot(u, n);
    sub(u, n.map(|c| c * d))
}

/// The distance in metres between two points given as `f32`, worked in
/// `f64`.
pub fn distance(a: [f32; 3], b: [f32; 3]) -> f64 {
    norm(sub(widen(a), widen(b)))
}

/// The part of `d` across the unit vector `along`: `d` less its projection
/// on `along`. Its length is the distance from the line along `along` to a
/// point `d` from a point of that line.
pub fn off_line(d: [f64; 3], along: [f64; 3]) -> [f64; 3] {
    let t = dot(d, along);
    sub(d, along.map(|a| a * t))
}

/// A unit vector square to the unit vector `u`: the part across `u` of the
/// coordinate axis `u` is least along, the first such axis on a tie, made
/// unit.
pub fn across(u: [f64; 3]) -> [f64; 3] {
    let least = (0..3)
        .min_by(|&a, &b| u[a].abs().total_cmp(&u[b].abs()))
        .expect("three components");
    let mut e = [0.0; 3];
    e[least] = 1.0;
    unit(off_line(e, u))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_line_leaves_the_part_across_the_line() {
        let along = [0.6, 0.8, 0.0];
        assert_eq!(off_line([3.0, 4.0, 0.0], along), [0.0, 0.0, 0.0]);
        assert_eq!(off_line([0.0, 0.0, 2.0], along), [0.0, 0.0, 2.0]);
        let across = off_line([3.0, 4.0, 2.0], along);
        assert!(norm(sub(across, [0.0, 0.0, 2.0])) < 1e-12, "{across:?}");
    }

    #[test]
    fn unit_scales_to_length_one() {
        assert_eq!(unit([0.0, 3.0, 4.0]), [0.0, 0.6, 0.8]);
        assert!((norm(unit([1.0, -2.0, 7.0])) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn cross_follows_the_right_hand() {
        let (x, y) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert_eq!(cross(x, y), [0.0, 0.0, 1.0]);
        assert_eq!(cross(y, x), [0.0, 0.0, -1.0]);
        assert_eq!(cross([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]), [-3.0, 6.0, -3.0]);
    }

    #[test]
    fn between_is_the_angle_and_holds_rounding() {
        let x = [1.0, 0.0, 0.0];
        assert_eq!(between(x, x), 0.0);
        assert_eq!(between(x, [-1.0, 0.0, 0.0]), std::f64::consts::PI);
        let half = std::f64::consts::FRAC_1_SQRT_2;
        let quarter = between(x, [half, half, 0.0]);
        assert!((quarter - std::f64::consts::FRAC_PI_4).abs() < 1e-15);
        // A dot product above 1 by rounding reads 0, not NaN.
        let long = [1.0 + f64::EPSILON, 0.0, 0.0];
        assert!(dot(long, long) > 1.0);
        assert_eq!(between(long, long), 0.0);
    }

    #[test]
    fn mirror_reflects_across_the_plane() {
        let n = [0.0, 0.0, 1.0];
        assert_eq!(mirror([0.6, 0.0, 0.8], n), [0.6, 0.0, -0.8]);
        assert_eq!(mirror([0.6, 0.8, 0.0], n), [0.6, 0.8, 0.0]);
    }

    #[test]
    fn distance_is_worked_in_f64() {
        assert_eq!(distance([0.0, 3.0, 0.0], [4.0, 0.0, 0.0]), 5.0);
        assert_eq!(
            distance([1e-8, 0.0, 0.0], [0.0, 0.0, 0.0]),
            f64::from(1e-8_f32)
        );
    }

    #[test]
    fn unit_of_zero_is_nan() {
        assert!(unit([0.0, 0.0, 0.0]).iter().all(|c| c.is_nan()));
    }

    #[test]
    fn narrow_rounds_to_f32_and_overflows_to_infinity() {
        assert_eq!(narrow(widen([0.1, -2.5, 3.0])), [0.1, -2.5, 3.0]);
        assert_eq!(narrow([0.1, 0.0, 0.0])[0], 0.1_f32);
        assert_eq!(
            narrow([1e300, -1e300, 0.0]),
            [f32::INFINITY, f32::NEG_INFINITY, 0.0]
        );
    }

    #[test]
    fn add_sums_by_coordinate() {
        assert_eq!(add([1.0, -2.0, 3.0], [0.5, 2.0, -4.0]), [1.5, 0.0, -1.0]);
    }

    #[test]
    fn across_is_unit_and_square_to_u() {
        assert_eq!(across([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0]);
        assert_eq!(across([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
        for u in [
            [0.6, 0.0, 0.8],
            unit([1.0, -2.0, 7.0]),
            unit([-3.0, 0.1, 0.2]),
        ] {
            let a = across(u);
            assert!((norm(a) - 1.0).abs() < 1e-15, "{u:?}");
            assert!(dot(a, u).abs() < 1e-15, "{u:?}");
        }
    }
}
