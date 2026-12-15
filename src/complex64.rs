//! Complex arithmetic on `[f64; 2]`, real and imaginary parts: the
//! representation the `f64` solves of `crate::beam_design` and
//! `crate::sidelobe` share.

/// `a + b`.
pub(crate) fn add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

/// `a - b`.
pub(crate) fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

/// `a b`.
pub(crate) fn times(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// `conj(a) b`.
pub(crate) fn conj_times(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] + a[1] * b[1], a[0] * b[1] - a[1] * b[0]]
}

/// `conj(a)`.
pub(crate) fn conj([re, im]: [f64; 2]) -> [f64; 2] {
    [re, -im]
}
