//! Signals generated in code for the no-allocation tests. Each test binary
//! that uses them declares `mod signals;`.

/// `len` values of a fixed pseudo-random sequence from `seed`, within
/// `[-amplitude, amplitude)`.
pub fn noise(len: usize, amplitude: f32, seed: u64) -> Vec<f32> {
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
