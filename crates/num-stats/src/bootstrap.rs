//! Deterministic bootstrap resampling: a seeded `SplitMix64` stream and
//! index-driven resampling over caller-provided buffers.
//!
//! No RNG dependency: the generator is implemented locally, exactly
//! like the kit precedent (`algo-rng`'s xorshift).
//!
//! **Test-grade, not cryptographic.** `SplitMix64` is a fast statistical
//! generator for simulation, tests and bootstrap resampling; it makes
//! no cryptographic claim (it is invertible from its state and has no
//! side-channel resistance). Do not use it for keys, nonces or
//! anything an adversary must not predict.

/// `SplitMix64` (Steele, Lea & Flood, 2014): the 64-bit mixing generator
/// that seeds the xoshiro family. `state` advances by the golden-ratio
/// odd constant, then the output is a fixed avalanche of multiplies
/// and shifts.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// A stream from `seed`. The same seed reproduces the same stream
    /// on every platform (pure `u64` wrapping arithmetic).
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next 64-bit output.
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform value in `0..bound`, or `None` for `bound == 0`.
    ///
    /// Unbiased by rejection: draws landing in the `2^64 mod bound`
    /// incomplete zone are discarded, so no value is favoured.
    #[must_use]
    pub fn next_below(&mut self, bound: u64) -> Option<u64> {
        if bound == 0 {
            return None;
        }
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return Some(r % bound);
            }
        }
    }
}

/// Fill `out` with uniform indices in `0..len` from `rng` (one draw per
/// slot): the bootstrap's index stream.
///
/// Returns `None` when `len == 0` (no population to resample).
pub fn bootstrap_indices(len: usize, rng: &mut SplitMix64, out: &mut [usize]) -> Option<()> {
    let bound = u64::try_from(len).ok().filter(|&b| b > 0)?;
    for slot in out {
        *slot = usize::try_from(rng.next_below(bound)?).ok()?;
    }
    Some(())
}

/// The deterministic resampler: `out[i] = data[indices[i]]`.
///
/// Returns `None` when `out` and `indices` differ in length, or any
/// index is out of bounds for `data` (never a panic).
pub fn resample(data: &[f64], indices: &[usize], out: &mut [f64]) -> Option<()> {
    if out.len() != indices.len() {
        return None;
    }
    for (slot, &i) in out.iter_mut().zip(indices) {
        *slot = *data.get(i)?;
    }
    Some(())
}
