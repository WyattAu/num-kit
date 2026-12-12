//! Probability distributions, hypothesis-test p-values, and
//! deterministic bootstrap resampling for the estate's research
//! kernels.
//!
//! v0.1.0 scope: the four distributions quant research re-derives most
//! often - normal, Student t, chi-squared, Fisher F - each with
//! `pdf`, `cdf` and `quantile` (the inverse cdf), plus the two-sided t
//! p-value and the chi-squared survival function, plus a test-grade
//! `SplitMix64` stream and index-driven bootstrap resampling.
//!
//! **Precision contracts.** Every kernel documents its accuracy and the
//! claim is measured, never asserted: the differential against
//! mpmath 1.4.1 (50 digits) and hardcoded published table values live in
//! `tests/oracle.rs`, and the measured bounds are recorded in
//! `REQUIREMENTS.md`.
//!
//! - Normal: closed forms throughout. `cdf` via `erfc`, ~5e-16
//!   absolute. `quantile` is the Acklam rational approximation
//!   (documented 1.15e-9 relative) polished by one Newton step on the
//!   accurate lower tail, measured ~1e-13 relative.
//! - Student t, chi-squared, Fisher F: `cdf` through the
//!   regularized incomplete beta/gamma functions (see `special`),
//!   measured ~5e-15 absolute. `quantile` by bisection on the cdf to a
//!   relative x-tolerance of [`BISECT_REL_TOL`], measured ~5e-13
//!   relative in the body; near the t median the cdf's f64 resolution
//!   limits the quantile to ~1e-7 absolute (exact 0 at `p = 0.5`), and
//!   the far tail is limited by the cdf's f64 resolution to ~1e-9
//!   relative.
//!
//! **Failure mode:** constructors return `None` for out-of-domain
//! parameters (`sigma <= 0`, `nu <= 0`, `k <= 0`, `d1/d2 <= 0`, or
//! non-finite values); `quantile` returns `None` unless `p` lies
//! strictly inside `(0, 1)`. Nothing in the crate panics on a
//! caller-supplied value.
//!
//! Hot path contract: no panics, no `unsafe`, `no_std` + `libm`, no
//! allocation (every output is written into a caller slice or returned
//! by value).

#![no_std]

mod bootstrap;
mod special;

#[cfg(kani)]
mod verify;

pub use bootstrap::{bootstrap_indices, resample, SplitMix64};
use libm::{exp, log};
pub use special::{erf, erfc};

/// Relative x-tolerance of the bisection used for the t, chi-squared
/// and F quantiles: the bracket stops at
/// `hi - lo <= 1e-12 · max(1, |mid|)`, or after 200 iterations.
pub const BISECT_REL_TOL: f64 = 1e-12;

/// Iteration cap of the quantile bisection (the tolerance is normally
/// reached in well under half of it).
const BISECT_MAX_ITER: usize = 200;

/// Bracket-expansion cap: the quantile search starts at `[-1, 1]`
/// (t) or `[0, 1]` (chi-squared, F) and doubles outward; 200 doublings
/// covers any finite f64 quantile.
const BRACKET_MAX_STEPS: usize = 200;

/// `1/√(2π)`, the standard normal's density constant.
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Bisection for a monotone increasing cdf: expand `[lo, hi]` until it
/// brackets `p`, then halve to [`BISECT_REL_TOL`].
fn bisect(f: impl Fn(f64) -> f64, p: f64, lo0: f64, hi0: f64) -> f64 {
    let mut lo = lo0;
    let mut hi = hi0;
    let mut steps = 0;
    while f(lo) > p {
        hi = lo;
        lo *= 2.0;
        steps += 1;
        if steps > BRACKET_MAX_STEPS {
            return lo;
        }
    }
    while f(hi) < p {
        lo = hi;
        hi *= 2.0;
        steps += 1;
        if steps > BRACKET_MAX_STEPS {
            return hi;
        }
    }
    for _ in 0..BISECT_MAX_ITER {
        let mid = f64::midpoint(lo, hi);
        if (hi - lo) <= BISECT_REL_TOL * mid.abs().max(1.0) {
            return mid;
        }
        if f(mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

/// The normal distribution `N(mu, sigma²)`.
#[derive(Clone, Copy, Debug)]
pub struct Normal {
    mu: f64,
    sigma: f64,
}

impl Normal {
    /// `N(mu, sigma²)`, or `None` unless `mu` and `sigma` are finite
    /// and `sigma > 0`.
    #[must_use]
    pub fn new(mu: f64, sigma: f64) -> Option<Self> {
        if mu.is_finite() && sigma.is_finite() && sigma > 0.0 {
            Some(Self { mu, sigma })
        } else {
            None
        }
    }

    /// The standard normal `N(0, 1)`.
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            mu: 0.0,
            sigma: 1.0,
        }
    }

    /// The density `φ((x-mu)/sigma)/sigma`.
    ///
    /// Total on every `x` (0 at infinity, NaN for NaN).
    #[must_use]
    pub fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let z = (x - self.mu) / self.sigma;
        INV_SQRT_2PI / self.sigma * exp(-0.5 * z * z)
    }

    /// The cdf `Φ((x-mu)/sigma) = 1/2 · erfc(-z/√2)`.
    ///
    /// Documented accuracy: ~5e-16 absolute (measured against mpmath).
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return if x > 0.0 { 1.0 } else { 0.0 };
        }
        let z = (x - self.mu) / self.sigma;
        // both tails keep absolute accuracy from erfc: the upper tail as
        // its complement, the lower directly
        if z >= 0.0 {
            1.0 - 0.5 * special::erfc(z / core::f64::consts::SQRT_2)
        } else {
            0.5 * special::erfc(-z / core::f64::consts::SQRT_2)
        }
    }

    /// The quantile (inverse cdf), or `None` unless `0 < p < 1`.
    ///
    /// The rational approximation is Acklam's (2003), documented
    /// 1.15e-9 relative; one Newton step follows on the accurate lower
    /// tail. For `p > 0.5` the result is the mirror of the lower half
    /// (`Q(p) = -Q(1-p)`; `1-p` is exact for `p >= 0.5` by Sterbenz), so
    /// both tails keep relative accuracy. Measured ~1e-13 relative.
    #[must_use]
    pub fn quantile(&self, p: f64) -> Option<f64> {
        if !(p > 0.0 && p < 1.0) {
            return None;
        }
        Some(self.mu + self.sigma * standard_quantile(p))
    }
}

/// Acklam's rational approximation coefficients (central branch,
/// `a`/`b` in `r = q²`) as published in "An algorithm for computing the
/// inverse normal cumulative distribution function" (2003).
const ACKLAM_A: [f64; 6] = [
    -3.969_683_028_665_376e1,
    2.209_460_984_245_205e2,
    -2.759_285_104_469_687e2,
    1.383_577_518_672_69e2,
    -3.066_479_806_614_716e1,
    2.506_628_277_459_239,
];
const ACKLAM_B: [f64; 5] = [
    -5.447_609_879_822_406e1,
    1.615_858_368_580_409e2,
    -1.556_989_798_598_866e2,
    6.680_131_188_771_972e1,
    -1.328_068_155_288_572e1,
];
/// Tail branch (`c`/`d` in `t = √(-2 ln p)`).
const ACKLAM_C: [f64; 6] = [
    -7.784_894_002_430_293e-3,
    -3.223_964_580_411_365e-1,
    -2.400_758_277_161_838,
    -2.549_732_539_343_734,
    4.374_664_141_464_968,
    2.938_163_982_698_783,
];
const ACKLAM_D: [f64; 4] = [
    7.784_695_709_041_462e-3,
    3.224_671_290_700_398e-1,
    2.445_134_137_142_996,
    3.754_408_661_907_416,
];

/// The Acklam rational approximation for `z = Φ⁻¹(p)` (no polish).
#[allow(clippy::similar_names, clippy::many_single_char_names)] // Acklam's published notation (q, r, num, den)
fn acklam(p: f64) -> f64 {
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = q * q;
        let mut num = ACKLAM_A[0];
        for &c in ACKLAM_A.iter().skip(1) {
            num = num * r + c;
        }
        let mut den = ACKLAM_B[0];
        for &c in ACKLAM_B.iter().skip(1) {
            den = den * r + c;
        }
        return num * q / (den * r + 1.0);
    }
    let r = if q > 0.0 {
        libm::sqrt(-2.0 * log(1.0 - p))
    } else {
        libm::sqrt(-2.0 * log(p))
    };
    let mut num = ACKLAM_C[0];
    for &c in ACKLAM_C.iter().skip(1) {
        num = num * r + c;
    }
    let mut den = ACKLAM_D[0];
    for &c in ACKLAM_D.iter().skip(1) {
        den = den * r + c;
    }
    let x = num / (den * r + 1.0);
    if q > 0.0 {
        -x
    } else {
        x
    }
}

/// Standard normal quantile: mirrored to the lower half, one Newton
/// polish on the accurate lower tail.
fn standard_quantile(p: f64) -> f64 {
    if p > 0.5 {
        -standard_quantile_lower(1.0 - p)
    } else {
        standard_quantile_lower(p)
    }
}

/// `Φ⁻¹(p)` for `p <= 1/2` (the result is `<= 0`, where `cdf` is
/// relatively accurate).
fn standard_quantile_lower(p: f64) -> f64 {
    let mut x = acklam(p);
    let c = 0.5 * special::erfc(-x / core::f64::consts::SQRT_2);
    let d = INV_SQRT_2PI * exp(-0.5 * x * x);
    if d > 0.0 {
        let polished = x - (c - p) / d;
        if polished.is_finite() {
            x = polished;
        }
    }
    x
}

/// The Student t distribution with `nu` degrees of freedom.
#[derive(Clone, Copy, Debug)]
pub struct StudentT {
    nu: f64,
}

impl StudentT {
    /// `t(nu)`, or `None` unless `nu` is finite and `nu > 0`.
    #[must_use]
    pub fn new(nu: f64) -> Option<Self> {
        if nu.is_finite() && nu > 0.0 {
            Some(Self { nu })
        } else {
            None
        }
    }

    /// The density
    /// `Γ((ν+1)/2)/(√(νπ)Γ(ν/2)) · (1 + x²/ν)^-(ν+1)/2`.
    #[must_use]
    pub fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return 0.0;
        }
        let nu = self.nu;
        let lp = special::ln_gamma(f64::midpoint(nu, 1.0))
            - special::ln_gamma(0.5 * nu)
            - 0.5 * log(nu * core::f64::consts::PI)
            - f64::midpoint(nu, 1.0) * log(1.0 + x * x / nu);
        exp(lp)
    }

    /// The cdf, via the incomplete beta function:
    /// `F(x) = 1 - I_{ν/(ν+x²)}(ν/2, 1/2)/2` for `x >= 0`, mirrored below.
    ///
    /// Documented accuracy: ~5e-15 absolute (measured against mpmath).
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let t2 = self.nu / (self.nu + x * x);
        let half_i = 0.5 * special::beta_i(0.5 * self.nu, 0.5, t2);
        if x >= 0.0 {
            1.0 - half_i
        } else {
            half_i
        }
    }

    /// The two-sided p-value `P(|T| >= |t|) = I_{ν/(ν+t²)}(ν/2, 1/2)`,
    /// computed from the beta function directly (no cancellation in the
    /// tail).
    #[must_use]
    pub fn two_sided_p(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let t2 = self.nu / (self.nu + t * t);
        special::beta_i(0.5 * self.nu, 0.5, t2)
    }

    /// The quantile (inverse cdf), or `None` unless `0 < p < 1`.
    ///
    /// Bisection on [`StudentT::cdf`] to [`BISECT_REL_TOL`] relative in
    /// x (see the crate docs for the measured limits: exact 0 at
    /// `p = 0.5`, ~1e-7 absolute near the median, ~5e-13 relative in
    /// the body).
    #[must_use]
    pub fn quantile(&self, p: f64) -> Option<f64> {
        if !(p > 0.0 && p < 1.0) {
            return None;
        }
        // exact by symmetry (the cdf is flat to f64 resolution at 0)
        #[allow(clippy::float_cmp)] // the documented p = 0.5 contract
        if p == 0.5 {
            return Some(0.0);
        }
        Some(bisect(|x| self.cdf(x), p, -1.0, 1.0))
    }
}

/// The chi-squared distribution with `k` degrees of freedom.
#[derive(Clone, Copy, Debug)]
pub struct ChiSquared {
    k: f64,
}

impl ChiSquared {
    /// `chi²(k)`, or `None` unless `k` is finite and `k > 0`.
    #[must_use]
    pub fn new(k: f64) -> Option<Self> {
        if k.is_finite() && k > 0.0 {
            Some(Self { k })
        } else {
            None
        }
    }

    /// The density `x^{k/2-1} e^{-x/2} / (2^{k/2} Γ(k/2))` on `x > 0`.
    ///
    /// At the support boundary `x = 0` the limiting value is returned:
    /// `+∞` for `k < 2`, `1/2` for `k = 2`, `0` for `k > 2`.
    #[must_use]
    pub fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 || x.is_infinite() {
            return 0.0;
        }
        #[allow(clippy::float_cmp)] // the documented boundary contract at exactly 0
        if x == 0.0 {
            return if self.k < 2.0 {
                f64::INFINITY
            } else if self.k == 2.0 {
                0.5
            } else {
                0.0
            };
        }
        let lp = (0.5 * self.k - 1.0) * log(x)
            - 0.5 * x
            - 0.5 * self.k * log(2.0)
            - special::ln_gamma(0.5 * self.k);
        exp(lp)
    }

    /// The cdf `P(k/2, x/2)` (regularized lower incomplete gamma).
    ///
    /// Documented accuracy: ~2e-14 absolute (measured against mpmath).
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        special::gamma_p(0.5 * self.k, 0.5 * x)
    }

    /// The survival function `Q(k/2, x/2)`, computed directly so the
    /// far tail keeps relative accuracy (`1 - cdf` would cancel).
    #[must_use]
    pub fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        special::gamma_q(0.5 * self.k, 0.5 * x)
    }

    /// The quantile (inverse cdf), or `None` unless `0 < p < 1`.
    ///
    /// Bisection on [`ChiSquared::cdf`] to [`BISECT_REL_TOL`] relative
    /// in x (measured ~5e-13 relative, see the crate docs).
    #[must_use]
    pub fn quantile(&self, p: f64) -> Option<f64> {
        if !(p > 0.0 && p < 1.0) {
            return None;
        }
        Some(bisect(|x| self.cdf(x), p, 0.0, 1.0))
    }
}

/// The Fisher F distribution with `d1` (numerator) and `d2`
/// (denominator) degrees of freedom.
#[derive(Clone, Copy, Debug)]
pub struct FisherF {
    d1: f64,
    d2: f64,
}

impl FisherF {
    /// `F(d1, d2)`, or `None` unless both are finite and positive.
    #[must_use]
    pub fn new(d1: f64, d2: f64) -> Option<Self> {
        if d1.is_finite() && d2.is_finite() && d1 > 0.0 && d2 > 0.0 {
            Some(Self { d1, d2 })
        } else {
            None
        }
    }

    /// The density
    /// `(d1/d2)^{d1/2} x^{d1/2-1} / (B(d1/2, d2/2) (1 + d1 x/d2)^{(d1+d2)/2})`
    /// on `x > 0`.
    ///
    /// At the support boundary `x = 0` the limiting value is returned:
    /// `+∞` for `d1 < 2`, `1` for `d1 = 2`, `0` for `d1 > 2`.
    #[must_use]
    pub fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 || x.is_infinite() {
            return 0.0;
        }
        #[allow(clippy::float_cmp)] // the documented boundary contract at exactly 0
        if x == 0.0 {
            return if self.d1 < 2.0 {
                f64::INFINITY
            } else if self.d1 == 2.0 {
                1.0
            } else {
                0.0
            };
        }
        let lp = 0.5 * self.d1 * log(self.d1 / self.d2) + (0.5 * self.d1 - 1.0) * log(x)
            - special::ln_beta(0.5 * self.d1, 0.5 * self.d2)
            - f64::midpoint(self.d1, self.d2) * log(1.0 + self.d1 * x / self.d2);
        exp(lp)
    }

    /// The cdf `I_{d1 x/(d1 x + d2)}(d1/2, d2/2)` (regularized incomplete
    /// beta).
    ///
    /// Documented accuracy: ~5e-15 absolute (measured against mpmath).
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return 1.0;
        }
        let t = self.d1 * x;
        // stable ratio: the direct form below 1/2, the complement above
        let z = if t < self.d2 {
            t / (t + self.d2)
        } else {
            1.0 - self.d2 / (t + self.d2)
        };
        special::beta_i(0.5 * self.d1, 0.5 * self.d2, z)
    }

    /// The quantile (inverse cdf), or `None` unless `0 < p < 1`.
    ///
    /// Bisection on [`FisherF::cdf`] to [`BISECT_REL_TOL`] relative in
    /// x (measured ~5e-13 relative in the body, ~1e-9 in the far tail
    /// where the cdf's f64 resolution binds).
    #[must_use]
    pub fn quantile(&self, p: f64) -> Option<f64> {
        if !(p > 0.0 && p < 1.0) {
            return None;
        }
        Some(bisect(|x| self.cdf(x), p, 0.0, 1.0))
    }
}

/// The two-sided p-value of a t statistic: `P(|T| >= |t|)` for
/// `T ~ t(nu)`.
///
/// Returns `None` unless `nu` is finite and positive.
#[must_use]
pub fn two_sided_p(t_stat: f64, nu: f64) -> Option<f64> {
    StudentT::new(nu).map(|d| d.two_sided_p(t_stat))
}

/// The chi-squared survival function `P(X > x)` for `X ~ chi²(k)`.
///
/// Returns `None` unless `k` is finite and positive.
#[must_use]
pub fn chi2_sf(x: f64, k: f64) -> Option<f64> {
    ChiSquared::new(k).map(|d| d.sf(x))
}
