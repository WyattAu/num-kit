//! Special functions behind the distributions: log-gamma, the
//! regularized incomplete gamma and beta functions, and `erf`/`erfc`.
//!
//! Every routine is the classical formulation with a documented
//! convergence guard:
//!
//! - the incomplete gamma is the power series (Abramowitz & Stegun
//!   6.5.29) below `x = a + 1` and the Lentz continued fraction
//!   (6.5.31) above it - the crossover keeps the faster form in each
//!   region;
//! - the incomplete beta is the Lentz continued fraction (26.5.8)
//!   with the symmetry `I_x(a,b) = 1 - I_{1-x}(b,a)` choosing the
//!   branch where the fraction converges fastest;
//! - `erf`/`erfc` are the regularized incomplete gamma at `a = 1/2`:
//!   `erf(x) = sign(x)·P(1/2, x²)` and `erfc(x) = Q(1/2, x²)` for
//!   `x >= 0` (the `Q` form keeps the tail's relative accuracy).
//!
//! `ln Γ` is the Lanczos approximation (`g = 7`, `n = 9`), with the
//! reflection `Γ(x)Γ(1-x) = π/sin(πx)` below `x = 1/2`.
//!
//! Measured accuracy (differential against mpmath 1.4.1 at 50 digits,
//! recorded in REQUIREMENTS.md): `ln Γ` and the incomplete functions
//! agree to `~1e-14` absolute, `erf`/`erfc` to `~1e-15` relative.

use libm::{exp, log, sin};

/// Convergence threshold: a term below this fraction of the running
/// sum is rounding noise.
const EPS: f64 = 1e-16;
/// Smallest divisor the continued fractions allow before clamping
/// (avoids division by zero, not precision).
const TINY: f64 = 1e-300;
/// Iteration caps. The series term decreases geometrically once
/// `n > x`, and the Lentz fraction converges in tens of terms on the
/// supported domain (`a >= 1/2`, finite `x`); the caps guard against
/// a hostile input, they are not expected paths.
const SERIES_MAX: usize = 500;
const CF_MAX: usize = 300;

/// Lanczos `g = 7`, `n = 9` coefficients (the standard published set).
const LANCZOS: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

/// `ln Γ(x)` for `x > 0` (the precondition the distributions maintain).
///
/// Lanczos `g = 7`, `n = 9`, with the reflection
/// `Γ(x)Γ(1-x) = π/sin(πx)` below `x = 1/2`. Documented accuracy:
/// ~15 significant digits (measured max absolute error 1.4e-14 on
/// `x ∈ [0.05, 20]` against mpmath).
#[allow(clippy::similar_names)] // the standard Lanczos notation (z, a, t)
pub(crate) fn ln_gamma(x: f64) -> f64 {
    if x < 0.5 {
        return log(core::f64::consts::PI / sin(core::f64::consts::PI * x)) - ln_gamma(1.0 - x);
    }
    let z = x - 1.0;
    let mut a = LANCZOS[0];
    let mut denom = z + 1.0;
    for &c in LANCZOS.iter().skip(1) {
        a += c / denom;
        denom += 1.0;
    }
    let t = z + 7.5;
    0.5 * log(2.0 * core::f64::consts::PI) + (z + 0.5) * log(t) - t + log(a)
}

/// `ln B(a, b) = ln Γ(a) + ln Γ(b) - ln Γ(a+b)` for `a, b > 0`.
pub(crate) fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

/// The regularized lower incomplete gamma `P(a, x) = γ(a,x)/Γ(a)`.
///
/// Series below `x = a + 1`, `1 - Q` above (see [`gamma_q`]).
pub(crate) fn gamma_p(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return 1.0;
    }
    if x < a + 1.0 {
        clamp01(gamma_series(a, x))
    } else {
        clamp01(1.0 - gamma_cf(a, x))
    }
}

/// The regularized upper incomplete gamma `Q(a, x) = 1 - P(a, x)`,
/// computed directly so the far tail keeps relative accuracy.
pub(crate) fn gamma_q(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if x < a + 1.0 {
        clamp01(1.0 - gamma_series(a, x))
    } else {
        clamp01(gamma_cf(a, x))
    }
}

/// Clamp to the probability range (rounding can leave `[0, 1]` by an
/// ulp); NaN passes through unchanged.
fn clamp01(v: f64) -> f64 {
    if v.is_nan() {
        v
    } else {
        v.clamp(0.0, 1.0)
    }
}

/// The power series for `P(a, x)` (A&S 6.5.29):
/// `P(a,x) = e^{-x} x^a / Γ(a) · Σ x^n / (a(a+1)···(a+n))`.
fn gamma_series(a: f64, x: f64) -> f64 {
    let mut ap = a;
    let mut sum = 1.0 / a;
    let mut del = sum;
    for _ in 0..SERIES_MAX {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * EPS {
            break;
        }
    }
    sum * exp(-x + a * log(x) - ln_gamma(a))
}

/// The Lentz continued fraction for `Q(a, x)` (A&S 6.5.31).
#[allow(clippy::similar_names, clippy::many_single_char_names)] // Lentz's published notation (b, c, d, h, an, del)
fn gamma_cf(a: f64, x: f64) -> f64 {
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    let mut i = 1.0_f64;
    for _ in 0..CF_MAX {
        let an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
        i += 1.0;
    }
    exp(-x + a * log(x) - ln_gamma(a)) * h
}

/// The regularized incomplete beta `I_x(a, b) = B_x(a,b)/B(a,b)`
/// for `a, b > 0`, `x ∈ [0, 1]`.
///
/// The continued fraction is evaluated on whichever of `(a, b, x)` or
/// `(b, a, 1-x)` converges faster (the symmetry
/// `I_x(a,b) = 1 - I_{1-x}(b,a)`), per A&S 26.5.8's recommended split.
pub(crate) fn beta_i(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = a * log(x) + b * log(1.0 - x) - ln_beta(a, b);
    let bt = exp(ln_bt);
    if x < (a + 1.0) / (a + b + 2.0) {
        clamp01(bt * beta_cf(a, b, x) / a)
    } else {
        clamp01(1.0 - bt * beta_cf(b, a, 1.0 - x) / b)
    }
}

/// The Lentz continued fraction for the incomplete beta (A&S 26.5.8).
#[allow(clippy::similar_names, clippy::many_single_char_names)] // Lentz's published notation (aa, c, d, h, qab, ...)
fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    let mut m = 1.0_f64;
    let mut m2 = 2.0_f64;
    for _ in 0..CF_MAX {
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
        m += 1.0;
        m2 += 2.0;
    }
    h
}

/// The error function `erf(x) = 2/√π ∫₀ˣ e^{-t²} dt` via the
/// regularized incomplete gamma: `erf(x) = sign(x)·P(1/2, x²)`.
///
/// Documented accuracy: ~1e-15 relative (measured max 1.1e-15 against
/// mpmath on `[-8, 8]`).
#[must_use]
pub fn erf(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let p = gamma_p(0.5, x * x);
    if x < 0.0 {
        -p
    } else {
        p
    }
}

/// The complementary error function `erfc(x) = 1 - erf(x)`, computed
/// from `Q(1/2, x²)` for `x >= 0` so the tail keeps relative accuracy.
///
/// Documented accuracy: ~1e-14 relative (measured max 7.4e-15 against
/// mpmath on `[-8, 8]`).
#[must_use]
pub fn erfc(x: f64) -> f64 {
    let t = x * x;
    if x >= 0.0 {
        gamma_q(0.5, t)
    } else {
        1.0 + gamma_p(0.5, t)
    }
}
