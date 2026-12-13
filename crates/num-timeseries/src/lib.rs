//! Time-series estimators with property-tested accuracy bounds.
//!
//! v0.1.0 scope: the estimators quant research re-derives most often -
//! the autocorrelation function ([`acf`]) and the partial
//! autocorrelation function ([`pacf`], by the Durbin-Levinson
//! recursion), the Hurst exponent by rescaled-range analysis
//! ([`hurst`]), GARCH(1,1) maximum likelihood ([`garch11_fit`]),
//! Engle-Granger cointegration ([`engle_granger`]) and a scalar
//! local-level Kalman filter ([`kalman_scalar`]).
//!
//! **Estimator contracts.** Each estimator documents its convention,
//! its minimum sample size and its failure mode, and the claims are
//! measured in `tests/oracle.rs` / `tests/props.rs` against independent
//! formulations (direct correlation sums, the Yule-Walker solve,
//! Brownian synthetics, simulated GARCH with known parameters, a
//! constructed cointegrated pair, and a hand-computed Kalman step).
//!
//! - `acf` is the biased estimator `gamma_k / gamma_0` with
//!   `gamma_k = (1/n) sum_t (x_t - m)(x_{t-k} - m)`: `acf[0] == 1`
//!   exactly and `|acf[k]| <= 1` by Cauchy-Schwarz.
//! - `pacf` is the Durbin-Levinson reflection-coefficient sequence,
//!   truncated at the first lag whose recursion denominator is not
//!   positive.
//! - `hurst` is the least-squares slope of `ln R/S` on `ln window`
//!   over power-of-two windows from 8 to `n/2`; `None` below 32
//!   points.
//! - `garch11_fit` maximizes the Gaussian quasi-likelihood by a
//!   documented grid plus pattern-search refinement; `None` below 50
//!   points or on non-convergence.
//! - `engle_granger` regresses `y` on `[1, x]` by QR least squares and
//!   runs the augmented Dickey-Fuller regression on the residual; the
//!   p-value is the Student-t lower tail at the regression's residual
//!   degrees of freedom (a documented approximation of the
//!   Dickey-Fuller law, anti-conservative in the left tail).
//! - `kalman_scalar` is the local-level filter with `x_0 = y_0` and
//!   `P_0 = r`; every filtered state is a convex combination of the
//!   observations seen so far.
//!
//! **Failure mode:** every function is total on caller-supplied
//! slices - invalid input (too short, non-finite, zero variance,
//! length mismatch) yields an empty vector or `None`, never a panic.
//!
//! Hot path contract: no panics, no `unsafe`, `no_std` + `libm`;
//! allocation only in returned vectors and bounded working storage.

#![no_std]

extern crate alloc;

mod coint;
mod garch;
mod kalman;

#[cfg(kani)]
mod verify;

pub use coint::{engle_granger, EngleGranger, ENGLE_GRANGER_MIN_LEN};
pub use garch::{garch11_fit, GarchParams, GARCH_MIN_LEN};
pub use kalman::kalman_scalar;

use alloc::vec;
use alloc::vec::Vec;
use libm::{log, sqrt};

/// Minimum series length for a Hurst estimate: the two smallest R/S
/// window sizes (8 and 16) must both fit, so the log-log regression
/// has at least two points.
pub const HURST_MIN_LEN: usize = 32;

/// Smallest R/S window, in observations.
const HURST_MIN_WINDOW: usize = 8;

/// Whether every entry is finite.
fn all_finite(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite())
}

/// Arithmetic mean; the caller guarantees a non-empty slice.
#[allow(clippy::cast_precision_loss)] // a slice length is far below 2^53
fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// The largest usable lag for a series of length `n`: `None` below two
/// points, else `min(max_lag, n - 1)`.
fn lag_bound(n: usize, max_lag: usize) -> Option<usize> {
    if n < 2 {
        None
    } else {
        Some(max_lag.min(n - 1))
    }
}

/// Autocorrelation function of `x` at lags `0..=min(max_lag, n - 1)`.
///
/// The biased (divide by `n`) sample estimator:
/// `rho_k = gamma_k / gamma_0` with
/// `gamma_k = (1/n) sum_{t=k}^{n-1} (x_t - m)(x_{t-k} - m)` and `m`
/// the sample mean. `out[0]` is exactly `1.0`; `|out[k]| <= 1` holds
/// by Cauchy-Schwarz.
///
/// Returns an empty vector when `x.len() < 2`, when any entry is
/// non-finite, or when the variance is zero (the acf is undefined).
#[must_use]
#[allow(clippy::cast_precision_loss)] // a slice length is far below 2^53
pub fn acf(x: &[f64], max_lag: usize) -> Vec<f64> {
    let Some(kmax) = lag_bound(x.len(), max_lag) else {
        return Vec::new();
    };
    if !all_finite(x) {
        return Vec::new();
    }
    let n = x.len();
    let m = mean(x);
    let gamma0 = x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / n as f64;
    if gamma0 <= 0.0 || !gamma0.is_finite() {
        return Vec::new();
    }
    let mut out = vec![0.0; kmax + 1];
    for (k, o) in out.iter_mut().enumerate() {
        if k == 0 {
            *o = 1.0;
            continue;
        }
        let gamma = x
            .iter()
            .skip(k)
            .zip(x.iter())
            .map(|(&a, &b)| (a - m) * (b - m))
            .sum::<f64>();
        *o = gamma / (n as f64 * gamma0);
    }
    out
}

/// Partial autocorrelation function of `x` at lags `0..=min(max_lag, n - 1)`
/// via the Durbin-Levinson recursion on [`acf`].
///
/// `out[0]` is `1.0` by convention and `out[k]` is the last
/// reflection coefficient `phi_{k,k}` of the order-`k` Yule-Walker
/// solution (the coefficient on `x_{t-k}` in the best linear
/// predictor of `x_t` from the previous `k` values).
///
/// The returned vector is truncated at the first lag where the
/// recursion denominator is not positive or the coefficient is
/// non-finite - the numerical limit of the Levinson recursion on a
/// nearly deterministic acf - and is empty when [`acf`] is empty.
#[must_use]
#[allow(clippy::indexing_slicing)] // k <= kmax = rho.len() - 1 and j < k: the recursion IS the indices
pub fn pacf(x: &[f64], max_lag: usize) -> Vec<f64> {
    let rho = acf(x, max_lag);
    if rho.is_empty() {
        return Vec::new();
    }
    let kmax = rho.len() - 1;
    let mut out = vec![0.0; kmax + 1];
    out[0] = 1.0;
    if kmax == 0 {
        return out;
    }
    // phi[j] = phi_{k,j} at the current order k; `next` is the
    // order-(k+1) row built from it, then swapped in.
    let mut phi = vec![0.0; kmax + 1];
    let mut next = vec![0.0; kmax + 1];
    phi[1] = rho[1];
    out[1] = rho[1];
    for k in 2..=kmax {
        let mut num = rho[k];
        let mut den = 1.0;
        for j in 1..k {
            num -= phi[j] * rho[k - j];
            den -= phi[j] * rho[j];
        }
        if den <= 0.0 {
            out.truncate(k);
            break;
        }
        let kk = num / den;
        if !kk.is_finite() {
            out.truncate(k);
            break;
        }
        out[k] = kk;
        for j in 1..k {
            next[j] = phi[j] - kk * phi[k - j];
        }
        next[k] = kk;
        core::mem::swap(&mut phi, &mut next);
    }
    out
}

/// Hurst exponent of `x` by rescaled-range (R/S) analysis.
///
/// For each power-of-two window size `w` from `HURST_MIN_WINDOW` (8)
/// up to `n/2`, the series is cut into `floor(n/w)` non-overlapping
/// windows (the remainder is discarded). Within each window the mean
/// is removed, `R` is the range of the cumulative deviation and `S`
/// the population standard deviation; windows with `S == 0` are
/// skipped and the mean `R/S` over the rest is one point. The exponent
/// is the least-squares slope of `ln(R/S)` on `ln(w)` - the standard
/// R/S estimate, unbiased-ish at these sizes and conventionally read
/// as 0.5 for iid noise, above 0.5 for persistent series and below for
/// mean-reverting ones.
///
/// Returns `None` when `x.len() < HURST_MIN_LEN` (32: two window
/// sizes must fit), when an entry is non-finite, or when fewer than
/// two window sizes yield a usable point.
#[must_use]
#[allow(clippy::cast_precision_loss)] // window sizes are far below 2^53
#[allow(clippy::many_single_char_names)] // n/w/R/S/H are the R/S method's names
pub fn hurst(x: &[f64]) -> Option<f64> {
    let n = x.len();
    if n < HURST_MIN_LEN || !all_finite(x) {
        return None;
    }
    let mut log_w: Vec<f64> = Vec::new();
    let mut log_rs: Vec<f64> = Vec::new();
    let mut w = HURST_MIN_WINDOW;
    while w <= n / 2 {
        let mut rs_sum = 0.0;
        let mut count = 0usize;
        for chunk in x.chunks_exact(w) {
            let m = mean(chunk);
            let mut sq = 0.0;
            let mut cum = 0.0;
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &v in chunk {
                let d = v - m;
                sq += d * d;
                cum += d;
                lo = lo.min(cum);
                hi = hi.max(cum);
            }
            let s = sqrt(sq / w as f64);
            let r = hi - lo;
            if s > 0.0 && r > 0.0 && s.is_finite() && r.is_finite() {
                rs_sum += r / s;
                count += 1;
            }
        }
        if count > 0 {
            log_w.push(log(w as f64));
            log_rs.push(log(rs_sum / count as f64));
        }
        w *= 2;
    }
    if log_w.len() < 2 {
        return None;
    }
    let mw = mean(&log_w);
    let mr = mean(&log_rs);
    let mut cov = 0.0;
    let mut var = 0.0;
    for (&a, &b) in log_w.iter().zip(&log_rs) {
        cov += (a - mw) * (b - mr);
        var += (a - mw) * (a - mw);
    }
    if var <= 0.0 {
        return None;
    }
    let h = cov / var;
    if h.is_finite() {
        Some(h)
    } else {
        None
    }
}
