//! Engle-Granger cointegration: QR least squares for the cointegrating
//! regression, then an augmented Dickey-Fuller test on the residual.

use alloc::vec;
use alloc::vec::Vec;
use libm::{floor, pow, sqrt};
use num_linalg::{inverse, least_squares};
use num_stats::StudentT;

/// Minimum series length for a cointegration test: the residual ADF
/// regression must keep a positive residual degrees of freedom.
pub const ENGLE_GRANGER_MIN_LEN: usize = 20;

/// Engle-Granger cointegration output for a pair of series.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngleGranger {
    /// OLS slope of `y` on `x` (the cointegrating coefficient).
    pub beta: f64,
    /// ADF t-statistic of the residual (more negative = more likely
    /// stationary, i.e. cointegrated).
    pub adf_stat: f64,
    /// One-sided lower-tail Student-t probability of `adf_stat` at the
    /// ADF residual degrees of freedom - an approximation of the
    /// Dickey-Fuller law (see the crate docs): anti-conservative, so
    /// treat small values as evidence, not as a calibrated size.
    pub p_value: f64,
}

/// Augmented Dickey-Fuller t-statistic (no deterministic term) of
/// `series`, with the lag length from the Schwert rule
/// `floor(4 (n/100)^(2/9))` capped so the regression keeps at least 10
/// observations. Returns `(statistic, residual degrees of freedom)`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
// lengths are far below 2^53; the lag is a small non-negative count
#[allow(clippy::many_single_char_names)] // n/p/m/k are the regression's shape names
#[allow(clippy::indexing_slicing)] // row/column indices are the regression's shape by construction
fn adf(series: &[f64]) -> Option<(f64, f64)> {
    let n = series.len();
    if n < 4 {
        return None;
    }
    let p = (floor(4.0 * pow(n as f64 / 100.0, 2.0 / 9.0)) as usize)
        .min((n - 1) / 4)
        .max(1);
    let m = n - p - 1; // regression rows
    let k = p + 1; // regressors: y_{t-1}, dy_{t-1}, ..., dy_{t-p}
    if m <= k {
        return None;
    }
    let mut a = vec![0.0; m * k];
    let mut b = vec![0.0; m];
    for (row, t) in (p + 1..n).enumerate() {
        b[row] = series[t] - series[t - 1];
        a[row * k] = series[t - 1];
        for j in 1..=p {
            a[row * k + j] = series[t - j] - series[t - j - 1];
        }
    }
    let coef = least_squares(&a, &b, k, m)?;
    let mut ssr = 0.0;
    for row in 0..m {
        let mut fit = 0.0;
        for j in 0..k {
            fit += a[row * k + j] * coef[j];
        }
        let e = b[row] - fit;
        ssr += e * e;
    }
    let df = m - k;
    let sigma2 = ssr / df as f64;
    let mut xtx = vec![0.0; k * k];
    for row in 0..m {
        for r in 0..k {
            for c in 0..k {
                xtx[r * k + c] += a[row * k + r] * a[row * k + c];
            }
        }
    }
    let inv = inverse(&xtx, k)?;
    let var_rho = sigma2 * inv[0];
    if var_rho <= 0.0 || !var_rho.is_finite() {
        return None;
    }
    let stat = coef[0] / sqrt(var_rho);
    if stat.is_finite() {
        Some((stat, df as f64))
    } else {
        None
    }
}

/// Engle-Granger cointegration test for `y` and `x`.
///
/// Step 1: OLS of `y` on `[1, x]` by Householder QR
/// ([`num_linalg::least_squares`]); `beta` is the slope. Step 2: the
/// augmented Dickey-Fuller regression on the residual `y - a - beta x`
/// (no deterministic term, lag length from the Schwert rule as in
/// `adf`). The t-statistic on the residual's lagged level is
/// `adf_stat`, and `p_value` is its one-sided Student-t lower tail
/// with the ADF residual degrees of freedom.
///
/// The p-value is an *approximation*: under the null of no
/// cointegration the statistic follows the Engle-Granger
/// Dickey-Fuller law, which has a heavier left tail than Student-t, so
/// the t-based p-value is anti-conservative (it rejects too often at
/// any nominal size). Published Engle-Granger critical values should
/// gate decisions; `p_value` is a monotone severity score.
///
/// Returns `None` when the lengths differ, when `y.len() <
/// ENGLE_GRANGER_MIN_LEN`, when an entry is non-finite, when `x` is
/// constant (rank-deficient design), or when the ADF regression is
/// singular.
#[must_use]
#[allow(clippy::cast_precision_loss)] // a slice length is far below 2^53
pub fn engle_granger(y: &[f64], x: &[f64]) -> Option<EngleGranger> {
    let n = y.len();
    if n != x.len()
        || n < ENGLE_GRANGER_MIN_LEN
        || !y.iter().all(|v| v.is_finite())
        || !x.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let mut design = Vec::with_capacity(n * 2);
    for &xi in x {
        design.push(1.0);
        design.push(xi);
    }
    let coef = least_squares(&design, y, 2, n)?;
    let alpha = *coef.first()?;
    let beta = *coef.get(1)?;
    let resid: Vec<f64> = y
        .iter()
        .zip(x)
        .map(|(&yi, &xi)| yi - alpha - beta * xi)
        .collect();
    let (adf_stat, df) = adf(&resid)?;
    let p_value = StudentT::new(df)?.cdf(adf_stat);
    if !p_value.is_finite() {
        return None;
    }
    Some(EngleGranger {
        beta,
        adf_stat,
        p_value,
    })
}
