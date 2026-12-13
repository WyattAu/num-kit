//! Scalar local-level Kalman filter.

use alloc::vec::Vec;

/// Scalar local-level Kalman filter of `y`.
///
/// State: `x_t = x_{t-1} + w_t`, `w_t ~ N(0, q)`; observation:
/// `y_t = x_t + v_t`, `v_t ~ N(0, r)`. Initialized at `x_0 = y_0` with
/// covariance `P_0 = r`; each step predicts `P = P + q` and updates
/// with gain `K = P / (P + r)`, `x = x + K (y_t - x)`, `P = (1 - K) P`.
/// The output is the filtered state at each observation.
///
/// Every filtered state is a convex combination of the observations
/// seen so far (the gain lies in `(0, 1)`), so `out[t]` is bounded by
/// the running min/max of `y`; `q = 0` gives the running-mean-like
/// limit and `r -> 0` tracks `y`.
///
/// Returns an empty vector when `y` is empty, an entry is non-finite,
/// when `q` is not finite or negative, or when `r` is not finite or not
/// positive.
#[must_use]
#[allow(clippy::many_single_char_names)] // y/q/r/x/p are the filter's state-space names
pub fn kalman_scalar(y: &[f64], q: f64, r: f64) -> Vec<f64> {
    if y.is_empty()
        || !y.iter().all(|v| v.is_finite())
        || !q.is_finite()
        || q < 0.0
        || !r.is_finite()
        || r <= 0.0
    {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(y.len());
    let mut iter = y.iter();
    let Some(&first) = iter.next() else {
        return Vec::new();
    };
    let mut x = first;
    let mut p = r;
    out.push(x);
    for &obs in iter {
        let p_pred = p + q;
        let gain = p_pred / (p_pred + r);
        x += gain * (obs - x);
        p = (1.0 - gain) * p_pred;
        out.push(x);
    }
    out
}
