//! Kani verification harnesses (A3 proof tier, model checking).
//!
//! Guard math only: the length/domain decisions every estimator makes
//! before entering its floating-point pipeline are checked
//! exhaustively over symbolic inputs (concrete buffers with symbolic
//! values). Run with `cargo kani` from the crate directory; verdicts
//! are recorded in REQUIREMENTS.md.
//!
//! Floating-point posture (the documented CBMC wall): the estimator
//! internals - correlation sums, the Levinson recursion, the R/S
//! regression, the GARCH likelihood, the ADF regression, the Kalman
//! covariance recursion - are long floatbv pipelines that do not
//! converge under SAT solving, so their claims stay at the property
//! tier (`tests/oracle.rs`, `tests/props.rs`). The harnesses here only
//! cross the guards: comparisons and integer clamps, no arithmetic on
//! symbolic floats.
#![allow(dead_code)]

use crate::{
    acf, engle_granger, garch11_fit, hurst, kalman_scalar, pacf, ENGLE_GRANGER_MIN_LEN,
    GARCH_MIN_LEN, HURST_MIN_LEN,
};

/// The lag clamp is exactly `min(max_lag, n - 1)` above two points and
/// refuses shorter series - the integer decision `acf`/`pacf` make
/// before any arithmetic.
#[kani::proof]
fn lag_bound_guards() {
    let n: usize = kani::any();
    let max_lag: usize = kani::any();
    kani::assume(n < 8);
    kani::assume(max_lag < 8);
    let got = crate::lag_bound(n, max_lag);
    if n < 2 {
        assert!(got.is_none());
    } else {
        assert_eq!(got, Some(max_lag.min(n - 1)));
    }
}

/// An empty series yields an empty acf/pacf for every `max_lag`; the
/// early return happens before any arithmetic.
#[kani::proof]
fn acf_pacf_empty_slice_is_empty() {
    let max_lag: usize = kani::any();
    assert!(acf(&[], max_lag).is_empty());
    assert!(pacf(&[], max_lag).is_empty());
}

/// A series shorter than [`HURST_MIN_LEN`] is refused, whatever the
/// values: the length check precedes the R/S arithmetic.
#[kani::proof]
fn hurst_short_series_is_none() {
    let x: [f64; HURST_MIN_LEN - 1] = kani::any();
    assert!(hurst(&x).is_none());
}

/// A series shorter than [`GARCH_MIN_LEN`] is refused, whatever the
/// values: the length check precedes the likelihood.
#[kani::proof]
fn garch_short_series_is_none() {
    let x: [f64; GARCH_MIN_LEN - 1] = kani::any();
    assert!(garch11_fit(&x).is_none());
}

/// Mismatched lengths and short series are refused before the
/// regression.
#[kani::proof]
fn engle_granger_shape_guards() {
    let y: [f64; 3] = kani::any();
    let x: [f64; 2] = kani::any();
    assert!(engle_granger(&y, &x).is_none());
    let s: [f64; ENGLE_GRANGER_MIN_LEN - 1] = kani::any();
    assert!(engle_granger(&s, &s).is_none());
}

/// Out-of-domain noise variances and non-finite observations are
/// refused with an empty output before the covariance recursion; an
/// empty series is empty.
#[kani::proof]
#[kani::unwind(5)]
fn kalman_domain_guards() {
    let invalids = [0.0_f64, -1.0, f64::NAN, f64::INFINITY];
    for &r in &invalids {
        assert!(kalman_scalar(&[1.0], 0.5, r).is_empty());
    }
    assert!(kalman_scalar(&[1.0], f64::NAN, 1.0).is_empty());
    assert!(kalman_scalar(&[1.0], -0.5, 1.0).is_empty());
    assert!(kalman_scalar(&[], 0.5, 1.0).is_empty());
    assert!(kalman_scalar(&[f64::NAN], 0.5, 1.0).is_empty());
}
