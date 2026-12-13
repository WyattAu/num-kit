//! Property tests: the estimator contracts over seeded random series.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::indexing_slicing)] // fixtures are length-checked builders
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
#![allow(clippy::doc_markdown)] // math prose in test docs
#![allow(clippy::assert_is_empty)] // emptiness IS the asserted contract here

use num_stats::{Normal, SplitMix64};
use num_timeseries::{
    acf, engle_granger, garch11_fit, hurst, kalman_scalar, pacf, GARCH_MIN_LEN, HURST_MIN_LEN,
};

/// Uniform draw in the open unit interval from the test-grade stream.
fn uniform(rng: &mut SplitMix64) -> f64 {
    let u = (rng.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
    u.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON)
}

/// A seeded pseudo-random series of standard normal draws.
fn series(seed: u64, n: usize) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed);
    (0..n)
        .map(|_| {
            Normal::standard()
                .quantile(uniform(&mut rng))
                .expect("u in (0, 1)")
        })
        .collect()
}

/// acf[0] is exactly 1, every lag is bounded by 1 (Cauchy-Schwarz),
/// and the length is min(max_lag, n - 1) + 1.
#[test]
fn acf_contract() {
    for seed in [1u64, 2, 3] {
        for n in [2usize, 3, 10, 64, 257] {
            let x = series(seed, n);
            for max_lag in [0usize, 1, 5, n - 1, n + 10] {
                let a = acf(&x, max_lag);
                assert_eq!(a.len(), max_lag.min(n - 1) + 1);
                assert_eq!(a[0], 1.0);
                for &v in &a[1..] {
                    assert!(v.abs() <= 1.0 + 1e-12, "acf {v} out of [-1, 1]");
                }
            }
        }
    }
}

/// Degenerate series are refused with an empty vector, never NaN.
#[test]
fn acf_refuses_degenerate_series() {
    assert!(acf(&[], 3).is_empty());
    assert!(acf(&[1.0], 3).is_empty());
    assert!(acf(&[2.0; 16], 3).is_empty()); // zero variance
    let mut x = series(4, 32);
    x[7] = f64::NAN;
    assert!(acf(&x, 3).is_empty());
    assert!(pacf(&[], 3).is_empty());
    assert!(pacf(&[2.0; 16], 3).is_empty());
}

/// pacf[0] is 1 and every reflection coefficient is bounded by 1.
#[test]
fn pacf_contract() {
    for seed in [11u64, 12] {
        let x = series(seed, 128);
        for max_lag in [0usize, 1, 4, 16, 127] {
            let p = pacf(&x, max_lag);
            assert_eq!(p[0], 1.0);
            for &v in &p[1..] {
                assert!(v.abs() <= 1.0 + 1e-9, "pacf {v} out of [-1, 1]");
            }
        }
    }
}

/// hurst: refused below the minimum length, finite above it.
#[test]
fn hurst_contract() {
    assert_eq!(hurst(&series(5, HURST_MIN_LEN - 1)), None);
    for n in [HURST_MIN_LEN, 100, 4096] {
        let h = hurst(&series(6, n)).expect("long enough");
        assert!(h.is_finite());
    }
}

/// A GARCH fit is stationary and positive whenever it converges.
#[test]
fn garch_contract() {
    assert_eq!(garch11_fit(&series(7, GARCH_MIN_LEN - 1)), None);
    let x = series(8, 512);
    if let Some(p) = garch11_fit(&x) {
        assert!(p.omega > 0.0 && p.omega.is_finite());
        assert!(p.alpha >= 0.0 && p.beta >= 0.0);
        assert!(p.alpha + p.beta < 1.0, "persistence {}", p.alpha + p.beta);
    }
    let mut bad = series(9, 128);
    bad[3] = f64::INFINITY;
    assert_eq!(garch11_fit(&bad), None);
}

/// engle_granger: shape guards and output ranges.
#[test]
fn engle_granger_contract() {
    let x = series(13, 100);
    let y = series(14, 100);
    assert_eq!(engle_granger(&y, &x[..99]), None);
    assert_eq!(engle_granger(&y[..10], &x[..10]), None);
    if let Some(eg) = engle_granger(&y, &x) {
        assert!(eg.beta.is_finite());
        assert!(eg.adf_stat.is_finite());
        assert!((0.0..=1.0).contains(&eg.p_value));
    }
}

/// The Kalman output has the input length, every state lies in the
/// running min/max (the update is a convex combination), and
/// out-of-domain noise variances are refused.
#[test]
fn kalman_contract() {
    let y = series(15, 64);
    let out = kalman_scalar(&y, 0.2, 1.5);
    assert_eq!(out.len(), y.len());
    let (mut lo, mut hi) = (y[0], y[0]);
    for (t, &v) in out.iter().enumerate() {
        lo = lo.min(y[t]);
        hi = hi.max(y[t]);
        assert!(
            v >= lo - 1e-12 && v <= hi + 1e-12,
            "state {v} outside [{lo}, {hi}]"
        );
    }
    assert!(kalman_scalar(&y, -0.1, 1.0).is_empty());
    assert!(kalman_scalar(&y, 0.1, 0.0).is_empty());
    assert!(kalman_scalar(&y, f64::NAN, 1.0).is_empty());
    assert!(kalman_scalar(&y, 0.1, f64::INFINITY).is_empty());
}

/// The gain limits: with a vanishing observation variance the filter
/// tracks the observations; with a vanishing state variance and a
/// large observation variance it moves slowly toward them.
#[test]
fn kalman_gain_limits() {
    let y = series(16, 32);
    let track = kalman_scalar(&y, 0.5, 1e-12);
    for (t, &v) in track.iter().enumerate() {
        assert!((v - y[t]).abs() < 1e-6, "tracks: {v} vs {}", y[t]);
    }
    let slow = kalman_scalar(&y, 0.0, 1e6);
    assert!((slow[0] - y[0]).abs() < 1e-15);
    assert!((slow[1] - y[0]).abs() < (y[1] - y[0]).abs());
}
