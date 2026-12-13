//! Oracle tests: independent formulations for every estimator.
//!
//! - acf: a hand-computed 4-point vector and the expanded-moments
//!   correlation formula (a different algebraic route to the same
//!   biased estimator).
//! - pacf: the Yule-Walker linear solve (num-linalg) checked against
//!   the Durbin-Levinson recursion at every order.
//! - hurst: Brownian increments (expect ~0.5), their random-walk
//!   partial sums (persistent, > 0.5) and an alternating series
//!   (mean-reverting, < 0.5).
//! - garch: parameter recovery on a simulated series with known
//!   parameters.
//! - engle_granger: a constructed cointegrated pair (beta recovered)
//!   and a spurious pair (no rejection claimed).
//! - kalman: hand-computed two- and three-step filter recursions.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::float_cmp)] // exact identities (acf[0] == 1) are the contract
#![allow(clippy::indexing_slicing)] // fixtures are length-checked builders
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
#![allow(clippy::doc_markdown)] // math prose in test docs
#![allow(clippy::similar_names)] // n/k/t/i/j are the formulas' indices

use num_linalg::solve;
use num_stats::{Normal, SplitMix64};
use num_timeseries::{acf, engle_granger, garch11_fit, hurst, kalman_scalar, pacf, HURST_MIN_LEN};

/// Uniform draw in the open unit interval from the test-grade stream.
fn uniform(rng: &mut SplitMix64) -> f64 {
    let u = (rng.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
    u.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON)
}

/// One standard normal draw.
fn normal(rng: &mut SplitMix64) -> f64 {
    Normal::standard()
        .quantile(uniform(rng))
        .expect("u in (0, 1)")
}

/// `n` iid standard normal draws (the Brownian increments).
fn normal_draws(seed: u64, n: usize) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed);
    (0..n).map(|_| normal(&mut rng)).collect()
}

/// Simulated GARCH(1,1) returns with known parameters (200-point burn
/// in, then `n` points).
fn simulate_garch(seed: u64, n: usize, omega: f64, alpha: f64, beta: f64) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed);
    let mut var = omega / (1.0 - alpha - beta);
    let mut out = Vec::with_capacity(n);
    for _ in 0..(n + 200) {
        let z = normal(&mut rng);
        let r = var.sqrt() * z;
        var = omega + alpha * r * r + beta * var;
        out.push(r);
    }
    out.split_off(200)
}

// ---------------------------------------------------------------- acf

/// Hand-computed acf of [1, 2, 3, 4]: mean 2.5, gamma0 = 1.25,
/// gamma1 = 0.3125, gamma2 = -0.375, gamma3 = -0.5625.
#[test]
fn acf_hand_computed() {
    let got = acf(&[1.0, 2.0, 3.0, 4.0], 3);
    let want = [1.0, 0.25, -0.3, -0.45];
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-15, "got {g}, want {w}");
    }
    // lag bound: max_lag above n - 1 is clamped
    assert_eq!(acf(&[1.0, 2.0, 3.0, 4.0], 99).len(), 4);
    assert_eq!(acf(&[1.0, 2.0, 3.0, 4.0], 0), vec![1.0]);
}

/// The expanded-moments formula is a different algebraic route to the
/// same biased estimator:
/// gamma_k = (1/n)(sum x_t x_{t-k} - m sum x_t - m sum x_{t-k}
///                + (n-k) m^2).
#[test]
fn acf_matches_expanded_moments_oracle() {
    let x = normal_draws(3, 200);
    let n = x.len() as f64;
    let m: f64 = x.iter().sum::<f64>() / n;
    let g0: f64 = x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / n;
    let got = acf(&x, 10);
    for k in 1..=10 {
        let mut sum_xy = 0.0;
        let mut sum_x = 0.0;
        let mut sum_y = 0.0;
        for t in k..x.len() {
            sum_xy += x[t] * x[t - k];
            sum_x += x[t];
            sum_y += x[t - k];
        }
        let gamma = (sum_xy - m * sum_x - m * sum_y + (x.len() - k) as f64 * m * m) / n;
        let want = gamma / g0;
        assert!(
            (got[k] - want).abs() < 1e-10,
            "lag {k}: got {}, want {want}",
            got[k]
        );
    }
}

// ---------------------------------------------------------------- pacf

/// For every order k the recursion's phi_{k,k} equals the last
/// element of the Yule-Walker solve R phi = rho[1..=k] - an independent
/// formulation via num-linalg's Gaussian elimination.
#[test]
fn pacf_matches_yule_walker_solve() {
    let x = normal_draws(5, 300);
    let max_lag = 8;
    let rho = acf(&x, max_lag);
    let got = pacf(&x, max_lag);
    assert_eq!(got.len(), max_lag + 1);
    for k in 1..=max_lag {
        let mut r = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                r[i * k + j] = rho[i.abs_diff(j)];
            }
        }
        let rhs: Vec<f64> = (1..=k).map(|j| rho[j]).collect();
        let phi = solve(&r, &rhs, k).expect("Toeplitz system is non-singular");
        let want = phi[k - 1];
        assert!(
            (got[k] - want).abs() < 1e-9,
            "order {k}: got {}, want {want}",
            got[k]
        );
    }
}

/// An AR(1) process has pacf[1] ~ phi and pacf[k] ~ 0 for k >= 2 (the
/// partial autocorrelation cuts off after the true order).
#[test]
fn pacf_ar1_cutoff() {
    let mut rng = SplitMix64::new(9);
    let phi = 0.6;
    let mut prev = 0.0;
    let mut x = Vec::with_capacity(4000);
    for _ in 0..(4000 + 100) {
        prev = phi * prev + normal(&mut rng);
        x.push(prev);
    }
    x.drain(..100);
    let p = pacf(&x, 8);
    assert!((p[1] - phi).abs() < 0.05, "pacf[1] = {}", p[1]);
    for (k, v) in p.iter().enumerate().skip(2) {
        assert!(v.abs() < 0.08, "pacf[{k}] = {v}");
    }
}

// ---------------------------------------------------------------- hurst

/// R/S on Brownian *increments* (iid noise) is the 0.5 reference.
#[test]
fn hurst_white_noise_near_half() {
    let x = normal_draws(21, 4096);
    let h = hurst(&x).expect("long enough");
    assert!((h - 0.5).abs() < 0.08, "H = {h}");
}

/// The random-walk path (integrated increments) is persistent: R/S
/// should sit well above 0.5.
#[test]
fn hurst_random_walk_is_persistent() {
    let inc = normal_draws(21, 4096);
    let mut level = 0.0;
    let path: Vec<f64> = inc
        .iter()
        .map(|d| {
            level += d;
            level
        })
        .collect();
    let h = hurst(&path).expect("long enough");
    assert!(h > 0.6, "H = {h}");
}

/// An alternating series is strongly mean-reverting.
#[test]
fn hurst_alternating_is_mean_reverting() {
    let x: Vec<f64> = (0..2048)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let h = hurst(&x).expect("long enough");
    assert!(h < 0.3, "H = {h}");
}

/// Length guard: below HURST_MIN_LEN there is no estimate.
#[test]
fn hurst_minimum_length() {
    let x = normal_draws(2, HURST_MIN_LEN - 1);
    assert_eq!(hurst(&x), None);
    let y = normal_draws(2, HURST_MIN_LEN);
    assert!(hurst(&y).is_some());
}

// ---------------------------------------------------------------- garch

/// Parameter recovery on a simulated series with known parameters.
/// Tolerances are the measured QMLE spread at n = 4000 (documented in
/// REQUIREMENTS.md): the likelihood is flat in (alpha, beta) along
/// their sum, so beta is the loose one.
#[test]
fn garch_recovers_known_parameters() {
    let (omega, alpha, beta) = (0.05, 0.1, 0.85);
    let r = simulate_garch(31, 4000, omega, alpha, beta);
    let p = garch11_fit(&r).expect("converges on a stationary GARCH series");
    assert!(p.alpha + p.beta < 1.0);
    assert!((p.alpha - alpha).abs() < 0.08, "alpha = {}", p.alpha);
    assert!((p.beta - beta).abs() < 0.12, "beta = {}", p.beta);
    assert!((p.omega - omega).abs() < 0.05, "omega = {}", p.omega);
}

// ------------------------------------------------------- engle_granger

/// A constructed cointegrated pair: x is a random walk, y = 0.3 + 2x +
/// noise. The slope is recovered and the residual is strongly
/// stationary (a very negative ADF statistic).
#[test]
fn engle_granger_recovers_cointegration() {
    let mut rng = SplitMix64::new(17);
    let mut level = 0.0;
    let mut x = Vec::with_capacity(500);
    let mut y = Vec::with_capacity(500);
    for _ in 0..500 {
        level += normal(&mut rng);
        x.push(level);
        y.push(0.3 + 2.0 * level + 0.5 * normal(&mut rng));
    }
    let eg = engle_granger(&y, &x).expect("well-conditioned regression");
    assert!((eg.beta - 2.0).abs() < 0.05, "beta = {}", eg.beta);
    assert!(eg.adf_stat < -3.0, "adf = {}", eg.adf_stat);
    assert!(eg.p_value < 0.01, "p = {}", eg.p_value);
}

/// Two independent random walks are not cointegrated. The t-based
/// p-value is documented as anti-conservative, so this oracle asserts
/// only the shape of the output on the spurious pair, not a
/// non-rejection: the hard claim lives on the constructed pair above.
#[test]
fn engle_granger_spurious_pair_is_well_formed() {
    let mut rng = SplitMix64::new(23);
    let mut a = 0.0;
    let mut b = 0.0;
    let mut x = Vec::with_capacity(300);
    let mut y = Vec::with_capacity(300);
    for _ in 0..300 {
        a += normal(&mut rng);
        b += normal(&mut rng);
        x.push(a);
        y.push(b);
    }
    if let Some(eg) = engle_granger(&y, &x) {
        assert!(eg.beta.is_finite());
        assert!(eg.adf_stat.is_finite());
        assert!((0.0..=1.0).contains(&eg.p_value));
    }
}

// ---------------------------------------------------------------- kalman

/// Hand-computed local-level recursion, y = [1, 3, 2], q = 0.5,
/// r = 2, x0 = y0 = 1, P0 = 2:
/// step 1: P- = 2.5, K = 5/9, x = 19/9, P = 10/9;
/// step 2: P- = 29/18, K = 29/65, x = 134/65.
#[test]
fn kalman_two_and_three_step_hand_oracle() {
    let got = kalman_scalar(&[1.0, 3.0, 2.0], 0.5, 2.0);
    let want = [1.0, 19.0 / 9.0, 134.0 / 65.0];
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-12, "got {g}, want {w}");
    }
}

/// A constant observation series is a fixed point: the filtered state
/// stays exactly at the constant.
#[test]
fn kalman_constant_series_is_fixed_point() {
    let y = [2.0; 50];
    let got = kalman_scalar(&y, 0.3, 1.7);
    assert_eq!(got.len(), y.len());
    assert!(got.iter().all(|&v| v == 2.0));
}
