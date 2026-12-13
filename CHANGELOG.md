# Changelog

## num-timeseries 0.1.0 (2026-12-12)

New L0 kit crate: the time-series estimators.

- `acf(x, max_lag)` / `pacf(x, max_lag)` - the biased autocorrelation
  function and the Durbin-Levinson partial autocorrelation (truncated
  at the first non-positive recursion denominator).
- `hurst(x)` - R/S analysis over power-of-two windows (8..=n/2),
  least-squares log-log slope; `None` below 32 points.
- `garch11_fit(returns)` - GARCH(1,1) Gaussian quasi-likelihood by a
  variance-targeted grid plus pattern-search refinement
  (`GarchParams { omega, alpha, beta }`, `alpha + beta < 1`);
  `None` below 50 points or on non-convergence.
- `engle_granger(y, x)` - cointegration: QR OLS of `y` on `[1, x]`,
  ADF on the residual, Student-t p-value (`EngleGranger { beta,
  adf_stat, p_value }`; the p-value is a documented approximation of
  the Dickey-Fuller law).
- `kalman_scalar(y, q, r)` - scalar local-level Kalman filter.

Rigor: independent oracles (expanded-moments acf, Yule-Walker solve,
Brownian synthetics, simulated GARCH recovery, constructed
cointegrated pair, hand-computed Kalman steps), property tests over
seeded series, kani guard harnesses, iai acf/GARCH benches. See
`crates/num-timeseries/REQUIREMENTS.md`.

## num-stats 0.1.0 (2026-12-12)

New L0 leaf crate: the distribution and hypothesis toolkit.

- `Normal`, `StudentT`, `ChiSquared`, `FisherF` - each with `pdf`,
  `cdf` and `quantile` (inverse cdf; the t/chi²/F quantiles by
  bisection to a documented relative tolerance, the normal via the
  Acklam rational approximation plus one Newton polish).
- `two_sided_p(t_stat, nu)`, `chi2_sf(x, k)` - hypothesis-test
  p-values from the same kernels (tail-accurate forms).
- `SplitMix64` (test-grade, not cryptographic), `bootstrap_indices`
  and `resample` - deterministic bootstrap resampling with no RNG
  dependency and no allocation.
- `erf`/`erfc` - the error functions behind the normal cdf.

Rigor: hardcoded published table values plus closed-form oracles
(`tests/oracle.rs`), Simpson pdf-vs-cdf integration, monotone/roundtrip
properties, kani guard harnesses, iai cdf/quantile benches. See
`crates/num-stats/REQUIREMENTS.md`.

## num-linalg 0.2.0 (2026-12-10)

Additive: the decompositions quant research uses.

- `qr(a, m, n)` — thin Householder QR: `Q` (m×n, orthonormal columns),
  `R` (n×n, upper triangular), `A = Q·R` for row-major `A` (m×n,
  m ≥ n). `None` on shape mismatch, `m < n`, non-finite input or
  overflow.
- `least_squares(a, b, n, m)` — overdetermined least squares via QR
  (`R·x = Qᵀ·b`). `None` on shape mismatch, `m < n`, non-finite
  input, rank deficiency (zero `R` diagonal) or overflow.
- `eigen_symmetric(a, n)` — symmetric eigendecomposition by cyclic
  Jacobi: eigenvalues sorted descending plus their orthonormal
  eigenvectors. `None` on shape mismatch, non-finite input,
  non-symmetry beyond `1e-12` relative, or non-convergence within 100
  sweeps.

Rigor: normal-equations and analytic-2×2 oracles (`tests/oracle.rs`),
residual/orthonormality property tests, kani guard harnesses, iai
benches. See `crates/num-linalg/REQUIREMENTS.md`.
