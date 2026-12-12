# Changelog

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
