# REQUIREMENTS.md — num-timeseries

Proof tiers for the time-series estimators (ADR-0026). The documented
contract: every function is total on caller-supplied slices - invalid
input (too short, non-finite, zero variance, length mismatch) yields an
empty vector or `None`, never a panic - and the accuracy claims below
are measured, not asserted.

## Estimator conventions

| Kernel | Convention | Minimum length | Failure mode |
|---|---|---|---|
| `acf` | biased `gamma_k / gamma_0`, `gamma_k = (1/n) sum (x_t - m)(x_{t-k} - m)` | 2 | empty on non-finite or zero variance |
| `pacf` | Durbin-Levinson reflection coefficients on `acf` | 2 | truncated at a non-positive recursion denominator; empty when `acf` is |
| `hurst` | least-squares slope of `ln R/S` on `ln w`, power-of-two windows 8..=n/2 | 32 | `None` below the minimum or with < 2 usable window sizes |
| `garch11_fit` | Gaussian quasi-likelihood, variance-targeted grid + pattern search | 50 | `None` on non-positive sample variance or non-convergence |
| `engle_granger` | QR OLS of `y` on `[1, x]`, ADF (no deterministic term) on the residual | 20 | `None` on rank-deficient design or singular ADF regression |
| `kalman_scalar` | local-level filter, `x_0 = y_0`, `P_0 = r` | 1 | empty on non-finite input, `q < 0` or `r <= 0` |

## Property tier (property tests, `tests/props.rs` + `tests/oracle.rs`)

Sampled in CI (`rust-kit` quality job). Oracles in `tests/oracle.rs`
are independent formulations: the expanded-moments correlation sum and
a hand-computed 4-point acf; the Yule-Walker linear solve (num-linalg
Gaussian elimination) checked against the Levinson recursion at every
order; Brownian increments (H ~ 0.5), their random-walk partial sums
(H > 0.6) and an alternating series (H < 0.3); parameter recovery on a
simulated GARCH(1,1) series with known parameters; a constructed
cointegrated pair (slope recovered, ADF strongly negative); and
hand-computed two- and three-step Kalman recursions.

Measured tolerances (documented in the tests):

| Claim | Tolerance |
|---|---|
| GARCH recovery, n = 4000 (omega 0.05, alpha 0.1, beta 0.85) | alpha ±0.08, beta ±0.12, omega ±0.05 |
| Engle-Granger slope, constructed pair (beta = 2.0, n = 500) | ±0.05; `adf_stat < -3`, `p < 0.01` |
| Hurst, iid Gaussian increments, n = 4096 | within 0.08 of 0.5 |
| PACF vs Yule-Walker solve, n = 300, orders 1..=8 | 1e-9 |
| ACF vs expanded-moments oracle, n = 200, lags 1..=10 | 1e-10 |
| Kalman vs hand computation | 1e-12 |

Measured GARCH recovery error across three simulation seeds
(31/32/33): `|alpha - 0.1| <= 0.021`, `|beta - 0.85| <= 0.038`,
`|omega - 0.05| <= 0.026` - the assertions keep a 2-4x margin over the
measurement.

Properties: `acf[0] == 1` exactly and `|acf[k]| <= 1`; `pacf[0] == 1`
and `|pacf[k]| <= 1`; a `Some` GARCH fit is positive with
`alpha + beta < 1`; Kalman states stay inside the running min/max of
the observations (convex combination) and track the series as `r -> 0`;
`engle_granger` outputs are finite with `p_value` in `[0, 1]`.

## Model-checking tier (kani, `src/verify.rs`)

Guard math only: the length/domain decisions are exhaustive over
symbolic inputs (concrete buffers, symbolic values). Verified with
cargo-kani 0.67.0; rerun via `cargo kani` from the crate directory.

| ID | Property | Harness | Result |
|---|---|---|---|
| P1 | the lag clamp is exactly `min(max_lag, n - 1)` above two points, `None` below | `lag_bound_guards` | VERIFIED |
| P2 | empty series yield empty acf/pacf for every `max_lag` | `acf_pacf_empty_slice_is_empty` | VERIFIED |
| P3 | a series shorter than 32 is refused by `hurst` | `hurst_short_series_is_none` | VERIFIED |
| P4 | a series shorter than 50 is refused by `garch11_fit` | `garch_short_series_is_none` | VERIFIED |
| P5 | mismatched lengths and short series are refused by `engle_granger` | `engle_granger_shape_guards` | VERIFIED |
| P6 | out-of-domain `q`/`r` and non-finite observations are refused by `kalman_scalar` | `kalman_domain_guards` | VERIFIED |

**FP posture (tier split, recorded explicitly).** The estimator
internals - correlation sums, the Levinson recursion, the R/S
regression, the GARCH likelihood, the ADF regression, the Kalman
covariance recursion - are long floatbv pipelines; CBMC does not
converge on them (the same wall num-linalg and num-stats document), so
their claims stay at the property tier above. The harnesses here cross
only the guards.

## Lean tier

Not claimed. The guard decisions are `f64` comparisons, and the
numeric claims live at the property tier by the documented CBMC wall.

## Measurement tier

| Crate | Tier | Why | MS items N/A |
|---|---|---|---|
| num-timeseries | T2 | Numeric kernels; correctness risk, no runtime service | MS-6 (no service or deployment to attach percentile budgets to), MS-7 (not distributed as a binary), MS-12 (no telemetry or sampling estimators) |

All items not listed N/A apply at the T2 column of the measurement
standard (MS-1 is this declaration; gating where the column marks G,
advisory where it marks A).

Deterministic iai counters (valgrind, ADR-0022; inputs black-boxed):

| Bench | Instructions | Estimated cycles |
|---|---|---|
| `acf`, 512 points, max_lag 32 | 148,445 | 185,795 |
| `garch11_fit`, 256 points | 13,349,880 | 14,622,758 |
