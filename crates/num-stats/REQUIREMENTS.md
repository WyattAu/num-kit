# REQUIREMENTS.md — num-stats

Proof tiers for the distributions crate (ADR-0026). The documented
contract: constructors refuse out-of-domain parameters with `None`
(never a panic); `quantile` refuses `p` outside `(0, 1)` with `None`;
`cdf`/`pdf` are total on every `f64` (NaN in, NaN out; ±∞ mapped to the
0/1 and 0 limits); and the precision claims below are measured, not
asserted.

## Property tier (property tests, `tests/props.rs` + `tests/oracle.rs`)

Sampled in CI (`rust-kit` quality job): monotone cdfs on a 0.05 grid,
quantile roundtrips `cdf(quantile(p)) ≈ p` over 999 probabilities
(tolerance 1e-8 for the t, 1e-9 otherwise), two-sided p-value
identities (`p = 2(1 − cdf)` in the body, `cdf + sf = 1`), pdf
non-negativity, normal/t symmetry, bootstrap determinism, and the guard
table. Oracles in `tests/oracle.rs`: hardcoded published critical
values (standard tables; extended references computed independently
with mpmath 1.4.1 at 50 digits) for all four quantiles and cdfs,
closed-form special cases (Cauchy `t(1)`, `t(2)`, exponential
`chi²(2)`, `F(2, m)`), the Abramowitz-Stegun 7.1.26 erf approximation
as a second normal formulation, and composite-Simpson integration of
each pdf against its cdf increment.

Measured accuracy (differential against mpmath 1.4.1, dps = 50, over
the grids in the prototype recorded in the PR):

| Kernel | Measured bound |
|---|---|
| `ln_gamma` | 1.4e-14 absolute (x ∈ [0.05, 20]) |
| `erf` / `erfc` | 1.1e-15 / 7.4e-15 relative |
| normal `cdf` | 4.6e-16 absolute |
| normal `quantile` | 1e-13 relative |
| t / chi² / F `cdf` | 3.9e-15 / 1.5e-14 / 4.9e-15 absolute |
| t / chi² / F `quantile` | 5e-13 relative in the body; ~1e-9 relative in the far tail (cdf f64 resolution); t median exact at p = 0.5, ~1e-7 absolute beside it |

## Model-checking tier (kani, `src/verify.rs`)

Guard math only: the parameter-validation decisions are exhaustive over
symbolic inputs. Verified with cargo-kani 0.67.0; rerun via
`cargo kani` from the crate directory.

| ID | Property | Harness | Result |
|---|---|---|---|
| P1 | `Normal::new` accepts exactly the finite `(mu, sigma)` with `sigma > 0` | `normal_constructor_guard` | VERIFIED |
| P2 | `StudentT::new` accepts exactly the finite `nu > 0` | `student_t_constructor_guard` | VERIFIED |
| P3 | `ChiSquared::new` accepts exactly the finite `k > 0` | `chi_squared_constructor_guard` | VERIFIED |
| P4 | `FisherF::new` accepts exactly the finite `d1, d2 > 0` | `fisher_f_constructor_guard` | VERIFIED |
| P5 | every `quantile` refuses `p` outside `(0, 1)` with `None` (NaN and ±∞ included) | `quantile_guards_refuse_out_of_domain` | VERIFIED |
| P6 | `resample` accepts a symbolic index iff in bounds; length mismatch refused | `resample_guards_are_bounds_checks` | VERIFIED |
| P7 | empty population and `next_below(0)` are refused | `bootstrap_guards_refuse_empty_population` | VERIFIED |

**FP posture (tier split, recorded explicitly).** The distribution
internals - the incomplete gamma/beta series and continued fractions,
the Newton polish - are long floatbv pipelines; CBMC does not converge
on them (the same wall num-linalg documents for its FP pipelines), so
their claims stay at the property tier above. The harnesses here cross
only the guards: pure comparisons with no arithmetic. Bounds for model
checking: symbolic `f64` parameters, concrete 3-element buffers.

## Lean tier

Not claimed. The guard decisions are `f64` comparisons (floatbv
statements, restated differently over Lean's reals), and the numeric
claims live at the property tier by the documented CBMC wall. Claim it
only if a cross-crate theorem (e.g. plychart's VaR migration) needs it.

## Measurement tier

| Crate | Tier | Why | MS items N/A |
|---|---|---|---|
| num-stats | T2 | Numeric kernels; correctness risk, no runtime service | MS-6 (no service or deployment to attach percentile budgets to), MS-7 (not distributed as a binary), MS-12 (no telemetry or sampling estimators) |

All items not listed N/A apply at the T2 column of the measurement
standard (MS-1 is this declaration; gating where the column marks G,
advisory where it marks A).
