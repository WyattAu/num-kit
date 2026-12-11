# REQUIREMENTS.md — num-linalg

Proof tiers for the dense linear-algebra crate (ADR-0026). The
documented contract — shape guards refuse with `None`, never a panic;
solvers are total on bounded inputs with correctly shaped outputs;
witness-gated Cholesky reconstructs its SPD input; and the accuracy
claim `‖Ax−b‖∞ ≤ 1e-9·‖b‖∞` for diagonally-dominant generated systems —
is claimed at the tiers below (A3 acceptance).

## Property tier (property tests, `tests/props.rs` + `tests/oracle.rs`)

Sampled in CI (`rust-kit` quality job): the residual bound for
diagonally-dominant generated systems at n = 1..=8, Cramer's-rule
oracle agreement for n ≤ 3, Cholesky reconstruction, and the failure
modes (singular ⇒ `None`, never garbage with a success mark).

v0.2.0 decompositions: thin QR reconstruction `A = Q·R` and
orthonormality `QᵀQ = I` for random m×n (m ≤ 6), least-squares
exact-fit residual `‖Ax − b‖∞ ≤ 1e-9·‖b‖∞` and stationarity
`Aᵀ(Ax − b) ≈ 0`, Jacobi eigen residual `‖Av − λv‖∞ ≤ 1e-10·‖A‖∞`,
eigenvector orthonormality and trace preservation at n ≤ 8. The
independent oracles in `tests/oracle.rs` differential-test the same
functions against the normal-equations least-squares solve, the
square-case agreement with `solve`, the analytic 2×2 eigenpairs, and
Gram-matrix (`BᵀB`) eigen residuals. Guard table: wrong shapes,
`m < n`, `n == 0`, non-finite entries, non-symmetry and rank
deficiency are refused with `None` (never a panic).

## Model-checking tier (kani, `src/verify.rs`)

Exhaustive over symbolic inputs. Verified with cargo-kani 0.67.0
(2026-12-03 for P1–P5; P6 added and re-verified 2026-12-10); rerun via
`cargo kani -Z stubbing` from the crate directory (`-Z stubbing`
activates the harness sqrt stub, see the FP posture note).

| ID | Property | Harness | Result |
|---|---|---|---|
| P1 | Dimension guards: every public solver refuses wrong `n` ∈ {0,1,3,4}, wrong vector lengths, and `n == 0` with `None` — never a panic, never garbage with a success mark | `dimension_guards_return_none_not_panics` | VERIFIED (0 of 736 failed; complete concrete case table — the guards are data-independent, so enumeration is exhaustive) |
| P2 | Totality: `solve`/`determinant`/`matmul`/`residual_inf` never panic on symbolic bounded systems (integer-valued f64 entries in [-1,1]) and return correctly shaped outputs; `determinant` is `Some` for every shape-ok input (singular ⇒ `Some(0.0)`) | `solvers_are_total_on_symbolic_bounded_systems` | VERIFIED (0 of 717 failed; symbolic entries, concrete n = 2) |
| P3 | `inverse` totality: no reachable panic on the same symbolic bounded family; `Some` outputs are n×n | `inverse_is_total_on_symbolic_bounded_systems` | VERIFIED (0 of 662 failed; symbolic entries, concrete n = 2) |
| P4 | Cholesky: a witness-built SPD matrix (`B·Bᵀ + shift·I`, symbolic B ∈ {-1,0,1}, shift ∈ {1,2}) always decomposes; `L` is exactly lower-triangular; `‖L·Lᵀ − A‖∞ ≤ 1e-12` | `cholesky_of_witness_spd_reconstructs` | VERIFIED (0 of 709 failed) |
| P5 | Residual bound (bounded instance): `‖Ax−b‖∞ ≤ 1e-9·‖b‖∞` for symbolic 2×2 diagonally-dominant systems from the crate's generator family; dominance ⇒ `solve` is `Some` | `residual_bound_on_dominant_2x2_systems` | VERIFIED (0 of 529 failed; kani's floatbv encoding proves the bound exhaustively for this family) |
| P6 | v0.2.0 decomposition guards: `qr`/`least_squares`/`eigen_symmetric` refuse wrong shapes, `m < n`, `n == 0`, non-finite entries and non-symmetry with `None` — never a panic (refusal-only; the accepting path is property-tier) | `decomposition_guards_return_none_not_panics` | VERIFIED (complete concrete case table — the guards are data-independent, so enumeration is exhaustive) |

**FP posture (tier split, recorded explicitly).** The documented
residual bound is verified exhaustively only for the symbolic 2×2
diagonally-dominant instance (P5); larger n stays at the property tier
(P-tier, n = 1..=8 sampled) — floating-point SMT over the full
elimination pipeline does not scale past the small instance.
`libm` 0.2.16's x86 `sqrt` is inline assembly (unsupported by kani),
so the sqrt-calling harnesses stub it with `f64::sqrt`, which kani
lowers to CBMC's native IEEE floatbv `sqrt` — the same correctly
rounded result the hardware instruction produces; the stub is
semantically faithful. Bounds for model checking: matrices 2×2,
integer-valued entries in [-1, 2], loops unrolled ≤ 8.

The v0.2.0 decompositions' FP claims (`qr` reconstruction,
`least_squares` residual, `eigen_symmetric` residual) stay at the
property tier by the same wall: a CBMC run through Householder QR or
the 100-sweep Jacobi loop is floatbv arithmetic over a much longer
pipeline. Even the concrete accepting path under CBMC's float `sqrt`
did not converge in ~15 minutes of SAT solving (1.7M variables, killed
2026-12-10), so P6 is refusal-only and no FP harness is claimed.

## Lean tier

Not claimed. The shape guards are linear `usize` reasoning the
`shape_ok` form makes trivially sound at the Rust level, and the
numeric claims are floatbv statements Lean's reals would restate
differently. Claim it only if a cross-crate theorem (e.g. plychart's
solver substitution) needs it.

## Measurement tier

| Crate | Tier | Why | MS items N/A |
|---|---|---|---|
| num-linalg | T2 | Dense linear algebra; numeric correctness risk, no runtime service | MS-6 (no service or deployment to attach percentile budgets to), MS-7 (not distributed as a binary), MS-12 (no telemetry or sampling estimators) |

All items not listed N/A apply at the T2 column of the measurement
standard (MS-1 is this declaration; gating where the column marks G,
advisory where it marks A).
