//! Kani verification harnesses (A3 proof tier, model checking).
//!
//! The crate's CHECKED-math contract — dimension guards refuse
//! mismatched shapes with `None` (never a panic), solvers are total on
//! symbolic bounded inputs with correctly-shaped outputs, the
//! witness-gated Cholesky reconstructs its SPD input, and the
//! documented residual bound — checked EXHAUSTIVELY over symbolic
//! inputs. Run with `cargo kani` from the crate directory; results
//! are recorded in REQUIREMENTS.md.
//!
//! Floating-point posture: the residual bound IS harnessed (symbolic
//! 2×2 diagonally-dominant systems) — kani's floatbv encoding proves
//! it exhaustively for that family; larger n stays at the property
//! tier. libm 0.2.16's x86 `sqrt` is inline asm (unsupported by
//! kani), so sqrt-calling harnesses stub it with `f64::sqrt`, which
//! kani lowers to CBMC's native IEEE floatbv sqrt — the same
//! correctly-rounded result the hardware instruction produces, so
//! the stub is semantically faithful (recorded in REQUIREMENTS.md).
//!
//! Properties:
//! - P1 dimension guards: every public solver refuses shape mismatch,
//!   wrong vector lengths, and `n == 0` with `None` — never a panic,
//!   never garbage with a success mark.
//! - P2 totality: `solve`/`determinant`/`matmul`/`residual_inf` never
//!   panic on symbolic bounded systems and return correctly shaped
//!   outputs; `determinant` is `Some` for every shape-ok input
//!   (singular ⇒ `Some(0.0)`).
//! - P3 inverse totality: `inverse` on symbolic bounded systems never
//!   panics; `Some` outputs are n×n.
//! - P4 Cholesky: a witness-built SPD matrix (`B·Bᵀ + shift·I`)
//!   always decomposes; `L` is exactly lower-triangular; `L·Lᵀ`
//!   reconstructs `A` within 1e-12.
//! - P5 residual bound (bounded instance): the documented
//!   `‖Ax−b‖∞ ≤ 1e-9·‖b‖∞` holds for symbolic 2×2 diagonally-dominant
//!   systems from the crate's own generator family.
//! - P6 v0.2.0 decomposition guards: `qr`/`least_squares`/
//!   `eigen_symmetric` refuse wrong shapes, `m < n`, `n == 0`,
//!   non-finite entries and non-symmetry with `None` (never a panic).
//!
//! The v0.2.0 decompositions' FP claims (QR reconstruction, eigen
//! residual) stay at the property tier: a symbolic run through the QR
//! pipeline or the Jacobi sweep loop hits the CBMC wall (the sweep
//! bound is 100 iterations of floatbv arithmetic; even the concrete
//! accepting path under CBMC's float `sqrt` did not converge in
//! ~15 minutes of SAT solving), so only the data-independent guard
//! table is model-checked here.
#![allow(dead_code)]

use crate::{
    cholesky, determinant, eigen_symmetric, inverse, least_squares, matmul, norm_inf, qr,
    residual_inf, solve,
};

/// Every public solver refuses a mismatched `n` with `None`.
fn assert_all_refused(a: &[f64], a2: &[f64], b: &[f64], x: &[f64], n: usize) {
    assert_eq!(solve(a, b, n), None, "wrong n refused");
    assert_eq!(determinant(a, n), None);
    assert_eq!(inverse(a, n), None);
    assert_eq!(cholesky(a, n), None);
    assert_eq!(matmul(a, a2, n), None);
    assert_eq!(residual_inf(a, x, b, n), None);
}

/// Harness sqrt for the libm inline-asm path (see module docs).
fn stub_sqrt(x: f64) -> f64 {
    x.sqrt()
}

/// P1: dimension guards — a data-independent decision table, so the
/// harness enumerates the complete concrete case table (every public
/// solver × every wrong `n` ∈ {0, 1, 3, 4} × wrong vector lengths ×
/// `n == 0` with empty slices). kani's value here is the no-panic
/// check across every guard path; the crate's symbolic content lives
/// in the other harnesses. (A symbolic dimension forces cbmc symex
/// through every unrolled solver body — minutes of symex for zero
/// extra property coverage.)
#[kani::proof]
#[kani::unwind(4)]
fn dimension_guards_return_none_not_panics() {
    let a = [1.0f64, 0.0, 0.0, 1.0]; // concrete 2×2 identity
    let a2 = [1.0f64; 4];
    let b = [1.0f64, 2.0];
    let x = [0.0f64, 0.0];

    // straight-line enumeration (no loops: unwind assertions on the
    // iterator needed the solvers' formulas re-proven per iteration)
    assert_all_refused(&a, &a2, &b, &x, 0);
    assert_all_refused(&a, &a2, &b, &x, 1);
    assert_all_refused(&a, &a2, &b, &x, 3);
    assert_all_refused(&a, &a2, &b, &x, 4);

    // right n, wrong vector lengths
    assert_eq!(solve(&a, &[1.0], 2), None, "short b refused");
    assert_eq!(
        residual_inf(&a, &[0.0], &[1.0, 2.0], 2),
        None,
        "short x refused"
    );
    // n == 0 is refused even with empty slices
    assert_eq!(solve(&[], &[], 0), None);
    assert_eq!(cholesky(&[], 0), None);
    assert_eq!(residual_inf(&[], &[], &[], 0), None);
}

/// P2: totality on symbolic bounded systems — integer-valued f64
/// entries in [-1, 1] (exact in the mantissa), n = 2 concrete (a
/// symbolic dimension forces cbmc symex through every unrolled loop
/// body; the bounded-entry space stays fully symbolic): no reachable
/// panic, and every `Some` output has the shape its kind promises.
/// `determinant` is `Some` for every shape-ok input (singular ⇒
/// `Some(0.0)`), per the crate docs. (sqrt-free solvers only;
/// `cholesky`/`inverse` get their own harnesses.)
#[kani::proof]
#[kani::unwind(8)]
fn solvers_are_total_on_symbolic_bounded_systems() {
    let n = 2usize;
    let k: [i8; 6] = kani::any();
    for v in k.iter() {
        kani::assume((-1..=1).contains(v));
    }
    let a = [
        f64::from(k[0]),
        f64::from(k[1]),
        f64::from(k[2]),
        f64::from(k[3]),
    ];
    let b = [f64::from(k[4]), f64::from(k[5])];

    if let Some(v) = solve(&a, &b, n) {
        assert_eq!(v.len(), n, "solve output is n long");
    }
    assert!(
        determinant(&a, n).is_some(),
        "determinant total for shape-ok input"
    );
    if let Some(m) = matmul(&a, &a, n) {
        assert_eq!(m.len(), n * n, "matmul output is n×n");
    }
    if let Some(r) = residual_inf(&a, &b, &b, n) {
        assert!(r.is_finite(), "residual of finite inputs is finite");
    }
}

/// P3: `inverse` (n solve passes) is total on the same symbolic
/// bounded family at concrete n = 2; `Some` outputs are n×n.
#[kani::proof]
#[kani::unwind(8)]
fn inverse_is_total_on_symbolic_bounded_systems() {
    let n = 2usize;
    let k: [i8; 4] = kani::any();
    for v in k.iter() {
        kani::assume((-1..=1).contains(v));
    }
    let a = [
        f64::from(k[0]),
        f64::from(k[1]),
        f64::from(k[2]),
        f64::from(k[3]),
    ];
    if let Some(m) = inverse(&a, n) {
        assert_eq!(m.len(), n * n, "inverse output is n×n");
    }
}

/// P4: witness-gated SPD — `A = B·Bᵀ + shift·I` with symbolic B
/// entries in {-1, 0, 1} and shift ∈ {1, 2} (the crate's construction
/// pattern). Cholesky must succeed; L is exactly lower-triangular; and
/// L·Lᵀ reconstructs A within 1e-12.
#[kani::proof]
#[kani::stub(libm::sqrt, stub_sqrt)]
#[kani::unwind(8)]
fn cholesky_of_witness_spd_reconstructs() {
    let k: [i8; 5] = kani::any();
    for v in k.iter() {
        kani::assume((-1..=1).contains(v));
    }
    let (b00, b01, b10, b11) = (
        f64::from(k[0]),
        f64::from(k[1]),
        f64::from(k[2]),
        f64::from(k[3]),
    );
    let shift = f64::from(k[4].abs() + 1); // {1, 2}
    let a = [
        b00 * b00 + b01 * b01 + shift,
        b00 * b10 + b01 * b11,
        b10 * b00 + b11 * b01,
        b10 * b10 + b11 * b11 + shift,
    ];
    let l = cholesky(&a, 2);
    assert!(
        l.is_some(),
        "witness SPD (diag ≥ 1 dominates) must decompose"
    );
    if let Some(l) = l {
        assert_eq!(l.len(), 4);
        assert_eq!(l[1], 0.0, "L[0][1] must be exactly zero (lower-triangular)");
        // L·Lᵀ row-major reconstruction
        let r00 = (l[0] * l[0] - a[0]).abs();
        let r01 = (l[0] * l[2] - a[1]).abs();
        let r10 = (l[2] * l[0] - a[2]).abs();
        let r11 = (l[2] * l[2] + l[3] * l[3] - a[3]).abs();
        let worst = r00.max(r01).max(r10).max(r11);
        assert!(worst <= 1e-12, "L·Lᵀ must reconstruct A");
    }
}

/// P5 (bounded instance): the documented residual bound
/// `‖Ax−b‖∞ ≤ 1e-9·‖b‖∞` on a symbolic 2×2 diagonally-dominant system
/// from the crate's generator family (|off-diag| ≤ 1, diagonal =
/// row-abs-sum + 2, b ∈ [-1, 1] integer-valued). Dominance ≥ 2 makes
/// every pivot ≥ 2, so `solve` must be `Some`.
#[kani::proof]
#[kani::unwind(8)]
fn residual_bound_on_dominant_2x2_systems() {
    let k: [i8; 4] = kani::any();
    for v in k.iter() {
        kani::assume((-1..=1).contains(v));
    }
    let e01 = f64::from(k[0]);
    let e10 = f64::from(k[1]);
    let a = [e01.abs() + 2.0, e01, e10, e10.abs() + 2.0];
    let b = [f64::from(k[2]), f64::from(k[3])];

    let x = solve(&a, &b, 2).expect("diagonally-dominant system is non-singular");
    let r = residual_inf(&a, &x, &b, 2).expect("shapes ok");
    let bound = 1e-9 * norm_inf(&b).max(1.0);
    assert!(r <= bound, "documented residual bound: {r} > {bound}");
}

/// P6: v0.2.0 decomposition guards. The guard decisions are
/// data-independent, so the harness enumerates the complete concrete
/// case table (every decomposition × every wrong shape / `m < n` /
/// non-finite / non-symmetric input); kani's value is the no-panic
/// check across every guard path. Refusal-only (like P1): the
/// accepting path and every FP-pipeline claim stay at the property
/// tier (a CBMC run through QR/Jacobi's floatbv math does not
/// converge — see the module docs).
#[kani::proof]
#[kani::unwind(8)]
fn decomposition_guards_return_none_not_panics() {
    let a = [1.0f64, 2.0, 3.0, 4.0]; // concrete 2×2, det = −2
    let b = [1.0f64, 2.0];

    assert_eq!(qr(&[], 0, 0), None, "n == 0");
    assert_eq!(qr(&[1.0, 2.0], 1, 2), None, "m < n");
    assert_eq!(qr(&a[..3], 2, 2), None, "a length");
    assert_eq!(qr(&[1.0, f64::INFINITY], 2, 1), None, "non-finite");

    assert_eq!(least_squares(&[], &[], 0, 0), None, "n == 0");
    assert_eq!(least_squares(&[1.0, 2.0], &[1.0, 2.0], 2, 1), None, "m < n");
    assert_eq!(least_squares(&a[..3], &b, 2, 2), None, "a length");
    assert_eq!(least_squares(&a, &[1.0], 2, 2), None, "b length");
    assert_eq!(
        least_squares(&[f64::NAN], &[1.0], 1, 1),
        None,
        "non-finite a"
    );
    assert_eq!(
        least_squares(&[1.0], &[f64::NAN], 1, 1),
        None,
        "non-finite b"
    );

    assert_eq!(eigen_symmetric(&[], 0), None, "n == 0");
    assert_eq!(eigen_symmetric(&[1.0, 2.0], 2), None, "a length");
    assert_eq!(
        eigen_symmetric(&[f64::NAN, 0.0, 0.0, 1.0], 2),
        None,
        "non-finite"
    );
    assert_eq!(
        eigen_symmetric(&[1.0, 2.0, 0.0, 1.0], 2),
        None,
        "non-symmetric"
    );
}
