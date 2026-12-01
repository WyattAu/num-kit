//! Property tests: residual bounds, oracle agreement (Cramer for
//! small n), Cholesky reconstruction, and failure modes.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::indexing_slicing)] // fixtures are shape-checked builders
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
// fixture values are small integers; f64 mantissa (52 bits) is exact

use num_linalg::{cholesky, determinant, inverse, matmul, residual_inf, solve};

/// Diagonally-dominant system builder: `A[i][i] = Σ|row| + 1` from a
/// random off-diagonal pattern, `b` random. Guarantees non-singularity
/// and a bounded residual (the crate's documented accuracy family).
fn build_dominant_system(seed: u64, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut s = seed | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        // values in [-1, 1]
        ((s >> 32) as f64 / f64::from(u32::MAX)) * 2.0 - 1.0
    };
    let mut a = vec![0.0; n * n];
    for row in 0..n {
        for col in 0..n {
            if row != col {
                a[row * n + col] = next();
            }
        }
    }
    for i in 0..n {
        let row_abs: f64 = (0..n).map(|c| a[i * n + c].abs()).sum();
        a[i * n + i] = row_abs + 1.0;
    }
    let b: Vec<f64> = (0..n).map(|_| next()).collect();
    (a, b)
}

/// The residual bound: `‖Ax − b‖∞ ≤ 1e-9 · ‖b‖∞` for diagonally
/// dominant systems of size 1..=8. This IS the crate's accuracy claim.
#[test]
fn solve_residual_bound_dominant_systems() {
    for n in 1..=8usize {
        for seed in [1u64, 42, 777, 31337] {
            let (a, b) = build_dominant_system(seed, n);
            let x = solve(&a, &b, n).expect("dominant system is non-singular");
            let r = residual_inf(&a, &x, &b, n).expect("shapes ok");
            let bn = b.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            let bound = 1e-9 * bn.max(1.0);
            assert!(r <= bound, "residual {r} > {bound} at n={n} seed={seed}");
        }
    }
}

/// Solve matches Cramer's rule (an independent formulation via
/// permutation expansion) for n <= 3, within 1e-9 relative.
#[test]
fn solve_matches_cramer_small_n() {
    // 2x2: det = ad - cb; x_i via determinant substitution
    let a2 = [3.0, 1.0, 2.0, 4.0];
    let b2 = [5.0, 6.0];
    let x = solve(&a2, &b2, 2).expect("non-singular");
    let det = a2[0] * a2[3] - a2[1] * a2[2];
    let x0_cramer = (b2[0] * a2[3] - a2[1] * b2[1]) / det;
    let x1_cramer = (a2[0] * b2[1] - b2[0] * a2[2]) / det;
    assert!((x[0] - x0_cramer).abs() <= 1e-9 * x0_cramer.abs().max(1.0));
    assert!((x[1] - x1_cramer).abs() <= 1e-9 * x1_cramer.abs().max(1.0));

    // 3x3: Cramer via the cofactor expansion of a 3x3 determinant
    let a3 = [4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0];
    let b3 = [7.0, 9.0, 11.0];
    let x3 = solve(&a3, &b3, 3).expect("non-singular");
    // det by cofactor expansion along the first row
    let minor = |m: &[f64], r: usize, c: usize| -> f64 {
        let mut d = [0.0; 4];
        let mut idx = 0;
        for rr in 0..3 {
            for cc in 0..3 {
                if rr != r && cc != c {
                    d[idx] = m[rr * 3 + cc];
                    idx += 1;
                }
            }
        }
        d[0] * d[3] - d[1] * d[2]
    };
    let det3 = a3[0] * minor(&a3, 0, 0) - a3[1] * minor(&a3, 0, 1) + a3[2] * minor(&a3, 0, 2);
    for i in 0..3usize {
        let mut ai = a3;
        for r in 0..3 {
            ai[r * 3 + i] = b3[r];
        }
        let det_i = ai[0] * minor(&ai, 0, 0) - ai[1] * minor(&ai, 0, 1) + ai[2] * minor(&ai, 0, 2);
        let cramer = det_i / det3;
        assert!(
            (x3[i] - cramer).abs() <= 1e-9 * cramer.abs().max(1.0),
            "Cramer vs solve at index {i}: {} vs {}",
            x3[i],
            cramer
        );
    }
}

/// Inverse satisfies `A·A⁻¹ = I` within 1e-9 (dominant systems).
#[test]
fn inverse_reconstructs_identity() {
    for n in 1..=6usize {
        let (a, _b) = build_dominant_system(9, n);
        let inv = inverse(&a, n).expect("dominant system is non-singular");
        let product = matmul(&a, &inv, n).expect("shapes ok");
        for r in 0..n {
            for c in 0..n {
                let want = if r == c { 1.0 } else { 0.0 };
                assert!(
                    (product[r * n + c] - want).abs() <= 1e-9,
                    "A·A⁻¹[{r},{c}] = {} != {want} at n={n}",
                    product[r * n + c]
                );
            }
        }
    }
}

/// Cholesky on constructed-SPD systems (`B·Bᵀ + n·I`) reconstructs the
/// input within 1e-9; a non-SPD input (negative diagonal) is refused.
#[test]
fn cholesky_reconstruction_and_spd_gate() {
    for n in 1..=6usize {
        let mut s: u64 = 0xC0 | 1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 32) as f64 / f64::from(u32::MAX)) * 2.0 - 1.0
        };
        // B is n×n random; A = B·Bᵀ + n·I is SPD by construction
        let b: Vec<f64> = (0..n * n).map(|_| next()).collect();
        let mut a = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                let dot: f64 = (0..n).map(|k| b[r * n + k] * b[c * n + k]).sum();
                let shift = if r == c { f64::from(n as u8) } else { 0.0 };
                a[r * n + c] = dot + shift;
            }
        }
        let l = cholesky(&a, n).expect("SPD by construction");
        // reconstruct L·Lᵀ: transpose L, then multiply (matmul is L·M)
        let mut lt = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                lt[r * n + c] = l[c * n + r];
            }
        }
        let back = matmul(&l, &lt, n).expect("shapes ok");
        for i in 0..n * n {
            assert!(
                (back[i] - a[i]).abs() <= 1e-9 * a[i].abs().max(1.0),
                "L·Lᵀ[{i}] = {} vs {} at n={n}",
                back[i],
                a[i]
            );
        }
        // lower-triangular shape: strictly-upper entries are exactly
        // zero (default-initialized, never written) — the float_cmp
        // waiver is for that exact-zero contract
        #[allow(clippy::float_cmp)]
        let upper_is_zero = (0..n).all(|r| ((r + 1)..n).all(|c| l[r * n + c] == 0.0));
        assert!(upper_is_zero, "upper triangle must be zero");
    }
    // a non-SPD input is refused: the all-negative-diagonal matrix
    assert_eq!(cholesky(&[-1.0], 1), None);
}

/// Determinant: singular inputs report 0; the 1x1 and 2x2 hand cases
/// match; the row-swap sign flip is exercised.
#[test]
fn determinant_edges() {
    assert_eq!(determinant(&[7.0], 1), Some(7.0));
    assert_eq!(determinant(&[3.0, 1.0, 2.0, 4.0], 2), Some(10.0), "3*4-1*2");
    // singular: row 1 = 2 * row 0
    let singular = [1.0, 2.0, 2.0, 4.0];
    assert_eq!(determinant(&singular, 2), Some(0.0));
    // solve agrees: singular system refused
    assert_eq!(solve(&singular, &[1.0, 2.0], 2), None);
}

/// Failure modes: shape mismatches return None everywhere; solve on a
/// zero-column system is refused.
// this test's residual fixture cancels bit-for-bit (documented)
#[allow(clippy::float_cmp)]
#[test]
fn shape_mismatches_and_singularity() {
    assert_eq!(solve(&[1.0, 2.0], &[1.0], 2), None, "a too short");
    assert_eq!(solve(&[], &[], 0), None, "n == 0 refused");
    assert_eq!(inverse(&[1.0, 2.0], 2), None);
    assert_eq!(determinant(&[], 0), None);
    assert_eq!(cholesky(&[], 0), None);
    // exactly-zero pivot column after pivoting: structurally singular
    let singular = [0.0, 1.0, 0.0, 1.0];
    assert_eq!(solve(&singular, &[1.0, 1.0], 2), None);
    // residual helper agrees with a hand computation
    let r = residual_inf(&[2.0, 0.0, 0.0, 2.0], &[1.0, 1.0], &[2.0, 2.0], 2).expect("shapes ok");
    assert_eq!(r, 0.0);
}
