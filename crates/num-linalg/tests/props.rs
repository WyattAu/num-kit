//! Property tests: residual bounds, oracle agreement (Cramer for
//! small n), Cholesky reconstruction, and failure modes.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::indexing_slicing)] // fixtures are shape-checked builders
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
// fixture values are small integers; f64 mantissa (52 bits) is exact

use num_linalg::{
    cholesky, determinant, eigen_symmetric, inverse, least_squares, matmul, qr, residual_inf, solve,
};

/// Seeded xorshift source of values in [-1, 1] (the kit's fixture RNG).
fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 32) as f64 / f64::from(u32::MAX)) * 2.0 - 1.0
    }
}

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

/// QR: `A = Q·R` and `QᵀQ = I` for random `m × n` (`m ≥ n`) matrices;
/// `R` is exactly upper triangular.
#[test]
fn qr_reconstructs_and_is_orthonormal() {
    for m in 1..=6usize {
        for n in 1..=m {
            let mut next = rng(0x9E37 ^ ((m * 8 + n) as u64));
            let a: Vec<f64> = (0..m * n).map(|_| next()).collect();
            let (q, r) = qr(&a, m, n).expect("well-formed dimensions");
            assert_eq!(q.len(), m * n, "Q shape");
            assert_eq!(r.len(), n * n, "R shape");
            // A = Q·R (thin, m×n)
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0;
                    for k in 0..n {
                        acc += q[i * n + k] * r[k * n + j];
                    }
                    assert!(
                        (acc - a[i * n + j]).abs() <= 1e-12,
                        "QR[{i},{j}] at {m}x{n}: {acc} vs {}",
                        a[i * n + j]
                    );
                }
            }
            // QᵀQ = I
            for i in 0..n {
                for j in 0..n {
                    let mut acc = 0.0;
                    for k in 0..m {
                        acc += q[k * n + i] * q[k * n + j];
                    }
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((acc - want).abs() <= 1e-12, "QtQ[{i},{j}] at {m}x{n}");
                }
            }
            // exact upper-triangular shape (below-diagonal never written)
            #[allow(clippy::float_cmp)]
            let lower_is_zero = (0..n).all(|i| (0..i).all(|j| r[i * n + j] == 0.0));
            assert!(lower_is_zero, "R lower triangle must be zero");
        }
    }
}

/// Least squares on exact-fit systems (`b = A·x*`): the residual bound
/// `‖A·x − b‖∞ ≤ 1e-9·‖b‖∞` (the documented accuracy claim).
#[test]
fn least_squares_exact_fit_residual() {
    for n in 1..=5usize {
        for extra in 1..=3usize {
            let m = n + extra;
            let mut next = rng(0x5EED ^ ((n * 8 + extra) as u64));
            let a: Vec<f64> = (0..m * n).map(|_| next()).collect();
            let x_true: Vec<f64> = (0..n).map(|_| next()).collect();
            let mut b = vec![0.0; m];
            for i in 0..m {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += a[i * n + j] * x_true[j];
                }
                b[i] = acc;
            }
            let x = least_squares(&a, &b, n, m).expect("random A is full rank a.s.");
            let mut worst = 0.0_f64;
            for i in 0..m {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += a[i * n + j] * x[j];
                }
                worst = worst.max((acc - b[i]).abs());
            }
            let bn = b.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())).max(1.0);
            assert!(
                worst <= 1e-9 * bn,
                "residual {worst} > {} at n={n} m={m}",
                1e-9 * bn
            );
        }
    }
}

/// The least-squares solution is stationary: `Aᵀ(A·x − b) ≈ 0` for an
/// arbitrary right-hand side (the normal-equations optimality condition).
#[test]
fn least_squares_is_stationary() {
    for n in 1..=4usize {
        for m in (n + 1)..=(n + 3) {
            let mut next = rng(0xA11CE ^ ((n * 8 + m) as u64));
            let a: Vec<f64> = (0..m * n).map(|_| next()).collect();
            let b: Vec<f64> = (0..m).map(|_| next()).collect();
            let x = least_squares(&a, &b, n, m).expect("random A is full rank a.s.");
            let mut grad = vec![0.0; n];
            for i in 0..m {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += a[i * n + j] * x[j];
                }
                let ri = acc - b[i];
                for j in 0..n {
                    grad[j] += a[i * n + j] * ri;
                }
            }
            let an = a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())).max(1.0);
            let bn = b.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())).max(1.0);
            for (j, g) in grad.iter().enumerate() {
                assert!(
                    g.abs() <= 1e-10 * an * bn,
                    "gradient[{j}] = {g} at n={n} m={m}"
                );
            }
        }
    }
}

/// Eigen: descending order, `A·v_j = λ_j·v_j` residual bound
/// (`1e-10·‖A‖∞`), and orthonormal eigenvectors for random symmetric
/// matrices up to n = 8.
#[test]
fn eigen_symmetric_residual_and_orthonormal() {
    for n in 1..=8usize {
        for seed in [1u64, 42, 777] {
            let mut next = rng(seed ^ ((n as u64) << 8));
            // symmetric A: mirror the upper triangle
            let mut a = vec![0.0; n * n];
            for i in 0..n {
                for j in i..n {
                    let x = next();
                    a[i * n + j] = x;
                    a[j * n + i] = x;
                }
            }
            let (values, vectors) = eigen_symmetric(&a, n).expect("symmetric always converges");
            assert_eq!(values.len(), n);
            assert_eq!(vectors.len(), n * n);
            for j in 1..n {
                assert!(values[j - 1] >= values[j], "eigenvalues must descend");
            }
            let an = a.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs())).max(1.0);
            // residual A·v_j − λ_j·v_j
            for j in 0..n {
                for i in 0..n {
                    let mut acc = 0.0;
                    for k in 0..n {
                        acc += a[i * n + k] * vectors[k * n + j];
                    }
                    let res = (acc - values[j] * vectors[i * n + j]).abs();
                    assert!(res <= 1e-10 * an, "eigen residual[{i},{j}] = {res}");
                }
            }
            // VᵀV = I
            for i in 0..n {
                for j in 0..n {
                    let mut acc = 0.0;
                    for k in 0..n {
                        acc += vectors[k * n + i] * vectors[k * n + j];
                    }
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((acc - want).abs() <= 1e-10, "VtV[{i},{j}]");
                }
            }
            // trace is preserved: Σλ = tr(A)
            let trace_a: f64 = (0..n).map(|i| a[i * n + i]).sum();
            let trace_l: f64 = values.iter().sum();
            assert!((trace_a - trace_l).abs() <= 1e-10 * an * (n as f64).max(1.0));
        }
    }
}

/// Guard table for the v0.2.0 decompositions: wrong shapes, m < n,
/// n == 0, non-finite entries, non-symmetry and rank deficiency are
/// refused with None (never a panic).
#[test]
fn decomposition_guards_return_none() {
    assert_eq!(qr(&[], 0, 0), None, "n == 0");
    assert_eq!(qr(&[1.0, 2.0], 1, 2), None, "m < n");
    assert_eq!(qr(&[1.0, 2.0], 3, 1), None, "a length mismatch");
    assert_eq!(qr(&[f64::INFINITY], 1, 1), None, "non-finite");

    assert_eq!(least_squares(&[], &[], 0, 0), None, "n == 0");
    assert_eq!(least_squares(&[1.0, 2.0], &[1.0], 2, 1), None, "m < n");
    assert_eq!(
        least_squares(&[1.0, 2.0], &[1.0, 2.0], 1, 3),
        None,
        "a length"
    );
    assert_eq!(least_squares(&[1.0], &[], 1, 1), None, "b length");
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
    // rank-deficient: the zero matrix has a zero R diagonal
    assert_eq!(least_squares(&[0.0; 4], &[1.0, 2.0], 2, 2), None, "rank 0");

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
        "grossly non-symmetric"
    );
    // within the symmetry tolerance is accepted
    assert!(eigen_symmetric(&[1.0, 2.0 + 1e-15, 2.0, 1.0], 2).is_some());
}
