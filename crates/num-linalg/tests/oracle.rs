//! Independent oracles for the v0.2.0 decompositions: a naive
//! normal-equations least-squares reference, the analytic 2×2
//! symmetric eigenpairs, and residual/orthonormality checks on a
//! second generated family (Gram matrices). Differential tests only —
//! these formulations are deliberately unoptimized.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::indexing_slicing)] // fixtures are shape-checked builders
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
// fixture values are small integers; f64 mantissa (52 bits) is exact

use num_linalg::{eigen_symmetric, least_squares, solve};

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

/// Naive least squares via the normal equations `AᵀA·x = Aᵀb`, solved
/// with the crate's Gaussian elimination. Deliberately the textbook
/// formulation (it squares the condition number) — a differential
/// oracle, not a production path.
fn normal_equations_least_squares(a: &[f64], b: &[f64], n: usize, m: usize) -> Option<Vec<f64>> {
    let mut ata = vec![0.0; n * n];
    let mut atb = vec![0.0; n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for k in 0..m {
                acc += a[k * n + i] * a[k * n + j];
            }
            ata[i * n + j] = acc;
        }
        let mut acc = 0.0;
        for k in 0..m {
            acc += a[k * n + i] * b[k];
        }
        atb[i] = acc;
    }
    solve(&ata, &atb, n)
}

/// Householder least squares agrees with the normal-equations oracle
/// on well-conditioned random systems.
#[test]
fn least_squares_matches_normal_equations() {
    for n in 1..=4usize {
        for extra in 1..=2usize {
            let m = n + extra;
            let mut next = rng(0x0AC1E_u64
                .wrapping_mul(31)
                .wrapping_add((n * 8 + extra) as u64));
            let a: Vec<f64> = (0..m * n).map(|_| next()).collect();
            let b: Vec<f64> = (0..m).map(|_| next()).collect();
            let x_qr = least_squares(&a, &b, n, m).expect("random A is full rank a.s.");
            let x_ne = normal_equations_least_squares(&a, &b, n, m)
                .expect("normal equations are non-singular for full-rank A");
            for i in 0..n {
                let tol = 1e-6 * x_ne[i].abs().max(1.0);
                assert!(
                    (x_qr[i] - x_ne[i]).abs() <= tol,
                    "QR vs normal equations at [{i}] n={n} m={m}: {} vs {}",
                    x_qr[i],
                    x_ne[i]
                );
            }
        }
    }
}

/// The square case is the same problem as `solve`: least squares on an
/// n×n non-singular system must match the elimination solver.
#[test]
fn least_squares_square_matches_solve() {
    for n in 1..=4usize {
        let mut next = rng(0x5A17 ^ (n as u64));
        let mut a = vec![0.0; n * n];
        for row in 0..n {
            for col in 0..n {
                a[row * n + col] = next();
            }
        }
        // diagonal dominance guarantees non-singularity
        for i in 0..n {
            let row_abs: f64 = (0..n).map(|c| a[i * n + c].abs()).sum();
            a[i * n + i] = row_abs + 1.0;
        }
        let b: Vec<f64> = (0..n).map(|_| next()).collect();
        let x_solve = solve(&a, &b, n).expect("dominant system is non-singular");
        let x_ls = least_squares(&a, &b, n, n).expect("square full-rank system");
        for i in 0..n {
            let tol = 1e-10 * x_solve[i].abs().max(1.0);
            assert!(
                (x_ls[i] - x_solve[i]).abs() <= tol,
                "least squares vs solve at [{i}]: {} vs {}",
                x_ls[i],
                x_solve[i]
            );
        }
    }
}

/// Analytic 2×2 eigenpairs: for `[[a, b], [b, d]]` the eigenvalues are
/// `(a+d)/2 ± sqrt(((a−d)/2)² + b²)`; the exact `[[2,1],[1,2]]` case has
/// eigenvalues 3 and 1 with eigenvectors `(1,±1)/√2`.
#[test]
fn eigen_2x2_matches_analytic() {
    for (a, b, d) in [(2.0, 1.0, 2.0), (3.0, -2.0, 5.0), (-1.0, 0.5, 4.0)] {
        let (values, vectors) = eigen_symmetric(&[a, b, b, d], 2).expect("symmetric 2×2");
        let mid = f64::midpoint(a, d);
        let rad = (((a - d) / 2.0) * ((a - d) / 2.0) + b * b).sqrt();
        let hi = mid + rad;
        let lo = mid - rad;
        assert!((values[0] - hi).abs() <= 1e-12 * hi.abs().max(1.0), "λmax");
        assert!((values[1] - lo).abs() <= 1e-12 * lo.abs().max(1.0), "λmin");
        // residual A·v = λ·v (the oracle for the pairing)
        for j in 0..2 {
            let v0 = vectors[j];
            let v1 = vectors[2 + j];
            assert!((a * v0 + b * v1 - values[j] * v0).abs() <= 1e-12);
            assert!((b * v0 + d * v1 - values[j] * v1).abs() <= 1e-12);
        }
    }
    let (values, vectors) = eigen_symmetric(&[2.0, 1.0, 1.0, 2.0], 2).expect("symmetric");
    assert!((values[0] - 3.0).abs() <= 1e-12);
    assert!((values[1] - 1.0).abs() <= 1e-12);
    let s = core::f64::consts::FRAC_1_SQRT_2;
    // eigenvector for λ = 3 is ±(1,1)/√2, for λ = 1 is ±(1,−1)/√2:
    // compare magnitudes (the sign is an eigenvector convention)
    assert!((vectors[0].abs() - s).abs() <= 1e-12, "v(3) component");
    assert!((vectors[1].abs() - s).abs() <= 1e-12, "v(3) component");
    assert!((vectors[2].abs() - s).abs() <= 1e-12, "v(1) component");
    assert!((vectors[3].abs() - s).abs() <= 1e-12, "v(1) component");
}

/// Eigen residual and orthonormality on a second family: Gram matrices
/// `A = BᵀB` (symmetric positive semi-definite by construction).
#[test]
fn eigen_gram_matrices_residual_and_orthonormal() {
    for n in 1..=6usize {
        let mut next = rng(0x6A3_u64.wrapping_mul(7).wrapping_add(n as u64));
        let b: Vec<f64> = (0..n * n).map(|_| next()).collect();
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0;
                for k in 0..n {
                    acc += b[k * n + i] * b[k * n + j];
                }
                a[i * n + j] = acc;
            }
        }
        let (values, vectors) = eigen_symmetric(&a, n).expect("Gram matrix is symmetric");
        let an = a.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs())).max(1.0);
        for j in 0..n {
            for i in 0..n {
                let mut acc = 0.0;
                for k in 0..n {
                    acc += a[i * n + k] * vectors[k * n + j];
                }
                let res = (acc - values[j] * vectors[i * n + j]).abs();
                assert!(res <= 1e-10 * an, "Gram eigen residual[{i},{j}] = {res}");
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0;
                for k in 0..n {
                    acc += vectors[k * n + i] * vectors[k * n + j];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((acc - want).abs() <= 1e-10, "Gram VtV[{i},{j}]");
            }
        }
    }
}
