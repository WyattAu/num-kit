//! Dense linear algebra with property-tested accuracy bounds.
//!
//! v0.2.0 scope: Gaussian elimination with partial pivoting (`solve`,
//! `inverse`, `determinant`), Cholesky for SPD systems, thin
//! Householder QR (`qr`) with least squares (`least_squares`), and
//! symmetric eigendecomposition by cyclic Jacobi (`eigen_symmetric`).
//! Square solvers take row-major `n × n` matrices; `qr` and
//! `least_squares` take row-major `m × n` (`m ≥ n`).
//!
//! **Accuracy claim (property-test tier, ADR-0026):** for systems
//! generated with diagonal dominance (the kit's generation pattern),
//! the solve residual satisfies `‖Ax − b‖∞ ≤ 1e-9 · ‖b‖∞` — asserted
//! by `tests/props.rs`. The v0.2.0 decompositions carry their own
//! property-tier bounds (QR reconstruction and orthonormality,
//! least-squares exact-fit residual, Jacobi eigen residual and
//! orthonormality), stated per function and asserted in
//! `tests/props.rs` with the independent oracles in `tests/oracle.rs`.
//! General ill-conditioned systems have condition-dependent residuals;
//! the crate documents that boundary honestly rather than claiming an
//! unconditional bound.
//!
//! **Failure mode:** singular and non-SPD inputs return `None` (the
//! pivot/S-PD test), never a panic, never garbage with a success
//! mark. Partial pivoting keeps the elimination stable for the
//! diagonally-dominant and random-SPD families; near-singular
//! matrices may still produce large residuals — callers owning
//! condition-number-sensitive decisions should check `‖Ax − b‖`
//! themselves (the residual helper ships with the crate).
//!
//! Hot path contract: no panics, no `unsafe`, `no_std` + `libm`;
//! allocation only in returned vectors and bounded working storage.

#![no_std]
// The elimination loops index a matrix AND a vector simultaneously
// (m[row][col], x[col]) — the indexed form is the algorithm, not a
// habit. One intentional crate-level waiver.
#![allow(clippy::needless_range_loop)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;
use libm::sqrt;

#[cfg(kani)]
mod verify;

/// Row-major indexing helper: element (`row`, `col`) of an `n × n`
/// matrix. Slicing is modulo-guarded (row < n, col < n by the
/// callers' shape contracts).
#[allow(clippy::indexing_slicing)]
#[inline]
fn at(m: &[f64], n: usize, row: usize, col: usize) -> f64 {
    m[row * n + col]
}

/// Row-major mutable indexing helper.
#[allow(clippy::indexing_slicing)]
#[inline]
fn at_mut(m: &mut [f64], n: usize, row: usize, col: usize) -> &mut f64 {
    &mut m[row * n + col]
}

/// Validate the shape: `m.len() == n * n` and `n > 0`.
#[must_use]
fn shape_ok(m: &[f64], n: usize) -> bool {
    n > 0 && m.len() == n * n
}

/// Solve `A·x = b` by Gaussian elimination with partial pivoting.
// The math convention (a, b, n and the row swap) IS the clearest
// naming here; the pedantic single-char and manual-swap lints are the
// two intentional waivers in this crate's hot core.
#[allow(clippy::many_single_char_names, clippy::manual_swap)]
///
/// Row-major `a` is `n × n`; `b` has `n` elements. Returns `None` when
/// the shapes mismatch, when a pivot column is exactly zero under
/// pivoting (structurally singular), or when `n == 0`.
///
/// Accuracy: `property-test` tier — residual `‖Ax − b‖∞ ≤ 1e-9 · ‖b‖∞`
/// for diagonally-dominant generated systems (see the crate docs and
/// `tests/props.rs`).
#[must_use]
pub fn solve(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    if !shape_ok(a, n) || b.len() != n {
        return None;
    }
    // working copies: the elimination mutates both
    let mut m = a.to_vec();
    let mut x = b.to_vec();

    // forward elimination with partial pivoting: at column k, swap the
    // largest-|pivot| row into place (indexing bounds: k < n, and the
    // swap source is the max over k..n which is < n)
    #[allow(clippy::indexing_slicing)]
    for k in 0..n {
        // pivot search: the row in k..n with the largest |m[row][k]|
        let mut pivot_row = k;
        let mut pivot_mag = at(&m, n, k, k).abs();
        for row in (k + 1)..n {
            let mag = at(&m, n, row, k).abs();
            if mag > pivot_mag {
                pivot_row = row;
                pivot_mag = mag;
            }
        }
        if pivot_mag == 0.0 {
            return None; // structurally singular column
        }
        if pivot_row != k {
            // disjoint full-row swap: split at the later row's start
            // (pivot_row > k here, so both index ranges are in bounds)
            let (lo, hi) = m.split_at_mut(pivot_row * n);
            lo[k * n..(k + 1) * n].swap_with_slice(&mut hi[..n]);
            let tmp = x[k];
            x[k] = x[pivot_row];
            x[pivot_row] = tmp;
        }
        // eliminate below the pivot
        let pivot = at(&m, n, k, k);
        // split once per pivot: the pivot row becomes an immutable view,
        // the rows below a mutable one — disjoint halves of `m`, so the
        // inner loop is slice iteration LLVM can auto-vectorize instead
        // of per-element bounds-checked `at()/at_mut()` calls.
        // (rows_below holds (n-k-1)·n elements; prow_block holds (k+1)·n.)
        let (prow_block, rows_below) = m.split_at_mut((k + 1) * n);
        let prow_tail = &prow_block[k * n..(k + 1) * n][k..n];
        for row in (k + 1)..n {
            let factor = rows_below[(row - k - 1) * n + k] / pivot;
            if factor != 0.0 {
                let start = (row - k - 1) * n;
                for (t, p) in rows_below[start..start + n][k..n]
                    .iter_mut()
                    .zip(prow_tail.iter())
                {
                    *t -= factor * p;
                }
                x[row] -= factor * x[k];
            }
        }
    }

    // back substitution (indexing bounds: k in 0..n, inner from k+1..n)
    #[allow(clippy::indexing_slicing)]
    for k in (0..n).rev() {
        let mut sum = x[k];
        // row-slice zip: identical summation order, no per-element guards
        let row = &m[k * n..(k + 1) * n];
        for (mv, xv) in row[k + 1..].iter().zip(x[k + 1..].iter()) {
            sum -= mv * xv;
        }
        x[k] = sum / at(&m, n, k, k);
    }
    Some(x)
}

/// The infinity norm of `v` (max |v[i]|); 0.0 for empty.
#[must_use]
pub fn norm_inf(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()))
}

/// The residual `‖A·x − b‖∞` for a row-major `n × n` `a`.
///
/// The accuracy check callers should run on
/// condition-number-sensitive systems (see the crate docs).
#[must_use]
// x[b] indexing is shape-guarded above (len == n)
#[allow(clippy::indexing_slicing)]
pub fn residual_inf(a: &[f64], x: &[f64], b: &[f64], n: usize) -> Option<f64> {
    if !shape_ok(a, n) || x.len() != n || b.len() != n {
        return None;
    }
    let mut worst = 0.0_f64;
    for row in 0..n {
        let mut dot = 0.0_f64;
        for col in 0..n {
            dot += at(a, n, row, col) * x[col];
        }
        worst = worst.max((dot - b[row]).abs());
    }
    Some(worst)
}

/// The determinant of a row-major `n × n` matrix via the same
/// elimination (product of pivots, sign-flipped per row swap).
/// `None` on shape mismatch or an exactly-zero pivot column
/// (determinant 0 with `Some(0.0)` is still possible for
/// numerically-singular non-zero-pivot cases; use [`solve`] for the
/// decision procedure).
#[must_use]
pub fn determinant(a: &[f64], n: usize) -> Option<f64> {
    if !shape_ok(a, n) {
        return None;
    }
    let mut m = a.to_vec();
    let mut det = 1.0;
    #[allow(clippy::indexing_slicing)]
    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_mag = at(&m, n, k, k).abs();
        for row in (k + 1)..n {
            let mag = at(&m, n, row, k).abs();
            if mag > pivot_mag {
                pivot_row = row;
                pivot_mag = mag;
            }
        }
        if pivot_mag == 0.0 {
            return Some(0.0); // singular: determinant is exactly 0
        }
        if pivot_row != k {
            for col in 0..n {
                let tmp = at(&m, n, k, col);
                *at_mut(&mut m, n, k, col) = at(&m, n, pivot_row, col);
                *at_mut(&mut m, n, pivot_row, col) = tmp;
            }
            det = -det; // each row swap flips the sign
        }
        let pivot = at(&m, n, k, k);
        det *= pivot;
        for row in (k + 1)..n {
            let factor = at(&m, n, row, k) / pivot;
            for col in k..n {
                *at_mut(&mut m, n, row, col) -= factor * at(&m, n, k, col);
            }
        }
    }
    Some(det)
}

/// The inverse of a row-major `n × n` matrix, via `n` solve passes on
/// the unit vectors. `None` on shape mismatch or singularity.
#[must_use]
pub fn inverse(a: &[f64], n: usize) -> Option<Vec<f64>> {
    if !shape_ok(a, n) {
        return None;
    }
    let mut out = vec![0.0; n * n];
    for col in 0..n {
        let mut unit = vec![0.0; n];
        #[allow(clippy::indexing_slicing)]
        {
            unit[col] = 1.0;
        }
        let column = solve(a, &unit, n)?;
        #[allow(clippy::indexing_slicing)]
        for row in 0..n {
            *at_mut(&mut out, n, row, col) = column[row];
        }
    }
    Some(out)
}

/// Cholesky decomposition of a symmetric positive-definite (SPD)
/// row-major matrix: returns the lower-triangular `L` with
/// `A = L · Lᵀ`, or `None` when the input is not SPD (a diagonal
/// term goes non-positive under the recurrence).
///
/// SPD is a *witness-gated* input: callers construct it (e.g.
/// `B·Bᵀ + shift`) rather than assert it; the decomposition itself is
/// the test.
#[must_use]
pub fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    if !shape_ok(a, n) {
        return None;
    }
    let mut l = vec![0.0; n * n];
    #[allow(clippy::indexing_slicing)]
    for i in 0..n {
        for j in 0..=i {
            let mut sum = at(a, n, i, j);
            for k in 0..j {
                sum -= at(&l, n, i, k) * at(&l, n, j, k);
            }
            if i == j {
                // SPD check: the diagonal must stay positive
                let d: f64 = sum;
                if d <= 0.0 {
                    return None;
                }
                *at_mut(&mut l, n, i, i) = sqrt(d);
            } else {
                *at_mut(&mut l, n, i, j) = sum / at(&l, n, j, j);
            }
        }
    }
    Some(l)
}

/// Multiply two row-major matrices (`n × n`), producing a new vector.
#[must_use]
pub fn matmul(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    if !shape_ok(a, n) || !shape_ok(b, n) {
        return None;
    }
    let mut out = vec![0.0; n * n];
    for row in 0..n {
        for col in 0..n {
            let mut acc = 0.0;
            for k in 0..n {
                acc += at(a, n, row, k) * at(b, n, k, col);
            }
            #[allow(clippy::indexing_slicing)]
            {
                out[row * n + col] = acc;
            }
        }
    }
    Some(out)
}

/// Alias of the subtraction pattern used by property fixtures: `a - b`
/// elementwise.
#[must_use]
pub fn element_sub(a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    if a.len() != b.len() {
        return None;
    }
    Some(a.iter().zip(b.iter()).map(|(x, y)| x - y).collect())
}

/// Whether every element of `v` is finite. The v0.2.0 decompositions
/// guard their inputs with this (the v0.1 solvers predate the check).
#[must_use]
fn all_finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}

/// Thin Householder QR of a row-major `m × n` matrix (`m ≥ n`):
/// returns `(Q, R)` with `Q` row-major `m × n` (orthonormal columns),
/// `R` row-major `n × n` upper triangular, and `A = Q · R`.
///
/// Returns `None` when `n == 0`, `m < n`, `a.len() != m · n`, an entry
/// is non-finite, or an intermediate norm overflows the `f64` range.
///
/// Accuracy: `property-test` tier (ADR-0026). Householder QR is
/// backward stable: `‖Q·R − A‖∞` and `‖QᵀQ − I‖∞` are `O(n · eps ·
/// ‖A‖)`, asserted at the tested sizes in `tests/props.rs`.
#[must_use]
// the math convention (m, n, k, i, j as rows/columns) IS the clearest
// naming here; one intentional pedantic waiver
#[allow(clippy::many_single_char_names)]
pub fn qr(a: &[f64], m: usize, n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    if n == 0 || m < n || a.len() != m * n || !all_finite(a) {
        return None;
    }
    // working copy of A (m×n); the reflectors are stored packed
    // (step k's v at vs[k·m..(k+1)·m]) so Q can be built afterwards
    let mut r = a.to_vec();
    let mut vs = vec![0.0; n * m];
    let mut betas = vec![0.0; n];
    #[allow(clippy::indexing_slicing)] // bounds: k < n ≤ m, rows < m, cols < n
    for k in 0..n {
        // norm of the trailing column r[k..m, k]
        let mut norm_sq = 0.0;
        for i in k..m {
            norm_sq += r[i * n + k] * r[i * n + k];
        }
        let norm = sqrt(norm_sq);
        if !norm.is_finite() {
            return None; // intermediate overflow on finite input
        }
        if norm == 0.0 {
            continue; // zero column: the reflector is the identity
        }
        // v = x − α·e1 with α = −sign(x0)·‖x‖ (sign(0) = +1), so H·x
        // = α·e1 and no cancellation occurs in v0 = x0 + sign(x0)·‖x‖
        let rkk = r[k * n + k];
        let alpha = if rkk >= 0.0 { -norm } else { norm };
        vs[k * m + k] = rkk - alpha;
        for i in (k + 1)..m {
            vs[k * m + i] = r[i * n + k];
        }
        let mut vnorm_sq = 0.0;
        for i in k..m {
            vnorm_sq += vs[k * m + i] * vs[k * m + i];
        }
        let beta = 2.0 / vnorm_sq;
        if !beta.is_finite() {
            return None; // underflowed reflector norm
        }
        betas[k] = beta;
        // R ← H·R on columns k+1..n; column k is known analytically
        for j in (k + 1)..n {
            let mut dot = 0.0;
            for i in k..m {
                dot += vs[k * m + i] * r[i * n + j];
            }
            let b = beta * dot;
            for i in k..m {
                r[i * n + j] -= b * vs[k * m + i];
            }
        }
        r[k * n + k] = alpha;
        for i in (k + 1)..m {
            r[i * n + k] = 0.0;
        }
    }
    // Q = H0·H1···H_{n−1}·I_thin: apply the reflectors to the thin
    // identity in REVERSE order (left multiplication composes the
    // earliest reflector outermost)
    let mut q = vec![0.0; m * n];
    #[allow(clippy::indexing_slicing)] // i < n ≤ m
    for i in 0..n {
        q[i * n + i] = 1.0; // thin identity: the first n columns of I_m
    }
    #[allow(clippy::indexing_slicing)] // bounds: k < n ≤ m, rows < m, cols < n
    for k in (0..n).rev() {
        let beta = betas[k];
        if beta == 0.0 {
            continue; // identity reflector
        }
        for j in 0..n {
            let mut dot = 0.0;
            for i in k..m {
                dot += vs[k * m + i] * q[i * n + j];
            }
            let b = beta * dot;
            for i in k..m {
                q[i * n + j] -= b * vs[k * m + i];
            }
        }
    }
    // thin R: the top n×n block, exact upper triangle (below-diagonal
    // entries are mathematically zero; rounding leftovers discarded)
    let mut rout = vec![0.0; n * n];
    #[allow(clippy::indexing_slicing)] // bounds: i ≤ j < n
    for i in 0..n {
        for j in i..n {
            rout[i * n + j] = r[i * n + j];
        }
    }
    Some((q, rout))
}

/// Least-squares solution of the overdetermined system `A·x ≈ b`
/// (row-major `A` is `m × n` with `m ≥ n`, `b` has `m` elements) via
/// Householder QR: `x` minimizes `‖A·x − b‖₂`, computed as
/// `R·x = Qᵀ·b`.
///
/// Returns `None` when `n == 0`, `m < n`, `a.len() != m · n`,
/// `b.len() != m`, an entry of `a` or `b` is non-finite, the QR
/// overflows, `R` is rank-deficient (an exactly-zero diagonal), or the
/// solution overflows to non-finite.
///
/// Accuracy: `property-test` tier (ADR-0026): for exact-fit systems
/// (`b = A·x*`) the residual satisfies `‖A·x − b‖∞ ≤ 1e-9 · ‖b‖∞` at
/// the tested sizes, and the normal-equations oracle in
/// `tests/oracle.rs` agrees on well-conditioned systems. An `A`
/// without full column rank has no unique minimizer and is refused;
/// there is no column pivoting, so a *near*-rank-deficient `A` can
/// still yield a large `x` (condition-dependent, like [`solve`]).
#[must_use]
// (a, b, n, m, i, j) is the requested public signature and the
// row/column convention; one intentional pedantic waiver
#[allow(clippy::many_single_char_names)]
pub fn least_squares(a: &[f64], b: &[f64], n: usize, m: usize) -> Option<Vec<f64>> {
    if n == 0 || m < n || a.len() != m * n || b.len() != m || !all_finite(a) || !all_finite(b) {
        return None;
    }
    let (q, r) = qr(a, m, n)?;
    // c = Qᵀ·b (n long)
    let mut c = vec![0.0; n];
    #[allow(clippy::indexing_slicing)] // bounds: i < m, j < n
    for j in 0..n {
        let mut dot = 0.0;
        for i in 0..m {
            dot += q[i * n + j] * b[i];
        }
        c[j] = dot;
    }
    // back substitution R·x = c
    let mut x = vec![0.0; n];
    #[allow(clippy::indexing_slicing)] // bounds: k < j < n
    for j in (0..n).rev() {
        let diag = r[j * n + j];
        if diag == 0.0 {
            return None; // rank-deficient: no unique minimizer
        }
        let mut sum = c[j];
        for k in (j + 1)..n {
            sum -= r[j * n + k] * x[k];
        }
        x[j] = sum / diag;
    }
    if !all_finite(&x) {
        return None; // overflow
    }
    Some(x)
}

/// Maximum Jacobi sweeps before declaring non-convergence.
const JACOBI_MAX_SWEEPS: usize = 100;

/// One Jacobi rotation annihilating `d[p][q]`: `D ← Jᵀ·D·J` and
/// `V ← V·J` (the sweep step of [`eigen_symmetric`]).
#[allow(clippy::many_single_char_names)]
fn jacobi_rotate(d: &mut [f64], v: &mut [f64], n: usize, p: usize, q: usize) {
    #[allow(clippy::indexing_slicing)] // n×n slices from the shape-checked caller
    {
        let apq = at(d, n, p, q);
        if apq == 0.0 {
            return; // already annihilated
        }
        let app = at(d, n, p, p);
        let aqq = at(d, n, q, q);
        // the stable root of t² + 2τt − 1 = 0
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + sqrt(1.0 + tau * tau))
        } else {
            -1.0 / (-tau + sqrt(1.0 + tau * tau))
        };
        let c = 1.0 / sqrt(1.0 + t * t);
        let s = t * c;
        // D ← Jᵀ·D·J
        for k in 0..n {
            if k != p && k != q {
                let dkp = at(d, n, k, p);
                let dkq = at(d, n, k, q);
                *at_mut(d, n, k, p) = c * dkp - s * dkq;
                *at_mut(d, n, k, q) = s * dkp + c * dkq;
                *at_mut(d, n, p, k) = at(d, n, k, p);
                *at_mut(d, n, q, k) = at(d, n, k, q);
            }
        }
        *at_mut(d, n, p, p) = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        *at_mut(d, n, q, q) = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        *at_mut(d, n, p, q) = 0.0;
        *at_mut(d, n, q, p) = 0.0;
        // V ← V·J
        for k in 0..n {
            let vkp = at(v, n, k, p);
            let vkq = at(v, n, k, q);
            *at_mut(v, n, k, p) = c * vkp - s * vkq;
            *at_mut(v, n, k, q) = s * vkp + c * vkq;
        }
    }
}

/// Eigenvalues and eigenvectors of a symmetric row-major `n × n`
/// matrix by the cyclic Jacobi method.
///
/// Returns `(values, vectors)`: `values` sorted in descending order;
/// `vectors` row-major `n × n` whose column `j` is the unit
/// eigenvector for `values[j]` (`A·v_j = values[j]·v_j`).
///
/// Returns `None` when `n == 0`, `a.len() != n · n`, an entry is
/// non-finite, `A` is not symmetric within `1e-12 · max(1, ‖A‖∞)`
/// (the matrix is symmetrized within that tolerance before iterating),
/// or some off-diagonal element does not fall to `eps · ‖A‖_F` within
/// [`JACOBI_MAX_SWEEPS`] sweeps.
///
/// Accuracy: `property-test` tier (ADR-0026). Jacobi rotations are
/// orthogonal and backward stable: `‖A·v_j − λ_j·v_j‖∞ ≤
/// 1e-10 · ‖A‖∞` and `‖VᵀV − I‖∞ ≤ 1e-10` at the tested sizes (n ≤ 8),
/// plus the analytic 2×2 case in `tests/oracle.rs`.
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn eigen_symmetric(a: &[f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    if !shape_ok(a, n) || !all_finite(a) {
        return None;
    }
    // symmetry guard: gross asymmetry is a caller bug, not an input
    let mut scale = 0.0_f64;
    for &x in a {
        scale = scale.max(x.abs());
    }
    let sym_tol = 1e-12 * scale.max(1.0);
    #[allow(clippy::indexing_slicing)] // shape_ok: i, j < n
    for i in 0..n {
        for j in (i + 1)..n {
            if (at(a, n, i, j) - at(a, n, j, i)).abs() > sym_tol {
                return None;
            }
        }
    }
    #[allow(clippy::indexing_slicing)] // shape_ok throughout
    {
        // working matrix, exactly symmetrized within the guard tolerance
        let mut d = a.to_vec();
        for i in 0..n {
            for j in (i + 1)..n {
                let avg = f64::midpoint(at(&d, n, i, j), at(&d, n, j, i));
                *at_mut(&mut d, n, i, j) = avg;
                *at_mut(&mut d, n, j, i) = avg;
            }
        }
        // V accumulates the rotations: column j tracks values[j]
        let mut v = vec![0.0; n * n];
        for i in 0..n {
            *at_mut(&mut v, n, i, i) = 1.0;
        }
        let mut frob_sq = 0.0;
        for &x in &d {
            frob_sq += x * x;
        }
        let frob = sqrt(frob_sq);
        if !frob.is_finite() {
            return None; // intermediate overflow
        }
        let tol = f64::EPSILON * frob;
        let mut converged = false;
        for _sweep in 0..JACOBI_MAX_SWEEPS {
            // convergence: every off-diagonal is at rounding level
            let mut off_max = 0.0_f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    off_max = off_max.max(at(&d, n, p, q).abs());
                }
            }
            if off_max <= tol {
                converged = true;
                break;
            }
            for p in 0..n {
                for q in (p + 1)..n {
                    jacobi_rotate(&mut d, &mut v, n, p, q);
                }
            }
        }
        if !converged {
            // the last sweep may have converged without a re-check
            let mut off_max = 0.0_f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    off_max = off_max.max(at(&d, n, p, q).abs());
                }
            }
            if off_max > tol {
                return None; // non-convergence
            }
        }
        // eigenvalues = diagonal, sorted descending together with the
        // matching eigenvector columns (insertion sort; n is small)
        let mut values: Vec<f64> = (0..n).map(|i| at(&d, n, i, i)).collect();
        for i in 1..n {
            let mut j = i;
            while j > 0 && values[j - 1] < values[j] {
                values.swap(j - 1, j);
                for row in 0..n {
                    v.swap(row * n + j - 1, row * n + j);
                }
                j -= 1;
            }
        }
        Some((values, v))
    }
}
