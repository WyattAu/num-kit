//! Dense linear algebra with property-tested accuracy bounds.
//!
//! v0.1.0 scope: Gaussian elimination with partial pivoting (`solve`,
//! `inverse`, `determinant`) and Cholesky decomposition for SPD
//! systems. All matrices are row-major `&[f64]` of `n * n` elements.
//!
//! **Accuracy claim (property-test tier, ADR-0026):** for systems
//! generated with diagonal dominance (the kit's generation pattern),
//! the solve residual satisfies `‖Ax − b‖∞ ≤ 1e-9 · ‖b‖∞` — asserted
//! by `tests/props.rs`. General ill-conditioned systems have
//! condition-dependent residuals; the crate documents that boundary
//! honestly rather than claiming an unconditional bound.
//!
//! **Failure mode:** singular and non-SPD inputs return `None` (the
//! pivot/S-PD test), never a panic, never garbage with a success
//! mark. Partial pivoting keeps the elimination stable for the
//! diagonally-dominant and random-SPD families; near-singular
//! matrices may still produce large residuals — callers owning
//! condition-number-sensitive decisions should check `‖Ax − b‖`
//! themselves (the residual helper ships with the crate).
//!
//! Hot path contract: no panics, no allocation except the returned
//! vectors and one working copy, `no_std` + `libm`.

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
