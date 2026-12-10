//! Deterministic counter benchmarks (ADR-0022): diagonally-dominant
//! solves at 16x16 (regression sentinel), 128x128 and 256x256 (the
//! elimination hot-loop sizes), plus the v0.2.0 decompositions
//! (least squares 64x32, symmetric Jacobi 16x16), built by iterator
//! chain (no RNG).
#![allow(missing_docs)]
#![allow(clippy::indexing_slicing)] // fixture bounds are provable (n = size)
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
// fixture values are small integers; f64 mantissa (52 bits) is exact

use std::hint::black_box;

use iai_callgrind::{library_benchmark, library_benchmark_group, main};
use num_linalg::{eigen_symmetric, least_squares, solve};

fn system(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            if r != c {
                a[r * n + c] = ((r * n + c) % 7) as f64 - 3.0;
            }
        }
    }
    for i in 0..n {
        let row_abs: f64 = (0..n).map(|c| a[i * n + c].abs()).sum();
        a[i * n + i] = row_abs + 1.0;
    }
    let b = (0..n).map(|i| i as f64).collect();
    (a, b)
}

/// Overdetermined m×n system: patterned entries plus a +10 diagonal
/// shift (full rank, well conditioned), b patterned.
fn overdetermined(m: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0; m * n];
    for r in 0..m {
        for c in 0..n {
            a[r * n + c] = ((r * 3 + c * 5) % 7) as f64 - 3.0;
        }
    }
    for i in 0..n {
        a[i * n + i] += 10.0;
    }
    let b = (0..m).map(|i| (i % 5) as f64 - 2.0).collect();
    (a, b)
}

/// Symmetric n×n matrix: mirrored pattern plus a +10 diagonal shift.
fn symmetric(n: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for r in 0..n {
        for c in r..n {
            let x = ((r * 5 + c * 3) % 9) as f64 - 4.0;
            a[r * n + c] = x;
            a[c * n + r] = x;
        }
    }
    for i in 0..n {
        a[i * n + i] += 10.0;
    }
    a
}

#[library_benchmark]
#[benches::fixed(system(16))]
fn bench_solve_16x16(case: (Vec<f64>, Vec<f64>)) -> Option<Vec<f64>> {
    solve(black_box(&case.0), black_box(&case.1), 16)
}

#[library_benchmark]
#[benches::fixed(system(128))]
fn bench_solve_128x128(case: (Vec<f64>, Vec<f64>)) -> Option<Vec<f64>> {
    solve(black_box(&case.0), black_box(&case.1), 128)
}

#[library_benchmark]
#[benches::fixed(system(256))]
fn bench_solve_256x256(case: (Vec<f64>, Vec<f64>)) -> Option<Vec<f64>> {
    solve(black_box(&case.0), black_box(&case.1), 256)
}

#[library_benchmark]
#[benches::fixed(overdetermined(64, 32))]
fn bench_least_squares_64x32(case: (Vec<f64>, Vec<f64>)) -> Option<Vec<f64>> {
    least_squares(black_box(&case.0), black_box(&case.1), 32, 64)
}

#[library_benchmark]
#[benches::fixed(symmetric(16))]
fn bench_eigen_symmetric_16x16(a: Vec<f64>) -> Option<(Vec<f64>, Vec<f64>)> {
    eigen_symmetric(black_box(&a), 16)
}

library_benchmark_group!(
    name = bench_linalg;
    benchmarks = bench_solve_16x16, bench_solve_128x128, bench_solve_256x256,
        bench_least_squares_64x32, bench_eigen_symmetric_16x16
);
main!(library_benchmark_groups = bench_linalg);
