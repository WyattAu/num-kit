//! Deterministic counter benchmarks (ADR-0022): diagonally-dominant
//! solves at 16x16 (regression sentinel), 128x128 and 256x256 (the
//! elimination hot-loop sizes), built by iterator chain (no RNG).
#![allow(missing_docs)]
#![allow(clippy::indexing_slicing)] // fixture bounds are provable (n = size)
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
// fixture values are small integers; f64 mantissa (52 bits) is exact

use std::hint::black_box;

use iai_callgrind::{library_benchmark, library_benchmark_group, main};
use num_linalg::solve;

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

library_benchmark_group!(
    name = bench_linalg;
    benchmarks = bench_solve_16x16, bench_solve_128x128, bench_solve_256x256
);
main!(library_benchmark_groups = bench_linalg);
