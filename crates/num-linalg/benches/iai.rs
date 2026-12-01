//! Deterministic counter benchmarks (ADR-0022): a 16x16
//! diagonally-dominant solve, built by iterator chain (no RNG).
#![allow(missing_docs)]
#![allow(clippy::indexing_slicing)] // fixture bounds are provable (n = 16)
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
// fixture values are small integers; f64 mantissa (52 bits) is exact

use iai_callgrind::{black_box, library_benchmark, library_benchmark_group, main};
use num_linalg::solve;

const N: usize = 16;

fn system() -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0; N * N];
    for r in 0..N {
        for c in 0..N {
            if r != c {
                a[r * N + c] = ((r * N + c) % 7) as f64 - 3.0;
            }
        }
    }
    for i in 0..N {
        let row_abs: f64 = (0..N).map(|c| a[i * N + c].abs()).sum();
        a[i * N + i] = row_abs + 1.0;
    }
    let b = (0..N).map(|i| i as f64).collect();
    (a, b)
}

#[library_benchmark]
#[benches::fixed(system())]
fn bench_solve_16x16(case: (Vec<f64>, Vec<f64>)) -> Option<Vec<f64>> {
    solve(black_box(&case.0), black_box(&case.1), N)
}

library_benchmark_group!(
    name = bench_linalg;
    benchmarks = bench_solve_16x16
);
main!(library_benchmark_groups = bench_linalg);
