//! Deterministic counter benchmarks (ADR-0022): one `cdf` and one
//! `quantile` per distribution, at fixed representative parameters, so
//! every bench's instruction/ branch counters are real (the inputs and
//! results are black-boxed - nothing is elided).
#![allow(missing_docs)]
#![allow(clippy::float_cmp)]

use std::hint::black_box;

use iai_callgrind::{library_benchmark, library_benchmark_group, main};
use num_stats::{ChiSquared, FisherF, Normal, StudentT};

#[library_benchmark]
fn normal_cdf() -> f64 {
    black_box(Normal::standard().cdf(black_box(0.9)))
}

#[library_benchmark]
fn normal_quantile() -> Option<f64> {
    black_box(Normal::standard().quantile(black_box(0.975)))
}

#[library_benchmark]
fn student_t_cdf() -> Option<f64> {
    let d = StudentT::new(10.0);
    black_box(d.map(|d| d.cdf(black_box(2.0))))
}

#[library_benchmark]
fn student_t_quantile() -> Option<f64> {
    let d = StudentT::new(10.0);
    black_box(d.and_then(|d| d.quantile(black_box(0.975))))
}

#[library_benchmark]
fn chi_squared_cdf() -> Option<f64> {
    let d = ChiSquared::new(5.0);
    black_box(d.map(|d| d.cdf(black_box(7.0))))
}

#[library_benchmark]
fn chi_squared_quantile() -> Option<f64> {
    let d = ChiSquared::new(5.0);
    black_box(d.and_then(|d| d.quantile(black_box(0.95))))
}

#[library_benchmark]
fn fisher_f_cdf() -> Option<f64> {
    let d = FisherF::new(3.0, 7.0);
    black_box(d.map(|d| d.cdf(black_box(2.0))))
}

#[library_benchmark]
fn fisher_f_quantile() -> Option<f64> {
    let d = FisherF::new(3.0, 7.0);
    black_box(d.and_then(|d| d.quantile(black_box(0.95))))
}

library_benchmark_group!(
    name = bench_stats;
    benchmarks = normal_cdf, normal_quantile, student_t_cdf, student_t_quantile,
        chi_squared_cdf, chi_squared_quantile, fisher_f_cdf, fisher_f_quantile
);
main!(library_benchmark_groups = bench_stats);
