//! Deterministic counter benchmarks (ADR-0022): one acf and one GARCH
//! fit at fixed representative sizes, so every bench's instruction and
//! branch counters are real (the inputs are built deterministically and
//! the results are black-boxed - nothing is elided).
#![allow(missing_docs)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
#![allow(clippy::cast_precision_loss)] // the stream is the fixture, not a claim

use std::hint::black_box;

use iai_callgrind::{library_benchmark, library_benchmark_group, main};
use num_stats::{Normal, SplitMix64};
use num_timeseries::{acf, garch11_fit};

/// Uniform draw in the open unit interval from the test-grade stream.
fn uniform(rng: &mut SplitMix64) -> f64 {
    let u = (rng.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0);
    u.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON)
}

/// A 512-point pseudo-random series for the acf bench.
fn acf_series() -> Vec<f64> {
    let mut rng = SplitMix64::new(7);
    (0..512).map(|_| uniform(&mut rng) * 2.0 - 1.0).collect()
}

/// A 256-point GARCH(1,1) series (omega 0.05, alpha 0.1, beta 0.85)
/// for the fit bench.
fn garch_series() -> Vec<f64> {
    let mut rng = SplitMix64::new(11);
    let mut var: f64 = 1.0;
    let mut out = Vec::with_capacity(256);
    for _ in 0..256 {
        let z = Normal::standard()
            .quantile(uniform(&mut rng))
            .unwrap_or(0.0);
        let r = var.sqrt() * z;
        out.push(r);
        var = 0.05 + 0.1 * r * r + 0.85 * var;
    }
    out
}

#[library_benchmark]
fn acf_512_lag32() -> Vec<f64> {
    let x = acf_series();
    black_box(acf(black_box(&x), black_box(32)))
}

#[library_benchmark]
fn garch11_fit_256() -> Option<num_timeseries::GarchParams> {
    let x = garch_series();
    black_box(garch11_fit(black_box(&x)))
}

library_benchmark_group!(
    name = bench_timeseries;
    benchmarks = acf_512_lag32, garch11_fit_256
);
main!(library_benchmark_groups = bench_timeseries);
