//! Allocation budget for the dense-solve hot path (measurement standard
//! MS-4, audit 2026-12-09 wave 2): `solve` on a 64x64 diagonally dominant
//! system inside the measured window; the committed `alloc_budget.budget`
//! is the ceiling.
//!
//! The counting allocator is probe-only: the library stays unsafe-free.

// alloc-kit carries the counting allocator's unsafe impl; this test
// installs it with no unsafe code of its own (the workspace forbids it).

// wasmtime is run without a preopened dir and the budget file is read from
// disk (io-lanes 2026-12-13): native-only.
#![cfg(not(target_family = "wasm"))]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::indexing_slicing)] // fixture is a shape-checked builder
#![allow(clippy::cast_precision_loss)] // n = 64: exact in f64

use num_linalg::solve;

#[global_allocator]
static TRACKING: alloc_kit::Tracking = alloc_kit::Tracking;

#[test]
fn alloc_budget() {
    // fixture outside the measured window: diagonally dominant 64x64 system
    let n = 64usize;
    let mut a = vec![1.0_f64; n * n];
    let mut b = vec![0.0_f64; n];
    for i in 0..n {
        a[i * n + i] = n as f64 + 1.0;
        b[i] = 1.0 + i as f64;
    }

    alloc_kit::reset();

    // measured window: the solve itself (working copies + result)
    let x = solve(&a, &b, n).expect("diagonally dominant system solves");
    std::hint::black_box(&x);

    let snap = alloc_kit::snapshot();
    let path = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/alloc_budget.budget"
    ));
    let budgets = alloc_kit::load_budget_file(path).expect("budget file loads");
    let (name, budget) = budgets
        .iter()
        .find(|(n, _)| n == "num-linalg-solve-64")
        .expect("num-linalg-solve-64 entry");
    budget
        .check(name, snap)
        .unwrap_or_else(|v| panic!("{v}; snapshot {snap:?}"));
}
