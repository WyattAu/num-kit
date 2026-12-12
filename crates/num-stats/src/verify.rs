//! Kani verification harnesses (A3 proof tier, model checking).
//!
//! Guard math only: the parameter-validation decisions (the domain
//! checks every constructor and `quantile` makes) are checked
//! EXHAUSTIVELY over symbolic inputs, plus the bootstrap's bounds
//! checks on small concrete buffers with symbolic indices. Run with
//! `cargo kani` from the crate directory; verdicts are recorded in
//! REQUIREMENTS.md.
//!
//! Floating-point posture (the documented CBMC wall): the distribution
//! internals - `erfc`, the incomplete gamma/beta series and continued
//! fractions, the Newton polish - are long floatbv pipelines that do
//! not converge under SAT solving, so their claims stay at the
//! property tier (`tests/oracle.rs`, `tests/props.rs`). The harnesses
//! here only cross the guards: pure comparisons, no arithmetic.
#![allow(dead_code)]

use crate::{bootstrap_indices, resample, ChiSquared, FisherF, Normal, SplitMix64, StudentT};

/// `Normal::new` accepts exactly the finite `(mu, sigma)` with
/// `sigma > 0` - both directions, symbolically.
#[kani::proof]
fn normal_constructor_guard() {
    let mu: f64 = kani::any();
    let sigma: f64 = kani::any();
    let ok = mu.is_finite() && sigma.is_finite() && sigma > 0.0;
    assert_eq!(Normal::new(mu, sigma).is_some(), ok);
}

/// `StudentT::new` accepts exactly the finite `nu > 0`.
#[kani::proof]
fn student_t_constructor_guard() {
    let nu: f64 = kani::any();
    assert_eq!(StudentT::new(nu).is_some(), nu.is_finite() && nu > 0.0);
}

/// `ChiSquared::new` accepts exactly the finite `k > 0`.
#[kani::proof]
fn chi_squared_constructor_guard() {
    let k: f64 = kani::any();
    assert_eq!(ChiSquared::new(k).is_some(), k.is_finite() && k > 0.0);
}

/// `FisherF::new` accepts exactly the finite `d1, d2 > 0`.
#[kani::proof]
fn fisher_f_constructor_guard() {
    let d1: f64 = kani::any();
    let d2: f64 = kani::any();
    let ok = d1.is_finite() && d2.is_finite() && d1 > 0.0 && d2 > 0.0;
    assert_eq!(FisherF::new(d1, d2).is_some(), ok);
}

/// Every quantile refuses `p` outside the open unit interval with
/// `None` - the complete concrete case table (the guard decision is
/// data-independent: the classes are the closed endpoints, out-of-range
/// values, NaN and ±inf, so enumeration covers it). The FP pipeline is
/// never entered on these paths; its claims stay at the property tier.
#[kani::proof]
#[kani::unwind(9)]
fn quantile_guards_refuse_out_of_domain() {
    let cases = [
        0.0_f64,
        1.0,
        -0.5,
        1.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for &p in &cases {
        assert!(Normal::standard().quantile(p).is_none());
        if let Some(d) = StudentT::new(10.0) {
            assert!(d.quantile(p).is_none());
        }
        if let Some(d) = ChiSquared::new(5.0) {
            assert!(d.quantile(p).is_none());
        }
        if let Some(d) = FisherF::new(3.0, 7.0) {
            assert!(d.quantile(p).is_none());
        }
    }
}

/// `resample` is exactly the bounds check: a symbolic index is accepted
/// iff it is in range, and a length mismatch is refused.
#[kani::proof]
#[kani::unwind(4)]
fn resample_guards_are_bounds_checks() {
    let data = [1.0, 2.0, 3.0];
    let idx: usize = kani::any();
    kani::assume(idx < 8);
    let mut out = [0.0];
    assert_eq!(resample(&data, &[idx], &mut out).is_some(), idx < 3);
    let mut short = [0.0; 2];
    assert!(resample(&data, &[0], &mut short).is_none());
}

/// An empty population cannot be resampled; `next_below(0)` is `None`.
#[kani::proof]
fn bootstrap_guards_refuse_empty_population() {
    let mut rng = SplitMix64::new(kani::any());
    let mut out = [0usize; 2];
    assert!(bootstrap_indices(0, &mut rng, &mut out).is_none());
    assert!(rng.next_below(0).is_none());
}
