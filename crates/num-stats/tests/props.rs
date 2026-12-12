//! Property tests: monotone cdfs, quantile roundtrips, p-values in
//! [0, 1], pdf non-negativity, symmetry identities, and the bootstrap's
//! determinism contract.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::float_cmp)] // exact identities (cdf(0) = 0.5) are the contract
#![allow(clippy::excessive_precision)] // oracle references are kept at full precision
#![allow(clippy::many_single_char_names)] // the math convention in fixtures
#![allow(clippy::type_complexity)] // fixture tuples are the test's shape
#![allow(clippy::indexing_slicing)] // fixtures are length-checked builders

use num_stats::{
    bootstrap_indices, chi2_sf, resample, two_sided_p, ChiSquared, FisherF, Normal, SplitMix64,
    StudentT,
};

/// Every distribution under test, as `(name, pdf, cdf)` boxes over the
/// same grid domains: (lo, hi).
fn families() -> Vec<(
    &'static str,
    f64,
    f64,
    Box<dyn Fn(f64) -> f64>,
    Box<dyn Fn(f64) -> f64>,
)> {
    let t = StudentT::new(5.0).unwrap();
    let c = ChiSquared::new(3.0).unwrap();
    let f = FisherF::new(4.0, 9.0).unwrap();
    vec![
        (
            "normal",
            -10.0,
            10.0,
            Box::new(move |x| Normal::standard().pdf(x)),
            Box::new(move |x| Normal::standard().cdf(x)),
        ),
        (
            "t(5)",
            -20.0,
            20.0,
            Box::new(move |x| t.pdf(x)),
            Box::new(move |x| t.cdf(x)),
        ),
        (
            "chi2(3)",
            0.0,
            40.0,
            Box::new(move |x| c.pdf(x)),
            Box::new(move |x| c.cdf(x)),
        ),
        (
            "F(4,9)",
            0.0,
            20.0,
            Box::new(move |x| f.pdf(x)),
            Box::new(move |x| f.cdf(x)),
        ),
    ]
}

/// The cdf is non-decreasing on a 0.05 grid and stays in [0, 1]; the
/// pdf is non-negative.
#[test]
fn cdf_monotone_and_pdf_nonnegative() {
    for (name, lo, hi, pdf, cdf) in families() {
        let mut prev = f64::NEG_INFINITY;
        let mut x = lo;
        while x <= hi + 1e-12 {
            let v = cdf(x);
            assert!(
                (0.0..=1.0).contains(&v),
                "{name}: cdf({x}) = {v} outside [0,1]"
            );
            assert!(v >= prev, "{name}: cdf decreased at {x}: {prev} -> {v}");
            assert!(pdf(x) >= 0.0, "{name}: pdf({x}) negative");
            prev = v;
            x += 0.05;
        }
        assert!(cdf(hi) > 0.9, "{name}: cdf covers the range");
    }
}

/// `cdf(quantile(p)) ~= p` over `p in (0, 1)`: 1e-8 for the t (the
/// median's f64 resolution limit) and 1e-9 for the rest.
#[test]
fn quantile_roundtrips() {
    let t = StudentT::new(5.0).unwrap();
    let c = ChiSquared::new(3.0).unwrap();
    let f = FisherF::new(4.0, 9.0).unwrap();
    let cases: [(
        &str,
        Box<dyn Fn(f64) -> f64>,
        Box<dyn Fn(f64) -> Option<f64>>,
        f64,
    ); 4] = [
        (
            "normal",
            Box::new(|x| Normal::standard().cdf(x)),
            Box::new(|p| Normal::standard().quantile(p)),
            1e-9,
        ),
        (
            "t(5)",
            Box::new(|x| t.cdf(x)),
            Box::new(|p| t.quantile(p)),
            1e-8,
        ),
        (
            "chi2(3)",
            Box::new(|x| c.cdf(x)),
            Box::new(|p| c.quantile(p)),
            1e-9,
        ),
        (
            "F(4,9)",
            Box::new(|x| f.cdf(x)),
            Box::new(|p| f.quantile(p)),
            1e-9,
        ),
    ];
    for (name, cdf, quantile, tol) in cases {
        for i in 1..=999 {
            let p = f64::from(i) / 1000.0;
            let x = quantile(p).unwrap();
            let back = cdf(x);
            assert!(
                (back - p).abs() <= tol,
                "{name}: cdf(quantile({p})) = {back} (tol {tol})"
            );
        }
    }
}

/// Symmetry: normal pdf/cdf and quantile mirror; t cdf mirrors.
#[test]
fn symmetry_identities() {
    let n = Normal::standard();
    for x in [0.1, 0.7, 1.96, 4.0] {
        assert_eq!(n.pdf(-x), n.pdf(x), "normal pdf is even");
        assert!(
            (n.cdf(-x) - (1.0 - n.cdf(x))).abs() <= 1e-15,
            "normal cdf mirror"
        );
        assert!(
            (n.quantile(1.0 - x / 10.0).unwrap() + n.quantile(x / 10.0).unwrap()).abs() <= 1e-10,
            "normal quantile mirror"
        );
    }
    assert_eq!(n.cdf(0.0), 0.5);
    let t = StudentT::new(7.0).unwrap();
    for x in [0.2, 1.0, 3.5, 12.0] {
        assert!(
            (t.cdf(-x) - (1.0 - t.cdf(x))).abs() <= 1e-15,
            "t cdf mirror"
        );
    }
    assert_eq!(t.cdf(0.0), 0.5);
    assert_eq!(t.quantile(0.5).unwrap(), 0.0, "t median is exact");
}

/// The two-sided t p-value agrees with `2(1 - cdf)` in the body and is
/// the tail-accurate form everywhere; the chi-squared sf complements
/// the cdf.
#[test]
fn p_value_identities() {
    for nu in [0.5, 1.0, 5.0, 30.0, 200.0] {
        let d = StudentT::new(nu).unwrap();
        for x in [0.0, 0.3, 1.0, 2.5, 5.0] {
            let p = d.two_sided_p(x);
            assert!((0.0..=1.0).contains(&p), "p in [0,1]: {p}");
            let two_sided = 2.0 * (1.0 - d.cdf(x));
            assert!(
                (p - two_sided).abs() <= 1e-10,
                "two-sided p vs 2(1-cdf) at nu={nu}, x={x}: {p} vs {two_sided}"
            );
            assert_eq!(p, two_sided_p(x, nu).unwrap());
        }
    }
    let c = ChiSquared::new(4.0).unwrap();
    for x in [0.1, 1.0, 5.0, 50.0] {
        let (cdf, sf) = (c.cdf(x), c.sf(x));
        assert!((cdf + sf - 1.0).abs() <= 1e-12, "cdf + sf = 1 at {x}");
        assert_eq!(sf, chi2_sf(x, 4.0).unwrap());
    }
}

/// Bootstrap determinism: one seed, one stream; distinct seeds differ;
/// every index is in range and the resampler reproduces direct
/// indexing.
#[test]
fn bootstrap_is_deterministic_and_indexed() {
    let data: Vec<f64> = (0..10).map(f64::from).collect();
    let draw = |seed: u64| {
        let mut rng = SplitMix64::new(seed);
        let mut idx = [0usize; 64];
        bootstrap_indices(data.len(), &mut rng, &mut idx).unwrap();
        idx
    };
    let a = draw(42);
    let b = draw(42);
    let c = draw(43);
    assert_eq!(a, b, "same seed, same stream");
    assert!(a.iter().all(|&i| i < data.len()), "indices in range");
    assert!(a != c, "different seeds differ");
    assert!(bootstrap_indices(0, &mut SplitMix64::new(1), &mut [0usize; 4]).is_none());

    let mut out = [0.0; 64];
    resample(&data, &a, &mut out).unwrap();
    for (o, &i) in out.iter().zip(a.iter()) {
        assert_eq!(*o, data[i]);
    }
    // out of bounds and length mismatch are refused, never a panic
    assert!(resample(&data, &[10], &mut [0.0]).is_none());
    assert!(resample(&data, &[0, 1], &mut [0.0]).is_none());
    // the bounded draw never exceeds its bound
    let mut rng = SplitMix64::new(7);
    for bound in [1u64, 2, 3, 10, 1024] {
        for _ in 0..32 {
            assert!(rng.next_below(bound).unwrap() < bound);
        }
    }
    assert!(rng.next_below(0).is_none());
}

/// The guard table: every constructor refuses out-of-domain
/// parameters and every quantile refuses p outside (0, 1); non-finite
/// evaluation points are total.
#[test]
fn guard_table() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Normal::new(0.0, bad).is_none(), "sigma = {bad}");
        assert!(StudentT::new(bad).is_none(), "nu = {bad}");
        assert!(ChiSquared::new(bad).is_none(), "k = {bad}");
        assert!(FisherF::new(bad, 1.0).is_none(), "d1 = {bad}");
        assert!(FisherF::new(1.0, bad).is_none(), "d2 = {bad}");
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(Normal::new(bad, 1.0).is_none(), "mu = {bad}");
    }
    assert!(Normal::new(0.0, 1.0).is_some());
    assert!(StudentT::new(0.1).is_some());
    assert!(ChiSquared::new(0.1).is_some());
    assert!(FisherF::new(0.1, 0.2).is_some());
    for bad in [0.0, 1.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
        assert!(
            Normal::standard().quantile(bad).is_none(),
            "normal p = {bad}"
        );
        assert!(
            StudentT::new(3.0).unwrap().quantile(bad).is_none(),
            "t p = {bad}"
        );
        assert!(
            ChiSquared::new(3.0).unwrap().quantile(bad).is_none(),
            "chi2 p = {bad}"
        );
        assert!(
            FisherF::new(3.0, 7.0).unwrap().quantile(bad).is_none(),
            "F p = {bad}"
        );
    }
    assert!(two_sided_p(0.0, 0.0).is_none());
    assert!(chi2_sf(0.0, -1.0).is_none());
}

/// The pdf's support-boundary limits and the non-finite evaluation
/// points are the documented contract.
#[test]
fn boundary_and_non_finite_values() {
    assert!(ChiSquared::new(1.0).unwrap().pdf(0.0).is_infinite());
    assert_eq!(ChiSquared::new(2.0).unwrap().pdf(0.0), 0.5);
    assert_eq!(ChiSquared::new(3.0).unwrap().pdf(0.0), 0.0);
    assert!(FisherF::new(1.0, 5.0).unwrap().pdf(0.0).is_infinite());
    assert_eq!(FisherF::new(2.0, 5.0).unwrap().pdf(0.0), 1.0);
    assert_eq!(FisherF::new(3.0, 5.0).unwrap().pdf(0.0), 0.0);
    assert_eq!(ChiSquared::new(2.0).unwrap().pdf(-1.0), 0.0);
    assert_eq!(FisherF::new(2.0, 5.0).unwrap().pdf(-1.0), 0.0);

    let n = Normal::standard();
    assert_eq!(n.cdf(f64::NEG_INFINITY), 0.0);
    assert_eq!(n.cdf(f64::INFINITY), 1.0);
    assert_eq!(n.pdf(f64::INFINITY), 0.0);
    assert!(n.cdf(f64::NAN).is_nan());
    assert!(n.pdf(f64::NAN).is_nan());

    let t = StudentT::new(5.0).unwrap();
    assert_eq!(t.cdf(f64::NEG_INFINITY), 0.0);
    assert_eq!(t.cdf(f64::INFINITY), 1.0);
    assert_eq!(t.pdf(f64::INFINITY), 0.0);
    assert!(t.cdf(f64::NAN).is_nan());
    assert!(t.two_sided_p(f64::NAN).is_nan());

    let c = ChiSquared::new(4.0).unwrap();
    assert_eq!(c.cdf(f64::NEG_INFINITY), 0.0);
    assert_eq!(c.cdf(f64::INFINITY), 1.0);
    assert_eq!(c.sf(f64::INFINITY), 0.0);
    assert_eq!(c.sf(-1.0), 1.0);
    assert_eq!(c.pdf(f64::INFINITY), 0.0);
    assert!(c.cdf(f64::NAN).is_nan());
    assert!(c.sf(f64::NAN).is_nan());
    assert!(c.pdf(f64::NAN).is_nan());

    let f = FisherF::new(3.0, 7.0).unwrap();
    assert_eq!(f.cdf(-1.0), 0.0);
    assert_eq!(f.cdf(f64::INFINITY), 1.0);
    assert_eq!(f.pdf(f64::INFINITY), 0.0);
    assert!(f.cdf(f64::NAN).is_nan());

    // a reflected log-gamma parameter (nu < 1 halves below 1/2)
    assert!(StudentT::new(0.3).unwrap().cdf(1.0) > 0.5);
}
