//! Oracle differentials: hardcoded published table values, closed-form
//! special cases (a second formulation), and Simpson integration of the
//! pdf against the cdf.
//!
//! Lineage of the table values: standard statistical tables (Fisher &
//! Yates; the NIST/SEMATECH e-Handbook of Statistical Methods 1.3.6.7
//! carries the same critical values). Each table entry is 3-4
//! significant digits; the extended reference beside it was computed
//! independently with mpmath 1.4.1 (dps = 50) by inverting the
//! corresponding incomplete-beta/gamma cdf, and agrees with the table
//! at the table's published precision. The tests assert against the
//! extended reference at 1e-9 relative (far inside every table's own
//! rounding).
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::float_cmp)] // exact identities (cdf(0) = 0.5) are the contract
#![allow(clippy::excessive_precision)] // oracle references are kept at full precision
#![allow(clippy::many_single_char_names)] // the math convention in fixtures
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
// fixture grid indices are small integers; f64 is exact for them

use num_stats::{chi2_sf, erf, two_sided_p, ChiSquared, FisherF, Normal, StudentT};

const SQRT_2: f64 = std::f64::consts::SQRT_2;

/// Relative tolerance against the extended references.
const REL: f64 = 1e-9;

fn close(got: f64, want: f64, tol: f64, what: &str) {
    let err = (got - want).abs();
    let bound = tol * want.abs().max(1.0);
    assert!(
        err <= bound,
        "{what}: got {got}, want {want} (err {err} > {bound})"
    );
}

/// Composite Simpson quadrature (n even).
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut s = f(a) + f(b);
    for i in 1..n {
        let x = a + h * i as f64;
        s += if i % 2 == 0 { 2.0 } else { 4.0 } * f(x);
    }
    s * h / 3.0
}

/// The normal: `Φ(1.959963984540054) = 0.975` (the two-sided 95%
/// critical value) and `Φ⁻¹` inverts it; extended references:
/// `z_0.975 = 1.9599639845400542`, `z_0.999 = 3.0902323061678135`,
/// `Φ(1) = 0.8413447460685429`, `Φ(-2) = 0.022750131948179207`.
#[test]
fn normal_matches_tables() {
    let n = Normal::standard();
    close(n.cdf(1.959_963_984_540_054), 0.975, 1e-12, "Phi(z_0.975)");
    close(
        n.quantile(0.975).unwrap(),
        1.959_963_984_540_054,
        REL,
        "z_0.975",
    );
    close(
        n.quantile(0.999).unwrap(),
        3.090_232_306_167_813_5,
        REL,
        "z_0.999",
    );
    close(n.cdf(1.0), 0.841_344_746_068_542_9, 1e-14, "Phi(1)");
    close(n.cdf(-2.0), 0.022_750_131_948_179_207, 1e-14, "Phi(-2)");

    // Independent approximation: Abramowitz & Stegun 7.1.26 erf
    // (documented max error 1.5e-7) as a second formulation.
    let as_erf = |x: f64| {
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let x = x.abs();
        let t = 1.0 / (1.0 + 0.327_591_1 * x);
        let y = 1.0
            - (((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736)
                * t
                + 0.254_829_592)
                * t
                * (-x * x).exp());
        sign * y
    };
    for z in [-3.0, -1.5, -0.4, 0.0, 0.7, 2.5] {
        let want = f64::midpoint(1.0, as_erf(z / SQRT_2));
        close(n.cdf(z), want, 2e-7, "normal cdf vs A&S 7.1.26");
        close(
            erf(z / SQRT_2),
            as_erf(z / SQRT_2),
            2e-7,
            "erf vs A&S 7.1.26",
        );
    }
}

/// Student t: `t_0.975(10) = 2.228` (published), extended 2.2281388519862747;
/// `t_0.975(1) = 12.706`, `t_0.95(30) = 1.697`, `t_0.995(5) = 4.032`.
/// Closed forms: `t(1)` is Cauchy (`1/2 + atan(x)/π`), `t(2)` is
/// `1/2 + x/(2√(2+x²))`.
#[test]
fn student_t_matches_tables_and_closed_forms() {
    let d = StudentT::new(10.0).unwrap();
    close(
        d.quantile(0.975).unwrap(),
        2.228_138_851_986_274_7,
        REL,
        "t_0.975(10)",
    );
    close(
        d.cdf(2.228_138_851_986_274_7),
        0.975,
        REL,
        "F_t(2.228..., 10)",
    );
    close(
        StudentT::new(1.0).unwrap().quantile(0.975).unwrap(),
        12.706_204_736_174_705,
        REL,
        "t_0.975(1)",
    );
    close(
        StudentT::new(30.0).unwrap().quantile(0.95).unwrap(),
        1.697_260_886_593_958,
        REL,
        "t_0.95(30)",
    );
    close(
        StudentT::new(5.0).unwrap().quantile(0.995).unwrap(),
        4.032_142_983_555_228,
        REL,
        "t_0.995(5)",
    );

    let cauchy = StudentT::new(1.0).unwrap();
    let t2 = StudentT::new(2.0).unwrap();
    for x in [-8.0, -2.0, -0.3, 0.0, 0.3, 2.0, 8.0] {
        close(
            cauchy.cdf(x),
            0.5 + x.atan() / std::f64::consts::PI,
            1e-12,
            "t(1) = Cauchy",
        );
        close(
            t2.cdf(x),
            0.5 + x / (2.0 * (2.0 + x * x).sqrt()),
            1e-12,
            "t(2) closed form",
        );
    }
}

/// Chi-squared: `χ²_0.95(5) = 11.070` (published), extended
/// 11.070497693516354; `χ²_0.99(10) = 23.209`, `χ²_0.95(1) = 3.841`.
/// Closed form: `chi²(2)` is exponential, `cdf = 1 - e^{-x/2}`.
#[test]
fn chi_squared_matches_tables_and_closed_form() {
    let d = ChiSquared::new(5.0).unwrap();
    close(
        d.quantile(0.95).unwrap(),
        11.070_497_693_516_354,
        REL,
        "chi2_0.95(5)",
    );
    close(
        d.cdf(11.070_497_693_516_354),
        0.95,
        REL,
        "F_chi2(11.070..., 5)",
    );
    close(
        ChiSquared::new(10.0).unwrap().quantile(0.99).unwrap(),
        23.209_251_158_954_36,
        REL,
        "chi2_0.99(10)",
    );
    close(
        ChiSquared::new(1.0).unwrap().quantile(0.95).unwrap(),
        3.841_458_820_694_126,
        REL,
        "chi2_0.95(1)",
    );

    let exp2 = ChiSquared::new(2.0).unwrap();
    for x in [0.1, 0.5, 1.0, 4.0, 12.0] {
        close(
            exp2.cdf(x),
            1.0 - (-x / 2.0).exp(),
            1e-14,
            "chi2(2) = Exp(1/2)",
        );
        close(exp2.sf(x), (-x / 2.0).exp(), 1e-14, "chi2(2) sf");
    }
}

/// Fisher F: `F_0.95(3,7) = 4.35` (published), extended
/// 4.346831399907818; `F_0.99(5,10) = 5.64`, `F_0.95(1,1) = 161.4`.
/// Closed form: `F(2, m)` has `cdf = 1 - (1 + 2x/m)^{-m/2}`.
#[test]
fn fisher_f_matches_tables_and_closed_form() {
    let d = FisherF::new(3.0, 7.0).unwrap();
    close(
        d.quantile(0.95).unwrap(),
        4.346_831_399_907_818,
        REL,
        "F_0.95(3,7)",
    );
    close(
        d.cdf(4.346_831_399_907_818),
        0.95,
        REL,
        "F_F(4.346..., 3, 7)",
    );
    close(
        FisherF::new(5.0, 10.0).unwrap().quantile(0.99).unwrap(),
        5.636_326_187_669_079,
        REL,
        "F_0.99(5,10)",
    );
    close(
        FisherF::new(1.0, 1.0).unwrap().quantile(0.95).unwrap(),
        161.447_638_797_588_5,
        REL,
        "F_0.95(1,1)",
    );

    let d2 = FisherF::new(2.0, 9.0).unwrap();
    for x in [0.05_f64, 0.5, 1.0, 3.0, 10.0] {
        let want: f64 = 1.0 - (1.0 + 2.0 * x / 9.0).powf(-4.5);
        close(d2.cdf(x), want, 1e-12, "F(2,m) closed form");
    }
}

/// Hypothesis helpers from the tables: `two_sided_p(2.228..., 10) = 0.05`
/// and `chi2_sf(11.070..., 5) = 0.05`, in [0, 1] everywhere.
#[test]
fn hypothesis_helpers_match_tables() {
    close(
        two_sided_p(2.228_138_851_986_274_7, 10.0).unwrap(),
        0.05,
        REL,
        "two-sided t p",
    );
    close(
        chi2_sf(11.070_497_693_516_354, 5.0).unwrap(),
        0.05,
        REL,
        "chi2 sf",
    );
    for t in [-9.0, -1.0, 0.0, 1.0, 9.0] {
        let p = two_sided_p(t, 7.0).unwrap();
        assert!((0.0..=1.0).contains(&p), "t p-value in [0,1]: {p}");
    }
    for x in [-1.0, 0.0, 0.5, 5.0, 500.0] {
        let p = chi2_sf(x, 4.0).unwrap();
        assert!((0.0..=1.0).contains(&p), "chi2 sf in [0,1]: {p}");
    }
}

/// The pdf integrates to the cdf's increment: composite Simpson
/// (n = 2000) over `[q(1e-3), q(1-1e-3)]` agrees with
/// `cdf(b) - cdf(a)` to 1e-8 - and that increment is `1 - 2e-3` to
/// 1e-12, so the pdf's total mass is 1 up to the documented tail bound.
fn check_mass(
    name: &str,
    pdf: impl Fn(f64) -> f64,
    cdf: impl Fn(f64) -> f64,
    quantile: impl Fn(f64) -> Option<f64>,
) {
    let a = quantile(1e-3).unwrap();
    let b = quantile(1.0 - 1e-3).unwrap();
    let mass = simpson(pdf, a, b, 20_000);
    let increment = cdf(b) - cdf(a);
    assert!(
        (mass - increment).abs() <= 1e-8,
        "{name}: simpson(pdf) = {mass} vs cdf increment {increment}"
    );
    assert!(
        (increment - 0.998).abs() <= 1e-12,
        "{name}: central mass {increment} != 1 - 2e-3"
    );
}

#[test]
fn pdf_integrates_to_cdf_increment() {
    check_mass(
        "normal",
        |x| Normal::standard().pdf(x),
        |x| Normal::standard().cdf(x),
        |p| Normal::standard().quantile(p),
    );
    let t = StudentT::new(10.0).unwrap();
    check_mass("t(10)", |x| t.pdf(x), |x| t.cdf(x), |p| t.quantile(p));
    let c = ChiSquared::new(5.0).unwrap();
    check_mass("chi2(5)", |x| c.pdf(x), |x| c.cdf(x), |p| c.quantile(p));
    let f = FisherF::new(3.0, 7.0).unwrap();
    check_mass("F(3,7)", |x| f.pdf(x), |x| f.cdf(x), |p| f.quantile(p));
}
