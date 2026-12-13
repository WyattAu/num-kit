//! GARCH(1,1) maximum likelihood by grid plus pattern-search
//! refinement.

use libm::log;

/// Minimum series length for a GARCH fit: below this the likelihood is
/// dominated by the initialization and the optimizer has no power.
pub const GARCH_MIN_LEN: usize = 50;

/// Strict-stationarity cap on `alpha + beta` enforced by the
/// optimizer: every returned fit satisfies `alpha + beta < 1`.
const MAX_PERSISTENCE: f64 = 0.999;

/// Absolute step tolerance of the pattern search (alpha and beta).
const STEP_TOL: f64 = 1e-6;

/// Relative step tolerance of the pattern search (omega).
const OMEGA_REL_TOL: f64 = 1e-6;

/// Likelihood-evaluation cap: exhausting it without convergence is a
/// documented `None`.
const MAX_EVALS: usize = 2000;

/// Relative likelihood improvement a pattern-search move must deliver
/// to count: on the flat (alpha, beta) ridge micro-improvements would
/// otherwise keep the steps large forever.
const MIN_IMPROVEMENT_REL: f64 = 1e-12;

/// Pattern-search move limit: after this many successful moves at one
/// step size, the step halves anyway (the classic safeguard against
/// walking a flat ridge to the evaluation cap).
const MOVE_LIMIT: u32 = 4;

/// `ln(2*pi)`.
const LN_2PI: f64 = 1.837_877_066_409_345_5;

/// Fitted GARCH(1,1) parameters (zero-mean returns).
///
/// `sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GarchParams {
    /// Constant term of the conditional variance.
    pub omega: f64,
    /// ARCH coefficient (reaction to the last squared return).
    pub alpha: f64,
    /// GARCH coefficient (persistence of the conditional variance).
    pub beta: f64,
}

/// Negative Gaussian quasi-log-likelihood of `squared` returns for one
/// parameter triple, with the conditional variance initialized at
/// `init`. Infinite when the variance leaves the positive finite
/// domain.
fn neg_log_likelihood(squared: &[f64], omega: f64, alpha: f64, beta: f64, init: f64) -> f64 {
    let mut var = init;
    let mut nll = 0.0;
    for &r2 in squared {
        if var <= 0.0 || !var.is_finite() {
            return f64::INFINITY;
        }
        nll += 0.5 * (LN_2PI + log(var) + r2 / var);
        var = omega + alpha * r2 + beta * var;
    }
    nll
}

/// Whether the triple lies in the optimizer's feasible set.
fn feasible(omega: f64, alpha: f64, beta: f64) -> bool {
    omega > 0.0
        && omega.is_finite()
        && alpha >= 0.0
        && beta >= 0.0
        && alpha + beta <= MAX_PERSISTENCE
}

/// One coordinate's pattern step: try `x + step` then `x - step`
/// through `eval` (which returns the candidate likelihood, or
/// infinity for an infeasible point); accept the first candidate that
/// beats `nll` by more than `gain`, else halve the step. A coordinate
/// that moves [`MOVE_LIMIT`] times at one step size halves it too.
/// Returns the (possibly unchanged) coordinate and its likelihood.
fn pattern_step(
    x: f64,
    step: &mut f64,
    streak: &mut u32,
    nll: f64,
    gain: f64,
    mut eval: impl FnMut(f64) -> f64,
) -> (f64, f64) {
    for delta in [*step, -*step] {
        let cand_x = x + delta;
        let cand = eval(cand_x);
        if cand < nll - gain {
            *streak += 1;
            if *streak >= MOVE_LIMIT {
                *step *= 0.5;
                *streak = 0;
            }
            return (cand_x, cand);
        }
    }
    *step *= 0.5;
    *streak = 0;
    (x, nll)
}

/// GARCH(1,1) maximum-likelihood fit of `returns` (assumed zero mean).
///
/// The model is `r_t = sigma_t * eps_t` with `eps_t` iid standard
/// normal and `sigma_t^2 = omega + alpha r_{t-1}^2 + beta
/// sigma_{t-1}^2` (Gaussian quasi-likelihood - the estimator is
/// consistent for the parameters even when the innovations are not
/// normal). The conditional variance is initialized at the sample
/// variance.
///
/// The optimizer is a documented two-stage search over the feasible
/// set `omega > 0, alpha >= 0, beta >= 0, alpha + beta <= 0.999`:
///
/// 1. **Grid**: `alpha` in `{0, 0.02, ..., 0.30}` x `beta` in
///    `{0, 0.05, ..., 0.95}` with `omega = s^2 (1 - alpha - beta)`
///    (variance targeting), keeping the best likelihood.
/// 2. **Pattern search** from the best grid point: coordinate moves
///    of `+/- step` (omega relative, alpha/beta absolute), steps
///    halved whenever no move improves by more than `1e-12` relative
///    (and after 4 successful moves at one step size). Converged when
///    `step < 1e-6`
///    (omega relative `1e-6`, alpha/beta absolute) or after
///    `MAX_EVALS` evaluations.
///
/// Returns `None` when `returns.len() < GARCH_MIN_LEN`, an entry is
/// non-finite, the sample variance is not positive, or the search does
/// not converge within the evaluation cap. Every `Some` result
/// satisfies `alpha + beta < 1`.
#[must_use]
#[allow(clippy::cast_precision_loss)] // a slice length is far below 2^53
#[allow(clippy::many_single_char_names)] // omega/alpha/beta are the model's names
pub fn garch11_fit(returns: &[f64]) -> Option<GarchParams> {
    let n = returns.len();
    if n < GARCH_MIN_LEN || !returns.iter().all(|v| v.is_finite()) {
        return None;
    }
    let squared: alloc::vec::Vec<f64> = returns.iter().map(|r| r * r).collect();
    let m = returns.iter().sum::<f64>() / n as f64;
    let var = squared.iter().sum::<f64>() / n as f64 - m * m;
    if var <= 0.0 || !var.is_finite() {
        return None;
    }

    // Stage 1: variance-targeted grid.
    let mut best: Option<(f64, f64, f64, f64)> = None; // (nll, omega, alpha, beta)
    for i in 0..=15u32 {
        let alpha = f64::from(i) * 0.02;
        for j in 0..=19u32 {
            let beta = f64::from(j) * 0.05;
            if alpha + beta > 0.95 {
                continue;
            }
            let omega = var * (1.0 - alpha - beta);
            if !feasible(omega, alpha, beta) {
                continue;
            }
            let nll = neg_log_likelihood(&squared, omega, alpha, beta, var);
            if nll.is_finite() && best.is_none_or(|b| nll < b.0) {
                best = Some((nll, omega, alpha, beta));
            }
        }
    }
    let (mut nll, mut omega, mut alpha, mut beta) = best?;

    // Stage 2: per-coordinate pattern search. Each coordinate tries
    // +step then -step; a coordinate that finds no gain above the
    // threshold halves ITS step, so a flat coordinate cannot keep the
    // others' steps alive, and the move limit stops ridge-walking.
    let mut step_o = omega * 0.5;
    let mut step_a = 0.05;
    let mut step_b = 0.05;
    let mut streak_o = 0u32;
    let mut streak_a = 0u32;
    let mut streak_b = 0u32;
    let mut evals = 0usize;
    let mut converged = false;
    while evals < MAX_EVALS {
        let gain = MIN_IMPROVEMENT_REL * nll.abs().max(1.0);

        (omega, nll) = pattern_step(omega, &mut step_o, &mut streak_o, nll, gain, |o| {
            if feasible(o, alpha, beta) {
                evals += 1;
                neg_log_likelihood(&squared, o, alpha, beta, var)
            } else {
                f64::INFINITY
            }
        });

        (alpha, nll) = pattern_step(alpha, &mut step_a, &mut streak_a, nll, gain, |a| {
            if feasible(omega, a, beta) {
                evals += 1;
                neg_log_likelihood(&squared, omega, a, beta, var)
            } else {
                f64::INFINITY
            }
        });

        (beta, nll) = pattern_step(beta, &mut step_b, &mut streak_b, nll, gain, |b| {
            if feasible(omega, alpha, b) {
                evals += 1;
                neg_log_likelihood(&squared, omega, alpha, b, var)
            } else {
                f64::INFINITY
            }
        });

        if step_o < omega * OMEGA_REL_TOL && step_a < STEP_TOL && step_b < STEP_TOL {
            converged = true;
            break;
        }
    }
    if !converged || !nll.is_finite() || alpha + beta >= 1.0 || !feasible(omega, alpha, beta) {
        return None;
    }
    Some(GarchParams { omega, alpha, beta })
}
