//! MCMC-specific proposal generation for Metropolis-Hastings sampling.
//!
//! This module implements random-walk proposals with appropriate constraints
//! for each distribution type. These proposals are specific to MCMC and
//! should not be confused with other inference methods' proposal mechanisms.

use aleator_distributions::distribution::{Distribution, normal};
use fastrand::Rng;
use tracing::trace;

/// Generate a Metropolis-Hastings random walk proposal.
#[allow(clippy::arithmetic_side_effects)] // Statistical computations require arithmetic
///
/// Each distribution type has specific proposal strategies:
/// - Normal: Gaussian random walk
/// - Beta/Uniform: Logit-normal proposals with bounds
/// - Bernoulli: Deterministic flip
/// - Discrete: Uniform selection over support
pub fn generate_mh_proposal(distribution: &Distribution, current: f64, step_size: f64, rng: &mut Rng) -> f64 {
    trace!(
        distribution = distribution.type_name(),
        current = current,
        step_size = step_size,
        "Generating MCMC proposal"
    );

    match distribution {
        Distribution::Normal { .. } => {
            // Gaussian random walk: θ' ~ N(θ, σ²)
            normal(current, step_size).sample(rng)
        }

        Distribution::Beta { .. } => {
            // Logit-normal random walk for (0,1) constraint
            let safe_current = current.clamp(1e-8, 1.0 - 1e-8);
            let logit_current = (safe_current / (1.0 - safe_current)).ln();
            let logit_proposed = normal(logit_current, step_size).sample(rng);

            // Transform back with numerical stability
            let exp_logit = logit_proposed.exp();
            if exp_logit.is_infinite() {
                if logit_proposed > 0.0 { 1.0 - 1e-8 } else { 1e-8 }
            } else {
                (exp_logit / (1.0 + exp_logit)).clamp(1e-8, 1.0 - 1e-8)
            }
        }

        Distribution::Gamma { .. } | Distribution::InverseGamma { .. } => {
            // Log-normal random walk for positive constraint
            let safe_current = current.max(1e-300);
            let log_current = safe_current.ln();
            let log_proposed = normal(log_current, step_size).sample(rng);
            log_proposed.min(700.0).exp()
        }

        Distribution::Uniform { min, max } => {
            // Reflected Gaussian walk with known bounds
            let range = max - min;
            let scaled_step = step_size * range;
            let mut proposed = normal(current, scaled_step).sample(rng);

            // Reflect until within bounds
            while proposed < *min || proposed > *max {
                if proposed < *min {
                    proposed = 2.0f64.mul_add(*min, -proposed);
                } else {
                    proposed = 2.0f64.mul_add(*max, -proposed);
                }
            }
            proposed
        }

        Distribution::Bernoulli { .. } => {
            // Deterministic flip
            1.0 - current
        }

        Distribution::DiscreteUniform { min, max } => {
            // Uniform over discrete support
            let n_values = (max - min + 1) as u32;
            f64::from(*min + rng.u32(0..n_values) as i32)
        }

        Distribution::Binomial { n, .. } => {
            // Reflected random walk on integers {0, ..., n}
            let n = *n as i32;
            let step = (rng.f64() - 0.5) * step_size * f64::from(n);
            let mut proposed = (current + step).round();

            // Reflect to stay in bounds
            while proposed < 0.0 || proposed > f64::from(n) {
                if proposed < 0.0 {
                    proposed = -proposed;
                } else {
                    proposed = 2.0f64.mul_add(f64::from(n), -proposed);
                }
            }
            proposed
        }

        // Default Gaussian random walk for other distributions
        _ => normal(current, step_size).sample(rng),
    }
}

/// Compute log Jacobian adjustment for constrained parameters.
///
/// For proposal q(y'|y) = N(y', y, σ²) in transformed space y = g(x),
/// the acceptance ratio needs adjustment by the Jacobian.
pub fn log_jacobian_adjustment(distribution: &Distribution, current: f64, proposed: f64) -> f64 {
    match distribution {
        Distribution::Beta { .. } => {
            // Logit transform Jacobian
            let safe_current = current.clamp(1e-8, 1.0 - 1e-8);
            let safe_proposed = proposed.clamp(1e-8, 1.0 - 1e-8);

            let log_j_current = -(safe_current * (1.0 - safe_current)).ln();
            let log_j_proposed = -(safe_proposed * (1.0 - safe_proposed)).ln();

            log_j_current - log_j_proposed
        }
        Distribution::Gamma { .. } | Distribution::InverseGamma { .. } => {
            // Log transform Jacobian
            let safe_current = current.max(1e-300);
            let safe_proposed = proposed.max(1e-300);

            safe_current.ln() - safe_proposed.ln()
        }
        _ => 0.0, // No adjustment for unconstrained distributions
    }
}

/// Check if distribution has tractable discrete support for exact sampling.
#[allow(clippy::arithmetic_side_effects)] // Range calculations are safe for small discrete distributions
pub fn is_discrete_tractable(distribution: &Distribution) -> bool {
    match distribution {
        Distribution::Bernoulli { .. } => true,
        Distribution::DiscreteUniform { min, max } if (max - min) <= 10 => true,
        _ => false,
    }
}

/// Get discrete support for exact conditional sampling.
#[allow(clippy::arithmetic_side_effects)] // Range calculations verified by tractability check
///
/// Returns None for continuous distributions or discrete distributions
/// with intractable support.
pub fn discrete_support(distribution: &Distribution) -> Option<Vec<f64>> {
    match distribution {
        Distribution::Bernoulli { .. } => Some(vec![0.0, 1.0]),
        Distribution::DiscreteUniform { min, max } if (max - min) <= 10 => Some((*min..=*max).map(f64::from).collect()),
        _ => None,
    }
}

/// Get the standard deviation for Normal distribution (used for step size initialization).
pub fn normal_std(distribution: &Distribution) -> Option<f64> {
    match distribution {
        Distribution::Normal { std, .. } => Some(*std),
        _ => None,
    }
}
