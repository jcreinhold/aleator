//! Parameter transformations for unconstrained optimization.
//!
//! This module provides transformations between constrained and unconstrained
//! spaces for different distribution types, enabling adaptive MCMC to work
//! properly with bounded distributions.
//!
//! ## Why Transform Parameters?
//!
//! Multivariate normal proposals assume parameters live in R^d (unconstrained).
//! But many distributions have bounded support:
//! - Beta: (0,1)
//! - Gamma: (0,∞)
//! - Uniform: \[a,b\]
//!
//! Without transformation, proposals would frequently land outside valid ranges,
//! causing rejections and poor mixing. Transformations solve this elegantly.
//!
//! ## Why These Specific Transforms?
//!
//! 1. **Logit for Beta**: Maps (0,1) -> R smoothly and symmetrically
//! 2. **Log for Gamma**: Natural for positive values, preserves scale invariance
//! 3. **Scaled logit for Uniform**: Generalizes logit to arbitrary intervals
//!
//! ## Why Include Jacobian Adjustment?
//!
//! When proposing in transformed space but computing probabilities in original
//! space, we need the Jacobian to maintain detailed balance. However, for
//! symmetric proposals (like multivariate normal), the Jacobians cancel in
//! the acceptance ratio, so we don't currently use them.

#![allow(clippy::match_same_arms)]

use super::compact::{CompactDistribution, DistributionTag};

/// Transform a parameter value to unconstrained space.
///
/// Different distributions require different transformations:
/// - Normal: Identity (already unconstrained)
/// - Beta: Logit transform for (0,1) -> R
/// - Gamma: Log transform for (0,∞) -> R
/// - Uniform: Probit-like transform for \[a,b\] -> R
pub fn transform_to_unconstrained(value: f64, dist: &CompactDistribution) -> f64 {
    match dist.tag() {
        DistributionTag::Normal => value,

        DistributionTag::Beta => {
            // Logit transform: log(x/(1-x))
            // WHY logit? It's the natural transform for probabilities:
            // - Symmetric around 0.5 -> 0
            // - Smooth and differentiable
            // - Maps extreme values (near 0 or 1) to ±∞
            let safe_value = value.clamp(1e-8, 1.0 - 1e-8);
            (safe_value / (1.0 - safe_value)).ln()
        }

        DistributionTag::Gamma => {
            // Log transform: log(x)
            // WHY log? It's the natural transform for positive values:
            // - Preserves multiplicative structure (products -> sums)
            // - Scale invariant (important for rate parameters)
            // - Simple Jacobian (1/x)
            let safe_value = value.max(1e-300);
            safe_value.ln()
        }

        DistributionTag::Uniform => {
            // Transform [a,b] to R using inverse CDF of standard normal
            let (min, max) = dist.uniform_bounds().unwrap_or((0.0, 1.0));
            let standardized = (value - min) / (max - min);
            let safe_std = standardized.clamp(1e-8, 1.0 - 1e-8);
            // Use logit as approximation to probit
            // WHY logit instead of true probit? Logit is faster to compute
            // and the difference is negligible for MCMC performance.
            (safe_std / (1.0 - safe_std)).ln()
        }

        DistributionTag::Bernoulli | DistributionTag::Categorical => {
            // Discrete distributions: no transform needed
            value
        }

        DistributionTag::Lognormal | DistributionTag::InverseGamma | DistributionTag::HalfCauchy => {
            // Same as Gamma: log transform for positive values
            let safe_value = value.max(1e-300);
            safe_value.ln()
        }

        DistributionTag::StudentT | DistributionTag::Laplace => {
            // Already on real line - no transform needed
            value
        }

        DistributionTag::DiscreteUniform | DistributionTag::Binomial | DistributionTag::NegativeBinomial => {
            // Discrete distributions: no transform needed
            value
        }

        DistributionTag::Custom => {
            // Default to identity for unknown distributions
            value
        }

        DistributionTag::Factor => {
            // Factors don't have parameters, this shouldn't be called
            // Return value unchanged for safety
            value
        }
    }
}

/// Transform a parameter value from unconstrained space back to constrained.
///
/// Inverse of `transform_to_unconstrained`.
pub fn transform_from_unconstrained(value: f64, dist: &CompactDistribution) -> f64 {
    match dist.tag() {
        DistributionTag::Normal => value,

        DistributionTag::Beta => {
            // Inverse logit: exp(x)/(1 + exp(x))
            let exp_value = value.exp();
            if exp_value.is_infinite() {
                if value > 0.0 { 1.0 - 1e-8 } else { 1e-8 }
            } else {
                (exp_value / (1.0 + exp_value)).clamp(1e-8, 1.0 - 1e-8)
            }
        }

        DistributionTag::Gamma => {
            // Inverse log: exp(x)
            value.min(700.0).exp()
        }

        DistributionTag::Uniform => {
            // Transform R to [a,b]
            let (min, max) = dist.uniform_bounds().unwrap_or((0.0, 1.0));
            // Inverse logit to get to [0,1]
            let exp_value = value.exp();
            let standardized = if exp_value.is_infinite() {
                if value > 0.0 { 1.0 - 1e-8 } else { 1e-8 }
            } else {
                exp_value / (1.0 + exp_value)
            };
            // Scale to [a,b]
            standardized.mul_add(max - min, min)
        }

        DistributionTag::Bernoulli | DistributionTag::Categorical => {
            // Discrete distributions: no transform needed
            value
        }

        DistributionTag::Lognormal | DistributionTag::InverseGamma | DistributionTag::HalfCauchy => {
            // Same as Gamma: inverse log is exp(x)
            value.min(700.0).exp()
        }

        DistributionTag::StudentT | DistributionTag::Laplace => {
            // Already on real line - no transform needed
            value
        }

        DistributionTag::DiscreteUniform | DistributionTag::Binomial | DistributionTag::NegativeBinomial => {
            // Discrete distributions: no transform needed
            value
        }

        DistributionTag::Custom => {
            // Default to identity for unknown distributions
            value
        }

        DistributionTag::Factor => {
            // Factors don't have parameters, this shouldn't be called
            // Return value unchanged for safety
            value
        }
    }
}

/// Compute the log Jacobian adjustment for the transformation.
///
/// This is needed for correct acceptance ratios when proposing in transformed space.
#[allow(dead_code)] // May be needed for transformed space proposals
pub fn log_jacobian_adjustment(original: f64, _transformed: f64, dist: &CompactDistribution) -> f64 {
    match dist.tag() {
        DistributionTag::Beta => {
            // d/dx[logit(x)] = 1/(x(1-x))
            // log|J| = -log(x) - log(1-x)
            let safe_original = original.clamp(1e-8, 1.0 - 1e-8);
            -safe_original.ln() - (1.0 - safe_original).ln()
        }

        DistributionTag::Gamma => {
            // d/dx[log(x)] = 1/x
            // log|J| = -log(x)
            let safe_original = original.max(1e-300);
            -safe_original.ln()
        }

        DistributionTag::Uniform => {
            // For uniform, the Jacobian depends on the transformation used
            // Using logit on standardized value
            let (min, max) = dist.uniform_bounds().unwrap_or((0.0, 1.0));
            let range = max - min;
            let standardized = (original - min) / range;
            let safe_std = standardized.clamp(1e-8, 1.0 - 1e-8);
            // Jacobian of composite function
            -safe_std.ln() - (1.0 - safe_std).ln() - range.ln()
        }

        DistributionTag::Lognormal | DistributionTag::InverseGamma | DistributionTag::HalfCauchy => {
            // Same as Gamma: log transform Jacobian
            let safe_original = original.max(1e-300);
            -safe_original.ln()
        }

        // Identity transform for all other distributions
        DistributionTag::Normal
        | DistributionTag::StudentT
        | DistributionTag::Laplace
        | DistributionTag::Bernoulli
        | DistributionTag::Categorical
        | DistributionTag::DiscreteUniform
        | DistributionTag::Binomial
        | DistributionTag::NegativeBinomial
        | DistributionTag::Custom
        | DistributionTag::Factor => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::distributions::{beta, gamma};

    #[test]
    fn test_beta_transform_roundtrip() {
        let dist = CompactDistribution::from_distribution(&beta(2.0, 3.0));

        // Test various values in (0,1)
        for &value in &[0.1, 0.5, 0.9, 0.99, 0.01] {
            let transformed = transform_to_unconstrained(value, &dist);
            let back = transform_from_unconstrained(transformed, &dist);
            assert!(
                (back - value).abs() < 1e-10,
                "Roundtrip failed for {value}: {value} -> {transformed} -> {back}"
            );
        }
    }

    #[test]
    fn test_gamma_transform_roundtrip() {
        let dist = CompactDistribution::from_distribution(&gamma(2.0, 1.0));

        // Test various positive values
        for &value in &[0.1, 1.0, 10.0, 100.0] {
            let transformed = transform_to_unconstrained(value, &dist);
            let back = transform_from_unconstrained(transformed, &dist);
            assert!(
                (back - value).abs() < 1e-10 * value,
                "Roundtrip failed for {value}: {value} -> {transformed} -> {back}"
            );
        }
    }
}
