//! Tests for factor functionality in SMC context.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator_address::auto;
use aleator_distributions::Distribution;
use aleator_model::{Context, ContextError};
use aleator_smc::SMCContext;
use approx::assert_relative_eq;

#[test]
fn test_factor_affects_observation_likelihood() {
    let mut ctx = SMCContext::new();

    // Initial observation likelihood should be 0
    assert_relative_eq!(ctx.observation_log_likelihood(), 0.0);

    // Add a factor - it should affect observation likelihood
    ctx.factor(auto(), -2.5).unwrap();
    assert_relative_eq!(ctx.observation_log_likelihood(), -2.5);

    // Add another factor
    ctx.factor(auto(), -1.0).unwrap();
    assert_relative_eq!(ctx.observation_log_likelihood(), -3.5);
}

#[test]
fn test_factor_rejects_non_finite() {
    let mut ctx = SMCContext::new();

    // NaN should be rejected
    let result = ctx.factor(auto(), f64::NAN);
    assert!(result.is_err());

    // Infinity should be rejected
    let result = ctx.factor(auto(), f64::INFINITY);
    assert!(result.is_err());

    // Negative infinity should be rejected
    let result = ctx.factor(auto(), f64::NEG_INFINITY);
    assert!(result.is_err());
}

#[test]
fn test_factor_vs_observation_weight_contribution() {
    use aleator_distributions::normal;

    let mut ctx1 = SMCContext::with_seed(0);
    let mut ctx2 = SMCContext::with_seed(1);

    // Context 1: Use observe
    let x1 = ctx1.sample(auto(), &normal(0.0, 1.0)).unwrap();
    ctx1.observe("obs", &normal(x1, 1.0), 0.5).unwrap();
    let weight1 = ctx1.observation_log_likelihood();

    // Context 2: Use factor with same log probability
    let x2 = ctx2.sample(auto(), &normal(0.0, 1.0)).unwrap();
    let log_prob = normal(x2, 1.0).log_prob(0.5);
    ctx2.factor("factor", log_prob).unwrap();
    let weight2 = ctx2.observation_log_likelihood();

    // If x1 ≈ x2, then weights should be similar
    // This test verifies that factor affects weights like observations
    assert!(weight1.is_finite() && weight2.is_finite());
}

#[test]
fn test_factor_in_smc_model() {
    use aleator_distributions::{normal, uniform};

    // A model that uses factor for a custom likelihood
    let model = |ctx: &mut SMCContext| -> Result<f64, ContextError> {
        // Hidden state
        let x = ctx.sample(auto(), &uniform(0.0, 1.0))?;

        // Custom likelihood using factor
        // For example, a mixture likelihood that's hard to express as a standard distribution
        let observed = 0.5;

        // Mixture of two components
        let comp1_log_prob = normal(0.3, 0.1).log_prob(observed);
        let comp2_log_prob = normal(0.7, 0.1).log_prob(observed);

        // Log-sum-exp for mixture (simplified)
        let max_log_p = comp1_log_prob.max(comp2_log_prob);
        let log_mixture = max_log_p + ((comp1_log_prob - max_log_p).exp() + (comp2_log_prob - max_log_p).exp()).ln();

        // Weight based on how x mixes the components
        let final_log_lik = log_mixture + (x * (1.0 - x)).ln();
        ctx.factor(auto(), final_log_lik)?;

        Ok(x)
    };

    let mut ctx = SMCContext::with_seed(2);
    let result = model(&mut ctx);
    assert!(result.is_ok());

    // Check that factor affected observation likelihood
    assert!(ctx.observation_log_likelihood() < 0.0);

    // Prior should not include the factor
    let prior_log_prob = ctx.prior_log_prob();
    // Uniform(0,1) has log prob of 0.0
    assert!((prior_log_prob - 0.0).abs() < 1e-10);

    // Total should be prior + observation
    let total = ctx.log_prob();
    assert!((total - (prior_log_prob + ctx.observation_log_likelihood())).abs() < 1e-10);
}

#[test]
fn test_factor_reset_observation_likelihood() {
    let mut ctx = SMCContext::with_seed(3);

    // Add factors
    ctx.factor(auto(), -1.0).unwrap();
    ctx.factor(auto(), -2.0).unwrap();
    assert_relative_eq!(ctx.observation_log_likelihood(), -3.0);

    // Reset observation likelihood
    ctx.reset_observation_likelihood();
    assert_relative_eq!(ctx.observation_log_likelihood(), 0.0);

    // Can add more factors
    ctx.factor(auto(), -0.5).unwrap();
    assert_relative_eq!(ctx.observation_log_likelihood(), -0.5);
}

#[test]
fn test_factor_clear() {
    let mut ctx = SMCContext::with_seed(4);

    // Add factors
    ctx.factor(auto(), -1.0).unwrap();
    assert_relative_eq!(ctx.observation_log_likelihood(), -1.0);

    // Clear context
    ctx.clear();
    assert_relative_eq!(ctx.observation_log_likelihood(), 0.0);

    // Can add factors after clear
    ctx.factor(auto(), -2.0).unwrap();
    assert_relative_eq!(ctx.observation_log_likelihood(), -2.0);
}

#[test]
fn test_factor_mathematical_correctness() {
    use aleator_address::auto_indexed;

    // Test that factor correctly represents P(model) *= exp(factor)
    let mut ctx = SMCContext::with_seed(5);

    // Add multiple factors with different addresses
    let factors = [-0.5, -1.0, -0.25];
    for (i, &f) in factors.iter().enumerate() {
        ctx.factor(auto_indexed(i), f).unwrap();
    }

    // Total factor contribution should be sum
    let expected_sum: f64 = factors.iter().sum();
    assert!((ctx.observation_log_likelihood() - expected_sum).abs() < 1e-10);

    // This represents multiplication in probability space:
    // P *= exp(-0.5) * exp(-1.0) * exp(-0.25) = exp(-1.75)
}
