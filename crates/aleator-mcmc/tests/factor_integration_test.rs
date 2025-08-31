//! Integration tests for factor functionality in MCMC.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_address::auto;
use aleator_mcmc::MCMCContext;
use aleator_model::ContextError;
use approx::assert_relative_eq;

#[test]
fn test_factor_adds_to_log_probability() {
    let mut ctx = MCMCContext::with_seed(0);

    // Initial log probability should be 0
    assert_relative_eq!(ctx.log_prob(), 0.0);

    // Add a factor contribution
    ctx.factor(auto(), 2.5).unwrap();
    assert_relative_eq!(ctx.log_prob(), 2.5);

    // Add another factor
    ctx.factor(auto(), -1.0).unwrap();
    assert_relative_eq!(ctx.log_prob(), 1.5);
}

#[test]
fn test_factor_rejects_non_finite() {
    let mut ctx = MCMCContext::with_seed(1);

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
fn test_factor_in_model() {
    // A simple model that uses factor for a custom likelihood
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        use aleator_distributions::normal;

        // Sample a parameter
        let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Add a custom log likelihood using factor
        // For example, a student-t likelihood (simplified)
        let observed = 2.0;
        let log_likelihood = -0.5 * (observed - mu).powi(2);
        ctx.factor(auto(), log_likelihood)?;

        Ok(mu)
    };

    let mut ctx = MCMCContext::with_seed(2);
    let result = model(&mut ctx);
    assert!(result.is_ok());

    // Log prob should include both prior and factor contribution
    assert!(ctx.log_prob() < 0.0); // Should be negative (log of probability)
}
