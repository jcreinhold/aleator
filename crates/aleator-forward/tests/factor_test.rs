//! Tests for factor functionality in forward sampling context.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_forward::prelude::*;
// Need direct access to implementation for these internal tests
use aleator_forward::ForwardContext;
use approx::assert_relative_eq;

#[test]
fn test_factor_adds_to_log_prob() {
    let mut ctx = ForwardContext::with_seed(0);

    // Initial log probability should be 0
    assert_relative_eq!(ctx.log_prob(), 0.0);

    // Add a factor contribution
    ctx.factor(2.5).unwrap();
    assert_relative_eq!(ctx.log_prob(), 2.5);

    // Add another factor
    ctx.factor(-1.0).unwrap();
    assert_relative_eq!(ctx.log_prob(), 1.5);
}

#[test]
fn test_factor_rejects_non_finite() {
    let mut ctx = ForwardContext::with_seed(1);

    // NaN should be rejected
    let result = ctx.factor(f64::NAN);
    assert!(result.is_err());

    // Infinity should be rejected
    let result = ctx.factor(f64::INFINITY);
    assert!(result.is_err());

    // Negative infinity should be rejected
    let result = ctx.factor(f64::NEG_INFINITY);
    assert!(result.is_err());
}

#[test]
fn test_factor_in_forward_model() {
    use aleator_distributions::normal;

    // A model that uses factor for a constraint
    let model = |ctx: &mut ForwardContext| -> Result<f64, ContextError> {
        // Sample a parameter
        let x = ctx.sample(&normal(0.0, 1.0))?;

        // Add a soft constraint: prefer x to be positive
        // This is like adding a potential exp(x) if x > 0
        if x > 0.0 {
            ctx.factor(x)?;
        }

        Ok(x)
    };

    let mut ctx = ForwardContext::with_seed(2);
    let result = model(&mut ctx);
    assert!(result.is_ok());

    // Log prob should reflect both prior and factor
    let log_prob = ctx.log_prob();
    assert!(log_prob.is_finite());
}

#[test]
fn test_factor_reset() {
    let mut ctx = ForwardContext::with_seed(3);

    // Add some factors
    ctx.factor(1.0).unwrap();
    ctx.factor(2.0).unwrap();
    assert_relative_eq!(ctx.log_prob(), 3.0);

    // Reset the context
    ctx.reset();
    assert_relative_eq!(ctx.log_prob(), 0.0);

    // Factor should work after reset
    ctx.factor(0.5).unwrap();
    assert_relative_eq!(ctx.log_prob(), 0.5);
}
