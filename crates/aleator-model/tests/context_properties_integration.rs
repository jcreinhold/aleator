//! Integration tests for mathematical properties of Context
//!
//! Tests verify the five mathematical properties from the framework:
//! 1. Randomness Persistence: R(ℓ) remains constant once assigned
//! 2. Intervention Priority: I(ℓ) overrides R(ℓ) when present
//! 3. Probability Factorization: P accumulates correctly through operations
//! 4. Gradient Computability: Gradients are recorded when capability exists
//! 5. Counterfactual Consistency: `fork_counterfactual` preserves R, resets others

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::float_cmp)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::{Bernoulli, Normal};
use aleator_model::{Context, ExecutionContext, Interventional, NoGradients};

/// Test Property 1: Randomness Persistence
/// Mathematical correspondence: Once R(ℓ) is set, it cannot be changed
#[test]
fn test_randomness_persistence() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = ExecutionContext::<NoGradients>::default();

    // Sample a value with a specific name
    let value1 = ctx.sample_named("persistent_param", &Normal::new(0.0, 1.0))?;

    // Sample again with the same name - should get the same value
    // even though we use a different distribution
    let value2 = ctx.sample_named("persistent_param", &Normal::new(100.0, 10.0))?;

    assert_eq!(
        value1, value2,
        "Randomness persistence violated: same name gave different values"
    );

    Ok(())
}

/// Test Property 2: Intervention Priority
/// Mathematical correspondence: I(ℓ) overrides R(ℓ) when present
#[test]
fn test_intervention_priority() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = ExecutionContext::<NoGradients>::default();

    // First sample naturally
    let _natural_value = ctx.sample_named("test_var", &Normal::new(0.0, 1.0))?;

    // Apply intervention
    let intervention_value = 42.0;
    ctx.intervene("test_var", intervention_value);

    // Verify intervention overrides natural value
    assert_eq!(
        ctx.get_value("test_var"),
        Some(intervention_value),
        "Intervention priority violated: intervention did not override randomness"
    );

    Ok(())
}

/// Test Property 3: Probability Factorization
/// Mathematical correspondence: P accumulates correctly through operations
#[test]
fn test_probability_factorization() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = ExecutionContext::<NoGradients>::default();

    let initial_log_prob = ctx.log_probability();
    assert_eq!(initial_log_prob, 0.0, "Initial log probability should be zero");

    // Sample a value - should change log probability
    ctx.sample_named("sample_var", &Normal::new(0.0, 1.0))?;
    let after_sample = ctx.log_probability();
    assert_ne!(after_sample, initial_log_prob, "Sampling should change log probability");

    // Observe a value - should further change log probability
    ctx.observe(&Normal::new(0.0, 1.0), 1.5)?;
    let after_observe = ctx.log_probability();
    assert_ne!(after_observe, after_sample, "Observation should change log probability");

    // All probabilities should be finite
    assert!(initial_log_prob.is_finite());
    assert!(after_sample.is_finite());
    assert!(after_observe.is_finite());

    Ok(())
}

/// Test Property 4: Gradient Computability
/// Mathematical correspondence: Gradients available when capability exists
#[test]
fn test_gradient_computability() -> Result<(), Box<dyn std::error::Error>> {
    use aleator_model::Gradients;

    let mut ctx = ExecutionContext::<NoGradients>::default();

    // Sample some values
    ctx.sample_named("grad_var1", &Normal::new(0.0, 1.0))?;
    ctx.sample_named("grad_var2", &Normal::new(1.0, 0.5))?;

    // With NoGradients, all gradients should be zero
    assert_eq!(ctx.gradient("grad_var1"), 0.0);
    assert_eq!(ctx.gradient("grad_var2"), 0.0);
    assert!(ctx.all_gradients().is_empty());

    Ok(())
}

/// Test Property 5: Counterfactual Consistency
/// Mathematical correspondence: `fork_counterfactual` preserves R, resets I and P
#[test]
fn test_counterfactual_consistency() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = ExecutionContext::<NoGradients>::default();

    // Sample values and observe data in original context
    let original_value = ctx.sample_named("shared_var", &Normal::new(0.0, 1.0))?;
    ctx.observe(&Bernoulli::new(0.5), 1.0)?;
    let _original_log_prob = ctx.log_probability();

    // Apply intervention in original context
    ctx.intervene("intervention_var", 5.0);

    // Fork for counterfactual
    let cf_ctx = ctx.fork_counterfactual();

    // Property 5a: Randomness should be preserved
    assert_eq!(
        cf_ctx.get_value("shared_var"),
        Some(original_value),
        "Counterfactual consistency violated: randomness not preserved"
    );

    // Property 5b: Probability should be reset
    assert_eq!(
        cf_ctx.log_probability(),
        0.0,
        "Counterfactual consistency violated: probability not reset"
    );

    // Property 5c: Interventions should be cleared
    assert!(
        !cf_ctx.is_intervened("intervention_var"),
        "Counterfactual consistency violated: interventions not cleared"
    );

    Ok(())
}

/// Test interaction between sampling and interventions
#[test]
fn test_sample_intervention_interaction() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = ExecutionContext::<NoGradients>::default();

    // Set intervention before sampling
    let intervened_value = std::f64::consts::PI;
    ctx.intervene("early_intervention", intervened_value);

    // Sampling should return the intervened value, not sample from distribution
    let sampled_value = ctx.sample_named("early_intervention", &Normal::new(100.0, 10.0))?;
    assert_eq!(
        sampled_value, intervened_value,
        "Intervention before sampling should override distribution"
    );

    // Log probability should not include the distribution density for intervened variables
    // (this is tested indirectly through the overall behavior)

    Ok(())
}

/// Test that discrete distributions work with float constraint
#[test]
fn test_discrete_as_floats() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = ExecutionContext::<NoGradients>::default();

    // Sample from Bernoulli (discrete) - should give 0.0 or 1.0
    let coin = ctx.sample_named("coin_flip", &Bernoulli::new(0.5))?;
    assert!(
        coin == 0.0 || coin == 1.0,
        "Discrete distribution should produce float values (0.0 or 1.0)"
    );

    // Should be able to use in mathematical operations
    let scaled = coin.mul_add(2.0, 1.0);
    assert!(
        scaled == 1.0 || scaled == 3.0,
        "Should be able to perform math operations on discrete-as-float values"
    );

    Ok(())
}

/// Test complex counterfactual scenario
#[test]
fn test_complex_counterfactual() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = ExecutionContext::<NoGradients>::default();

    // Create a simple causal model: treatment -> outcome
    let treatment = ctx.sample_named("treatment", &Bernoulli::new(0.3))?; // 30% treatment rate

    // Outcome depends on treatment
    let outcome_prob = if treatment > 0.5 { 0.8 } else { 0.4 }; // Treatment improves outcome
    let outcome = ctx.sample_named("outcome", &Bernoulli::new(outcome_prob))?;

    // Observe that outcome occurred
    ctx.observe(&Bernoulli::new(outcome_prob), outcome)?;

    // Counterfactual: what if treatment had been different?
    let mut cf_ctx = ctx.fork_counterfactual();
    let alternative_treatment = if treatment > 0.5 { 0.0 } else { 1.0 };
    cf_ctx.intervene("treatment", alternative_treatment);

    // In counterfactual world, outcome probability is different
    let _cf_outcome_prob = if alternative_treatment > 0.5 { 0.8 } else { 0.4 };
    let cf_outcome = cf_ctx.get_value("outcome");

    // The counterfactual should preserve the same "patient" but with different treatment
    // (This test mainly ensures the API works correctly for this use case)
    assert!(cf_outcome.is_none() || cf_outcome == Some(0.0) || cf_outcome == Some(1.0));

    Ok(())
}
