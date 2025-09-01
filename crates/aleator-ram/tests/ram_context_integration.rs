//! Test that `RAMContext` is properly aligned with `MCMCContext` design.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::float_cmp)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::{bernoulli, beta, normal};
use aleator_model::{Context, ContextError};
use aleator_ram::{RAMConfig, RAMContext, ram};

/// Test model using `RAMContext` as a concrete type.
fn test_model(ctx: &mut RAMContext) -> Result<(), ContextError> {
    // Sample parameters with names
    let mu = ctx.sample_named("mu", &normal(0.0, 10.0))?;
    let sigma = ctx.sample_named("sigma", &normal(1.0, 0.5))?;

    // Sample without names (using addresses)
    let theta = ctx.sample(&beta(2.0, 2.0))?;

    // Add observations
    ctx.observe(&normal(mu, sigma.abs()), 2.0)?;
    ctx.observe(&bernoulli(theta), 1.0)?;

    Ok(())
}

#[test]
fn test_ramcontext_is_concrete_type() {
    // RAMContext should be a concrete struct, not a trait
    let mut ctx = RAMContext::new();

    // Should be able to use it directly
    let x = ctx.sample(&normal(0.0, 1.0)).unwrap();
    assert!(x.is_finite());

    // Should have log_prob method
    let log_prob = ctx.log_prob();
    assert!(log_prob.is_finite());
}

#[test]
fn test_ramcontext_with_seed() {
    // Test reproducibility with seed
    let mut ctx1 = RAMContext::with_seed(42);
    let mut ctx2 = RAMContext::with_seed(42);

    let x1 = ctx1.sample(&normal(0.0, 1.0)).unwrap();
    let x2 = ctx2.sample(&normal(0.0, 1.0)).unwrap();

    assert_eq!(x1, x2, "Same seed should produce same samples");
}

#[test]
fn test_ramcontext_with_capacity() {
    // Test pre-allocation
    let ctx = RAMContext::with_capacity_hint(100);

    // Should have pre-allocated capacity
    let log_prob = ctx.log_prob();
    assert_eq!(log_prob, 0.0);
}

#[test]
fn test_ram_accepts_ramcontext_function() {
    // The ram function should accept a function that takes &mut RAMContext
    let config = RAMConfig::new()
        .with_chains(2) // Need at least 2 chains for R-hat
        .with_warmup(100)
        .with_samples(100)
        .with_seed(Some(42));

    // This should work now that RAM is implemented
    let result = ram(test_model, config);

    // RAM should run successfully
    assert!(result.is_ok(), "RAM failed: {:?}", result.err());

    let result = result.unwrap();
    // Verify we got samples
    assert!(result.num_parameters() > 0);
    // Verify acceptance rate is reasonable
    assert!(result.acceptance_rate() > 0.0 && result.acceptance_rate() < 1.0);
}

#[test]
fn test_ramcontext_parameter_tracking() {
    let mut ctx = RAMContext::new();

    // Sample with names
    let mu = ctx.sample_named("mu", &normal(0.0, 1.0)).unwrap();
    let sigma = ctx.sample_named("sigma", &normal(1.0, 0.5)).unwrap();

    // Verify names are tracked
    let name_map = ctx.name_to_addresses();
    assert!(name_map.contains_key("mu"));
    assert!(name_map.contains_key("sigma"));

    // Sample values should be finite
    assert!(mu.is_finite());
    assert!(sigma.is_finite());
}

#[test]
fn test_ramcontext_clear_and_reset() {
    let mut ctx = RAMContext::new();

    // Add some data
    ctx.sample_named("x", &normal(0.0, 1.0)).unwrap();
    ctx.observe(&normal(0.0, 1.0), 1.0).unwrap();

    // Clear should reset everything
    ctx.clear_trace();
    assert_eq!(ctx.log_prob(), 0.0);
    assert!(ctx.name_to_addresses().is_empty());
}

#[test]
fn test_ramcontext_send_sync() {
    // RAMContext should be Send + Sync for parallel chains
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}

    assert_send::<RAMContext>();
    assert_sync::<RAMContext>();
}

#[test]
fn test_ram_function_signature() {
    // Verify the ram function has the correct signature
    fn model_fn(ctx: &mut RAMContext) -> Result<(), ContextError> {
        ctx.sample(&normal(0.0, 1.0))?;
        Ok(())
    }

    let config = RAMConfig::new().with_chains(1).with_samples(10);

    // This should compile and return an error (not implemented)
    let _result = ram(model_fn, config);
}

#[test]
fn test_ramcontext_addresses_generated() {
    let mut ctx = RAMContext::new();

    // Sample multiple times from same distribution type
    let x1 = ctx.sample(&normal(0.0, 1.0)).unwrap();
    let x2 = ctx.sample(&normal(1.0, 1.0)).unwrap();
    let x3 = ctx.sample(&beta(2.0, 2.0)).unwrap();

    // All should have generated addresses internally
    assert!(x1.is_finite());
    assert!(x2.is_finite());
    assert!(x3.is_finite());

    // Log prob should accumulate
    assert!(ctx.log_prob() != 0.0);
}
