//! Type safety tests for float-constrained Context system.
//!
//! These tests verify that the float-only design maintains type safety
//! while eliminating the complexity of heterogeneous value storage.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::float_cmp)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::{Bernoulli, Normal, Uniform};
use aleator_model::{CompactContext, Context, StandardContext};

/// Test that different float types work correctly
#[test]
fn test_float_type_constraints() -> Result<(), Box<dyn std::error::Error>> {
    // f64 context (StandardContext)
    let mut ctx_f64 = StandardContext::no_gradients();
    let value_f64 = ctx_f64.sample_named("test", &Normal::new(0.0, 1.0))?;
    assert!(value_f64.is_finite());

    // f32 context works with f64 distributions by converting values
    // The context stores values as f32 but can work with f64 distributions
    let ctx_f32 = CompactContext::no_gradients();

    // For now, we test that f32 contexts can be created - full f32 distribution
    // support would require f32 versions of all distributions
    assert!(ctx_f32.log_probability().is_finite());

    Ok(())
}

/// Test discrete distributions produce valid float values
#[test]
fn test_discrete_distributions_as_floats() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = StandardContext::no_gradients();

    // Bernoulli should produce 0.0 or 1.0
    for i in 0..10 {
        let name = format!("coin_{i}");
        let coin = ctx.sample_named(Box::leak(name.into_boxed_str()), &Bernoulli::new(0.5))?;
        assert!(
            coin == 0.0 || coin == 1.0,
            "Bernoulli should produce 0.0 or 1.0, got {coin}"
        );
    }

    Ok(())
}

/// Test continuous distributions produce valid float values
#[test]
fn test_continuous_distributions_as_floats() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = StandardContext::no_gradients();

    // Normal distribution
    let normal_sample = ctx.sample_named("normal", &Normal::new(0.0, 1.0))?;
    assert!(normal_sample.is_finite());

    // Uniform distribution
    let uniform_sample = ctx.sample_named("uniform", &Uniform::new(0.0, 1.0))?;
    assert!(uniform_sample.is_finite());
    assert!((0.0..=1.0).contains(&uniform_sample));

    Ok(())
}

/// Test mathematical operations work with sampled values
#[test]
fn test_mathematical_operations() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = StandardContext::no_gradients();

    let x = ctx.sample_named("x", &Normal::new(1.0, 0.1))?;
    let y = ctx.sample_named("y", &Normal::new(2.0, 0.1))?;

    // Should be able to perform arithmetic
    let sum = x + y;
    let product = x * y;
    let quotient = x / y;
    let power = x.powf(y);

    assert!(sum.is_finite());
    assert!(product.is_finite());
    assert!(quotient.is_finite());
    assert!(power.is_finite());

    // Should be able to use in conditional logic
    let conditional_value = if x > y { x } else { y };
    assert!(conditional_value.is_finite());

    Ok(())
}

/// Test special float values are handled correctly
#[test]
fn test_special_float_values() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = StandardContext::no_gradients();

    // Test with distributions that might produce edge values
    let near_zero = ctx.sample_named("near_zero", &Normal::new(0.0, 1e-10))?;
    assert!(near_zero.is_finite());

    let large_value = ctx.sample_named("large", &Normal::new(0.0, 1000.0))?;
    assert!(large_value.is_finite() || large_value.is_infinite());

    Ok(())
}

/// Test type consistency across operations
#[test]
fn test_type_consistency() -> Result<(), Box<dyn std::error::Error>> {
    let mut ctx = StandardContext::no_gradients();

    // Sample different types of distributions
    let discrete = ctx.sample_named("discrete", &Bernoulli::new(0.7))?;
    let continuous = ctx.sample_named("continuous", &Normal::new(0.0, 1.0))?;

    // Should be able to combine them mathematically
    let combined = discrete + continuous;
    assert!(combined.is_finite());

    // Should be able to observe combined values
    ctx.observe(&Normal::new(combined, 0.1), combined + 0.05)?;

    assert!(ctx.log_probability().is_finite());

    Ok(())
}

/// Test that generic float type parameter works correctly
#[test]
fn test_generic_float_parameter() {
    use aleator_model::ExecutionContext;
    use aleator_model::NoGradients;

    // Should be able to create contexts with different float types
    let _ctx_f64: ExecutionContext<f64, NoGradients<f64>> = ExecutionContext::<f64, NoGradients<f64>>::no_gradients();
    let _ctx_f32: ExecutionContext<f32, NoGradients<f32>> = ExecutionContext::<f32, NoGradients<f32>>::no_gradients();

    // Type aliases should work
    let _standard: StandardContext = StandardContext::no_gradients();
    let _compact: CompactContext = CompactContext::no_gradients();
}

/// Test precision differences between f32 and f64
#[test]
fn test_precision_differences() -> Result<(), Box<dyn std::error::Error>> {
    // f64 context should have higher precision
    let mut ctx_f64 = StandardContext::no_gradients();
    let precise_value = ctx_f64.sample_named("precise", &Normal::new(0.0, 1e-15))?;
    assert!(precise_value.is_finite());

    // f32 context type exists and can be created
    // Full f32 distribution support would require f32 versions of distributions
    let ctx_f32 = CompactContext::no_gradients();
    assert!(ctx_f32.log_probability().is_finite());

    Ok(())
}
