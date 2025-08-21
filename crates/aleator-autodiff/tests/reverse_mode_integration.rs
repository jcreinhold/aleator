//! Integration tests for the reverse-mode automatic differentiation slice.
//!
//! These tests verify that the complete pipeline (trace → compile → execute)
//! works correctly for various model types.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::ReverseModeConfig;
use aleator_autodiff::api::distributions::Normal;
use aleator_autodiff::api::{GradientContext, GradientEngine};
use aleator_autodiff::compiler::algorithms::{DifferentiationAlgorithm, reverse_mode::ReverseModeAlgorithm};
use approx::assert_relative_eq;
use std::sync::Arc;

/// Simple linear model for testing: y = 2x + 3
fn linear_model(ctx: &mut GradientContext, params: &[f64]) -> Result<(), Box<dyn std::error::Error>> {
    let x = ctx.parameter(0, params[0])?;

    // y = 2x + 3
    let two = ctx.constant(2.0);
    let three = ctx.constant(3.0);
    let two_x = ctx.multiply(two, x)?;
    let y = ctx.add(two_x, three)?;

    // Observe y with Normal(7, 1) likelihood
    let expected = ctx.constant(7.0);
    let sigma = ctx.constant(1.0);
    ctx.observe_distribution("y", &y, &Normal::new(expected, sigma))?;

    Ok(())
}

/// Quadratic model for testing: y = x^2
fn quadratic_model(ctx: &mut GradientContext, params: &[f64]) -> Result<(), Box<dyn std::error::Error>> {
    let x = ctx.parameter(0, params[0])?;

    // y = x^2
    let y = ctx.multiply(x, x)?;

    // Observe y with Normal(9, 1) likelihood
    let expected = ctx.constant(9.0);
    let sigma = ctx.constant(1.0);
    ctx.observe_distribution("y", &y, &Normal::new(expected, sigma))?;

    Ok(())
}

/// Model with multiple parameters: z = x + y
fn multi_param_model(ctx: &mut GradientContext, params: &[f64]) -> Result<(), Box<dyn std::error::Error>> {
    let x = ctx.parameter(0, params[0])?;
    let y = ctx.parameter(1, params[1])?;

    // z = x + y
    let z = ctx.add(x, y)?;

    // Observe z with Normal(5, 1) likelihood
    let expected = ctx.constant(5.0);
    let sigma = ctx.constant(1.0);
    ctx.observe_distribution("z", &z, &Normal::new(expected, sigma))?;

    Ok(())
}

#[test]
fn test_reverse_mode_linear_model() {
    let _engine = Arc::new(GradientEngine::new());
    let mut slice = ReverseModeAlgorithm::new(ReverseModeConfig::default());

    // Trace the model
    let mut ctx = GradientContext::new_recording();
    let dummy_params = vec![2.0]; // x = 2
    linear_model(&mut ctx, &dummy_params).unwrap();

    let trace = slice.trace(&mut ctx).unwrap();

    // Compile the model
    let compiled = slice.compile(trace).unwrap();

    // Execute with actual parameters
    let params = vec![2.0]; // x = 2, so y = 2*2 + 3 = 7
    let (log_prob, gradients) = slice.execute(&compiled, &params).unwrap();

    // The log probability should be high since we're observing the expected value
    // Normal(7, 1).log_pdf(7) = -0.5 * log(2π) ≈ -0.9189
    assert!(log_prob > -2.0, "Log probability should be reasonable: {log_prob}");

    // Gradient of y with respect to x is 2 (from y = 2x + 3)
    // But we need to account for the likelihood gradient too
    assert_eq!(gradients.len(), 1);
    // The gradient should be approximately 0 since we're at the mode
    assert!(
        gradients[0].abs() < 1.0,
        "Gradient should be small at mode: {}",
        gradients[0]
    );
}

#[test]
fn test_reverse_mode_quadratic_model() {
    let _engine = Arc::new(GradientEngine::new());
    let mut slice = ReverseModeAlgorithm::new(ReverseModeConfig::default());

    // Trace the model
    let mut ctx = GradientContext::new_recording();
    let dummy_params = vec![3.0]; // x = 3
    quadratic_model(&mut ctx, &dummy_params).unwrap();

    let trace = slice.trace(&mut ctx).unwrap();

    // Compile the model
    let compiled = slice.compile(trace).unwrap();

    // Execute with actual parameters
    let params = vec![3.0]; // x = 3, so y = 9
    let (log_prob, gradients) = slice.execute(&compiled, &params).unwrap();

    // The log probability should be high since we're observing the expected value
    assert!(log_prob > -2.0, "Log probability should be reasonable: {log_prob}");

    // Gradient of y with respect to x is 2x = 6 (from y = x^2)
    // But since we're at the mode, the total gradient should be near 0
    assert_eq!(gradients.len(), 1);
    assert!(
        gradients[0].abs() < 1.0,
        "Gradient should be small at mode: {}",
        gradients[0]
    );
}

#[test]
fn test_reverse_mode_multi_param() {
    let _engine = Arc::new(GradientEngine::new());
    let mut slice = ReverseModeAlgorithm::new(ReverseModeConfig::default());

    // Trace the model
    let mut ctx = GradientContext::new_recording();
    let dummy_params = vec![2.0, 3.0]; // x = 2, y = 3
    multi_param_model(&mut ctx, &dummy_params).unwrap();

    let trace = slice.trace(&mut ctx).unwrap();

    // Compile the model
    let compiled = slice.compile(trace).unwrap();

    // Execute with actual parameters
    let params = vec![2.0, 3.0]; // x = 2, y = 3, so z = 5
    let (log_prob, gradients) = slice.execute(&compiled, &params).unwrap();

    // The log probability should be high since we're observing the expected value
    assert!(log_prob > -2.0, "Log probability should be reasonable: {log_prob}");

    // Both gradients should be near 0 since we're at the mode
    assert_eq!(gradients.len(), 2);
    assert!(
        gradients[0].abs() < 1.0,
        "x gradient should be small at mode: {}",
        gradients[0]
    );
    assert!(
        gradients[1].abs() < 1.0,
        "y gradient should be small at mode: {}",
        gradients[1]
    );
}

#[test]
fn test_reverse_mode_gradient_correctness() {
    let _engine = Arc::new(GradientEngine::new());
    let mut slice = ReverseModeAlgorithm::new(ReverseModeConfig::default());

    // Trace the linear model
    let mut ctx = GradientContext::new_recording();
    let dummy_params = vec![1.0]; // x = 1
    linear_model(&mut ctx, &dummy_params).unwrap();

    let trace = slice.trace(&mut ctx).unwrap();

    // Compile the model
    let compiled = slice.compile(trace).unwrap();

    // Test gradient at different points
    // When x = 1, y = 5, which is 2 units away from expected value 7
    let params = vec![1.0];
    let (_, gradients) = slice.execute(&compiled, &params).unwrap();

    // The gradient should push x towards making y = 7
    // Since y = 2x + 3 and we want y = 7, we need x = 2
    // So gradient should be positive (pushing x from 1 towards 2)
    assert!(gradients[0] > 0.0, "Gradient should be positive when x < optimal");

    // Test on the other side
    let params = vec![3.0]; // y = 9, which is 2 units above expected
    let (_, gradients) = slice.execute(&compiled, &params).unwrap();

    // Gradient should be negative (pushing x from 3 towards 2)
    assert!(gradients[0] < 0.0, "Gradient should be negative when x > optimal");
}

#[test]
fn test_reverse_mode_caching() {
    // Test that caching works correctly
    let config = aleator_autodiff::compiler::algorithms::reverse_mode::ReverseModeConfig {
        enable_jit_optimization: true,
        use_simd: false,
        enable_caching: true,
        max_cache_size_mb: 10,
    };

    let mut slice = ReverseModeAlgorithm::new(config);

    // Trace the model
    let mut ctx = GradientContext::new_recording();
    let dummy_params = vec![2.0];
    linear_model(&mut ctx, &dummy_params).unwrap();

    let trace1 = slice.trace(&mut ctx).unwrap();

    // Compile the model (should cache)
    let compiled1 = slice.compile(trace1).unwrap();

    // Trace again with same structure
    let mut ctx = GradientContext::new_recording();
    linear_model(&mut ctx, &dummy_params).unwrap();

    let trace2 = slice.trace(&mut ctx).unwrap();

    // Compile again (should hit cache)
    let compiled2 = slice.compile(trace2).unwrap();

    // Both compiled functions should work identically
    let params = vec![2.0];
    let (log_prob1, grads1) = slice.execute(&compiled1, &params).unwrap();
    let (log_prob2, grads2) = slice.execute(&compiled2, &params).unwrap();

    assert_relative_eq!(log_prob1, log_prob2, epsilon = 1e-10);
    assert_relative_eq!(grads1[0], grads2[0], epsilon = 1e-10);
}
