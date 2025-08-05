//! Tests for SIMD functionality in the autodiff system.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::autodiff::invisible::{EngineConfig, GradientEngine};
use aleator_core::{Context, ContextError, distributions::normal};
use std::sync::Arc;

#[test]
fn test_simd_enabled_compilation() {
    // Enable tracing to see SIMD debug messages
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init()
        .ok();

    // Create engine with SIMD explicitly enabled
    let config = EngineConfig {
        enable_simd: true,
        ..Default::default()
    };

    let engine = Arc::new(GradientEngine::with_config(config));

    // Create a model that could benefit from SIMD (multiple operations)
    type VectorModel = fn(&mut aleator::autodiff::invisible::GradientContext) -> Result<f64, ContextError>;

    let model: VectorModel = |ctx| -> Result<f64, ContextError> {
        // Multiple parameters that could be vectorized
        let mut sum = 0.0;

        for i in 0..4 {
            let x = ctx.sample(("x", i), &normal(0.0, 1.0))?;
            sum += x;
        }

        // Multiple observations that could be vectorized
        for i in 0..4 {
            ctx.observe(("y", i), &normal(sum / 4.0, 1.0), 1.0)?;
        }

        Ok(sum)
    };

    let mut ctx = engine.create_context::<VectorModel>();
    ctx.set_params(&[0.1, 0.2, 0.3, 0.4]);

    // Run and compile
    let _ = model(&mut ctx).unwrap();
    ctx.complete_tracing().unwrap();

    // Verify it compiled (not in tape-based mode)
    assert!(!ctx.is_tape_based(), "Should have compiled successfully");

    // Get gradients
    let mut grad = vec![0.0; 4];
    let _log_prob = ctx.get_log_prob_and_gradient(&mut grad);

    // Just verify we got some gradients
    assert!(grad.iter().any(|&g| g != 0.0), "Should have non-zero gradients");
}

#[test]
fn test_simd_disabled_compilation() {
    // Create engine with SIMD explicitly disabled
    let config = EngineConfig {
        enable_simd: false,
        ..Default::default()
    };

    let engine = Arc::new(GradientEngine::with_config(config));

    // Same model as above
    type VectorModel = fn(&mut aleator::autodiff::invisible::GradientContext) -> Result<f64, ContextError>;

    let model: VectorModel = |ctx| -> Result<f64, ContextError> {
        let mut sum = 0.0;

        for i in 0..4 {
            let x = ctx.sample(("x", i), &normal(0.0, 1.0))?;
            sum += x;
        }

        for i in 0..4 {
            ctx.observe(("y", i), &normal(sum / 4.0, 1.0), 1.0)?;
        }

        Ok(sum)
    };

    let mut ctx = engine.create_context::<VectorModel>();
    ctx.set_params(&[0.1, 0.2, 0.3, 0.4]);

    // Run and compile
    let _ = model(&mut ctx).unwrap();
    ctx.complete_tracing().unwrap();

    // Should still compile successfully
    assert!(!ctx.is_tape_based(), "Should have compiled successfully");

    // Get gradients
    let mut grad = vec![0.0; 4];
    let _log_prob = ctx.get_log_prob_and_gradient(&mut grad);

    // Should still produce correct gradients
    assert!(grad.iter().any(|&g| g != 0.0), "Should have non-zero gradients");
}
