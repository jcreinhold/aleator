//! Integration tests for the minimal forward sampling API.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::{bernoulli, beta, normal, uniform};
use aleator_forward::{ForwardConfig, ForwardContext, ForwardError, forward};
use aleator_model::{Context, ContextError};
use approx::assert_abs_diff_eq;

#[test]
fn test_forward_simple_model() {
    // Simple model that samples from a normal distribution
    let model = |ctx: &mut ForwardContext| -> Result<f64, ContextError> { ctx.sample(&normal(5.0, 2.0)) };

    let config = ForwardConfig::new(1000).with_seed(42);
    let result = forward(model, config).unwrap();

    assert_eq!(result.samples.len(), 1000);

    // Check mean is approximately correct
    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert_abs_diff_eq!(mean, 5.0, epsilon = 0.2);
}

#[test]
fn test_forward_with_observations() {
    // Model with observations (they don't affect forward sampling but contribute to log prob)
    let model = |ctx: &mut ForwardContext| -> Result<f64, ContextError> {
        let p = ctx.sample(&beta(2.0, 2.0))?;
        ctx.observe(&bernoulli(p), 1.0)?;
        Ok(p)
    };

    let config = ForwardConfig::new(100);
    let result = forward(model, config).unwrap();

    assert_eq!(result.samples.len(), 100);

    // All samples should be in [0, 1] for beta distribution
    for &sample in &result.samples {
        assert!((0.0..=1.0).contains(&sample));
    }
}

#[test]
fn test_forward_default_config() {
    let model = |ctx: &mut ForwardContext| -> Result<f64, ContextError> { ctx.sample(&uniform(0.0, 1.0)) };

    let result = forward(model, ForwardConfig::default()).unwrap();

    // Default is 1000 samples
    assert_eq!(result.samples.len(), 1000);
}

#[test]
fn test_forward_error_propagation() {
    let failing_model = |_ctx: &mut ForwardContext| -> Result<f64, ContextError> {
        Err(ContextError::Custom("Test error".to_string()))
    };

    let config = ForwardConfig::new(10);
    let result = forward(failing_model, config);

    assert!(result.is_err());
    match result.unwrap_err() {
        ForwardError::ProgramExecution(err) => {
            assert_eq!(err.context, "Failed to run forward sampling");
        }
        _ => panic!("Expected ProgramExecution error"),
    }
}

#[test]
fn test_forward_deterministic_seeding() {
    let model = |ctx: &mut ForwardContext| -> Result<f64, ContextError> { ctx.sample(&normal(0.0, 1.0)) };

    let config = ForwardConfig::new(100).with_seed(999);

    let result1 = forward(model, config.clone()).unwrap();
    let result2 = forward(model, config).unwrap();

    // Results should be identical with same seed
    assert_eq!(result1.samples.len(), result2.samples.len());
    for (s1, s2) in result1.samples.iter().zip(result2.samples.iter()) {
        assert!((s1 - s2).abs() <= f64::EPSILON);
    }
}

#[test]
fn test_forward_hierarchical_model() {
    let model = |ctx: &mut ForwardContext| -> Result<f64, ContextError> {
        // Hierarchical model
        let mu = ctx.sample_named("mu", &normal(0.0, 10.0))?;
        let sigma = ctx.sample_named("sigma", &uniform(0.1, 5.0))?;

        // Sample from the parameterized distribution
        ctx.sample(&normal(mu, sigma))
    };

    let config = ForwardConfig::new(500).with_seed(123);
    let result = forward(model, config).unwrap();

    assert_eq!(result.samples.len(), 500);

    // All samples should be finite
    for &sample in &result.samples {
        assert!(sample.is_finite());
    }
}

#[test]
fn test_forward_performance_metrics() {
    let model = |ctx: &mut ForwardContext| -> Result<f64, ContextError> { ctx.sample(&normal(0.0, 1.0)) };

    let config = ForwardConfig::new(10_000);
    let result = forward(model, config).unwrap();

    // Should have performance metrics
    assert!(result.elapsed_secs > 0.0);
    assert!(result.diagnostics.samples_per_sec > 0.0);

    // For simple models, should achieve good throughput
    assert!(result.diagnostics.samples_per_sec > 100_000.0);
}
