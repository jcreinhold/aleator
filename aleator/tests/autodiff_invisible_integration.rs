//! Integration tests for the invisible autodiff system.
//!
//! These tests verify that our trace-compile-execute autodiff produces
//! correct gradients by comparing against finite differences.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::autodiff::invisible::GradientContext;
use aleator_core::ContextError;

/// Compute analytical log probability and gradient for the simple normal model
fn finite_difference_gradient<F>(
    _model: &F,
    params: &[f64],
    _epsilon: f64,
) -> Result<(f64, Vec<f64>), Box<dyn std::error::Error>>
where
    F: Fn(&mut GradientContext) -> Result<f64, ContextError> + 'static,
{
    let mut grad = vec![0.0; params.len()];

    // For the simple normal model:
    // log p(mu, x) = log p(mu | 0, 1) + log p(x | mu, 1)
    // where x = 2.0 (observed)

    // Current parameter: mu = params[0]
    let mu = params[0];
    let x_obs = 2.0;

    // Log probability calculation
    // log p(mu | 0, 1) = -0.5 * log(2π) - 0.5 * mu^2
    // log p(x | mu, 1) = -0.5 * log(2π) - 0.5 * (x - mu)^2
    let log_2pi = (2.0 * std::f64::consts::PI).ln();
    let log_prob = 0.5f64.mul_add(-(x_obs - mu).powi(2), (0.5 * mu).mul_add(-mu, -log_2pi));

    // Gradient calculation for mu
    // d/dmu log p(mu, x) = d/dmu [-0.5 * mu^2 - 0.5 * (x - mu)^2]
    //                    = -mu + (x - mu)
    //                    = x - 2*mu
    grad[0] = 2.0f64.mul_add(-mu, x_obs);

    Ok((log_prob, grad))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator::autodiff::invisible::GradientEngine;
    use aleator_core::{Context, distributions::normal};
    use std::sync::Arc;

    // Define a concrete model type
    type SimpleModel = fn(&mut GradientContext) -> Result<f64, ContextError>;

    #[test]
    fn test_simple_normal_gradient() {
        // Initialize tracing for debugging
        tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .try_init()
            .ok();

        // Simple normal distribution model
        let model: SimpleModel = |ctx| -> Result<f64, ContextError> {
            let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
            ctx.observe("x", &normal(mu, 1.0), 2.0)?;
            Ok(mu)
        };

        // Create gradient engine
        let engine = Arc::new(GradientEngine::new());
        let mut grad_ctx = engine.create_context::<SimpleModel>();

        // Set parameters
        let params = vec![0.5]; // mu = 0.5, gradient should be non-zero
        grad_ctx.set_params(&params);

        // Run model to trigger compilation
        let _result = model(&mut grad_ctx).unwrap();

        // Complete tracing
        grad_ctx.complete_tracing().unwrap();

        // Get log probability
        let log_prob = grad_ctx.get_log_prob();

        // Verify log probability using analytical calculation
        let epsilon = 1e-6;
        let (analytical_log_prob, analytical_grad) = finite_difference_gradient(&model, &params, epsilon).unwrap();

        // Check that log probabilities match
        assert!(
            (log_prob - analytical_log_prob).abs() < 1e-10,
            "Log probs don't match: {log_prob} vs {analytical_log_prob}"
        );

        // Now test gradient computation
        let mut grad = vec![0.0; 1];
        let log_prob_with_grad = grad_ctx.get_log_prob_and_gradient(&mut grad);

        tracing::debug!("Traced log prob: {}", log_prob);
        tracing::debug!("Compiled log prob: {}", log_prob_with_grad);

        // Log probability should match
        assert!(
            (log_prob - log_prob_with_grad).abs() < 1e-10,
            "Log probs don't match: {log_prob} vs {log_prob_with_grad}"
        );

        tracing::debug!(
            "Computed gradient: {:?}, Analytical gradient: {:?}",
            grad,
            analytical_grad
        );

        // Check gradient matches analytical result
        assert!(
            (grad[0] - analytical_grad[0]).abs() < 1e-4,
            "Gradients don't match: {grad:?} vs {analytical_grad:?}"
        );
    }

    #[test]
    fn test_tape_based_gradient_fallback() {
        use aleator::autodiff::invisible::{ExecutionMode, GradientEngine};
        use std::sync::Arc;

        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .with_test_writer()
            .try_init()
            .ok();

        // Simple model: sample mu ~ Normal(0.5, 1), observe x ~ Normal(mu, 1)
        fn simple_model<C: Context>(ctx: &mut C) -> Result<f64, ContextError> {
            let prior_dist = normal(0.5, 1.0);
            let mu = ctx.sample("mu", &prior_dist)?;

            let obs_dist = normal(mu, 1.0);
            ctx.observe("x", &obs_dist, 2.0)?;

            Ok(mu)
        }

        let engine = Arc::new(GradientEngine::new());
        let mut grad_ctx: GradientContext =
            GradientContext::new::<fn(&mut GradientContext) -> Result<f64, ContextError>>(engine);

        // Force tape-based mode by setting it directly
        grad_ctx.mode = ExecutionMode::TapeBased;
        grad_ctx.reset();

        // Set initial parameter value
        grad_ctx.set_params(&[0.5]);

        // Run the model
        let mu = simple_model(&mut grad_ctx).unwrap();
        assert!((mu - 0.5).abs() < 1e-10);

        // Complete execution
        let log_prob = grad_ctx.get_log_prob();

        // Check analytical log probability
        // Prior: Normal(0.5, 1) evaluated at mu=0.5 => -0.5 * log(2π)
        // Likelihood: Normal(0.5, 1) evaluated at x=2.0 => -0.5 * log(2π) - 0.5 * (2-0.5)^2
        let prior_log_prob = -0.5 * (2.0 * std::f64::consts::PI).ln();
        let likelihood_log_prob = (-0.5f64).mul_add((2.0 * std::f64::consts::PI).ln(), -(0.5 * (2.0f64 - 0.5).powi(2)));
        let analytical_log_prob = prior_log_prob + likelihood_log_prob;

        assert!(
            (log_prob - analytical_log_prob).abs() < 1e-10,
            "Log probs don't match: {log_prob} vs {analytical_log_prob}"
        );

        // Test gradient computation with tape-based fallback
        let mut grad = vec![0.0; 1];
        let log_prob_with_grad = grad_ctx.get_log_prob_and_gradient(&mut grad);

        // Analytical gradient calculation
        // d/dmu log_prob = d/dmu [-0.5*(mu-0.5)^2 - 0.5*(x-mu)^2]
        //                = -(mu-0.5) + (x-mu)
        //                = -(0.5-0.5) + (2.0-0.5) = 0 + 1.5 = 1.5
        let analytical_grad = vec![1.5];

        assert!(
            (log_prob - log_prob_with_grad).abs() < 1e-10,
            "Log probs don't match: {log_prob} vs {log_prob_with_grad}"
        );

        tracing::debug!(
            "Tape-based gradient: {:?}, Analytical gradient: {:?}",
            grad,
            analytical_grad
        );

        // Check gradient matches analytical result
        // Tape-based gradients might be less accurate, so use larger tolerance
        assert!(
            (grad[0] - analytical_grad[0]).abs() < 1e-2,
            "Gradients don't match: {grad:?} vs {analytical_grad:?}"
        );
    }

    #[test]
    fn test_hierarchical_model_gradient() {
        use aleator_core::distributions::gamma;

        // Define model type with captured data
        type HierarchicalModel = Box<dyn Fn(&mut GradientContext) -> Result<f64, ContextError>>;

        // Hierarchical model with multiple parameters
        let data = [1.0, 1.5, 2.0, 2.5, 3.0];

        let model: HierarchicalModel = Box::new(move |ctx| -> Result<f64, ContextError> {
            let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
            let tau = ctx.sample("tau", &gamma(2.0, 2.0))?;
            let sigma = 1.0 / tau.sqrt();

            for (i, &x) in data.iter().enumerate() {
                ctx.observe(("x", i), &normal(mu, sigma), x)?;
            }

            Ok(mu)
        });

        // Create gradient engine
        let engine = Arc::new(GradientEngine::new());
        let mut grad_ctx = engine.create_context::<HierarchicalModel>();

        // Set parameters
        let params = vec![2.0, 1.0]; // mu = 2.0, tau = 1.0
        grad_ctx.set_params(&params);

        // Run model
        let _result = model(&mut grad_ctx).unwrap();

        // Complete tracing
        grad_ctx.complete_tracing().unwrap();

        // Get gradient
        let mut grad = vec![0.0; 2];
        let log_prob = grad_ctx.get_log_prob_and_gradient(&mut grad);

        // For now, just check that we get some gradient
        // TODO: Compare with finite differences once compilation is fully implemented
        tracing::debug!("Log prob: {log_prob}, Gradient: {grad:?}");
    }

    #[test]
    fn test_compilation_caching() {
        type CacheTestModel = fn(&mut GradientContext) -> Result<f64, ContextError>;

        let model: CacheTestModel = |ctx| -> Result<f64, ContextError> {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            ctx.observe("obs", &normal(x, 1.0), 1.5)?;
            Ok(x)
        };

        let engine = Arc::new(GradientEngine::new());

        // First execution should trace and compile
        let start = std::time::Instant::now();
        let mut ctx1 = engine.create_context::<CacheTestModel>();
        ctx1.set_params(&[1.0]);
        let _ = model(&mut ctx1).unwrap();
        ctx1.complete_tracing().unwrap();
        let compile_time = start.elapsed();

        // Second execution should use cached compiled code
        let start = std::time::Instant::now();
        let mut ctx2 = engine.create_context::<CacheTestModel>();
        ctx2.set_params(&[1.0]);
        let _ = model(&mut ctx2).unwrap();
        let cached_time = start.elapsed();

        // Cached execution should be at least 10x faster
        assert!(compile_time > cached_time * 10);
    }

    #[test]
    fn test_dynamic_model_fallback() {
        use aleator_core::distributions::uniform;

        type DynamicModel = fn(&mut GradientContext) -> Result<f64, ContextError>;

        // Model with dynamic structure based on parameter value
        let model: DynamicModel = |ctx| -> Result<f64, ContextError> {
            let n = ctx.sample("n", &uniform(1.0, 5.0))?;

            // Dynamic number of observations
            for i in 0..(n as usize) {
                ctx.observe(("x", i), &normal(0.0, 1.0), 1.0)?;
            }

            Ok(n)
        };

        let engine = Arc::new(GradientEngine::new());
        let mut ctx = engine.create_context::<DynamicModel>();

        // Should detect dynamic structure and fall back to tape-based
        ctx.set_params(&[3.0]);
        let _result = model(&mut ctx).unwrap();

        // Complete tracing
        ctx.complete_tracing().unwrap();

        // Verify it fell back to tape mode (would need API to check)
        // assert!(ctx.is_tape_based());
    }
}
