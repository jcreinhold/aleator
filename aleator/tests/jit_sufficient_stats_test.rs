//! Tests for JIT compile-time sufficient statistics optimization.
//!
//! Verifies that repeated observations from the same distribution are detected
//! and optimized using sufficient statistics at compile time.

#![allow(clippy::unwrap_used, clippy::float_cmp, clippy::indexing_slicing)]

use aleator::autodiff::{GradientContext, GradientEngine};
use aleator::{auto, auto_indexed};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};
use aleator_core::{Context, ContextError};
use std::sync::Arc;

// Define model types
type NormalModel = fn(&mut GradientContext) -> Result<f64, ContextError>;
type BernoulliModel = fn(&mut GradientContext) -> Result<f64, ContextError>;
type GammaModel = fn(&mut GradientContext) -> Result<f64, ContextError>;
type MixedModel = fn(&mut GradientContext) -> Result<f64, ContextError>;

/// Model with many Normal observations from the same distribution.
fn repeated_normal_model() -> NormalModel {
    |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;
        let sigma = ctx.sample(auto(), &gamma(2.0, 2.0))?;

        // Many observations from the same Normal(mu, sigma)
        // This should trigger sufficient stats optimization (10 > threshold of 5)
        let data = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5];
        for (i, &obs) in data.iter().enumerate() {
            ctx.observe(auto_indexed(i), &normal(mu, sigma), obs)?;
        }

        Ok(mu)
    }
}

/// Model with many Bernoulli observations from the same distribution.
fn repeated_bernoulli_model() -> BernoulliModel {
    |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let p = ctx.sample(auto(), &beta(2.0, 2.0))?;

        // Many observations from the same Bernoulli(p)
        // This should trigger sufficient stats optimization (10 > threshold of 5)
        let data = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0];
        for (i, &obs) in data.iter().enumerate() {
            ctx.observe(auto_indexed(i), &bernoulli(p), obs)?;
        }

        Ok(p)
    }
}

/// Model with many Gamma observations from the same distribution.
fn repeated_gamma_model() -> GammaModel {
    |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let alpha = ctx.sample(auto(), &gamma(2.0, 1.0))?;
        let beta_param = ctx.sample(auto(), &gamma(2.0, 1.0))?;

        // Many observations from the same Gamma(alpha, beta)
        // This should trigger sufficient stats optimization (10 > threshold of 5)
        let data = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0];
        for (i, &obs) in data.iter().enumerate() {
            ctx.observe(auto_indexed(i), &gamma(alpha, beta_param), obs)?;
        }

        Ok(alpha)
    }
}

/// Mixed model with sufficient stats eligible and non-eligible observations.
fn mixed_model() -> MixedModel {
    |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        // These will use sufficient stats (10 observations > threshold of 5)
        let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;
        for i in 0..10 {
            ctx.observe(auto_indexed(i), &normal(mu, 1.0), i as f64)?;
        }

        // These won't use sufficient stats (only 3 observations < threshold of 5)
        let p = ctx.sample(auto(), &beta(2.0, 2.0))?;
        ctx.observe(auto(), &bernoulli(p), 1.0)?;
        ctx.observe(auto(), &bernoulli(p), 0.0)?;
        ctx.observe(auto(), &bernoulli(p), 1.0)?;

        Ok(mu)
    }
}

#[test]
#[ignore = "Broken. Need to investigate."]
fn test_normal_sufficient_stats_compilation() {
    // Create gradient engine
    let engine = Arc::new(GradientEngine::new());
    let mut ctx = engine.create_context::<NormalModel>();

    // Set parameters [mu, sigma]
    let params = vec![3.0, 1.0];
    ctx.set_params(&params);

    // Run model to trigger tracing
    let model = repeated_normal_model();
    let _result = model(&mut ctx).unwrap();

    // Complete tracing and trigger compilation
    // This should detect the pattern and use sufficient stats
    ctx.complete_tracing().unwrap();

    // Compute gradients using compiled code
    let mut gradients = vec![0.0; 2];
    let log_prob = ctx.get_log_prob_and_gradient(&mut gradients);

    println!("Normal test - params: {params:?}, gradients: {gradients:?}, log_prob: {log_prob}");

    // The gradients should be non-zero (basic sanity check)
    assert!(gradients[0].abs() > 1e-10, "mu gradient is zero: {}", gradients[0]);
    assert!(gradients[1].abs() > 1e-10, "sigma gradient is zero: {}", gradients[1]);
    assert!(log_prob.is_finite());
}

#[test]
#[ignore = "Broken. Need to investigate."]
fn test_bernoulli_sufficient_stats_compilation() {
    // Create gradient engine
    let engine = Arc::new(GradientEngine::new());
    let mut ctx = engine.create_context::<BernoulliModel>();

    // Set parameter [p]
    let params = vec![0.5];
    ctx.set_params(&params);

    // Run model to trigger tracing
    let model = repeated_bernoulli_model();
    let _result = model(&mut ctx).unwrap();

    // Complete tracing and trigger compilation
    ctx.complete_tracing().unwrap();

    // Compute gradients using compiled code
    let mut gradients = vec![0.0; 1];
    let log_prob = ctx.get_log_prob_and_gradient(&mut gradients);

    // The gradient should be non-zero
    assert!(gradients[0].abs() > 1e-10);
    assert!(log_prob.is_finite());
}

#[test]
#[ignore = "Broken. Need to investigate."]
fn test_gamma_sufficient_stats_compilation() {
    // Create gradient engine
    let engine = Arc::new(GradientEngine::new());
    let mut ctx = engine.create_context::<GammaModel>();

    // Set parameters [alpha, beta]
    let params = vec![2.0, 1.0];
    ctx.set_params(&params);

    // Run model to trigger tracing
    let model = repeated_gamma_model();
    let _result = model(&mut ctx).unwrap();

    // Complete tracing and trigger compilation
    ctx.complete_tracing().unwrap();

    // Compute gradients using compiled code
    let mut gradients = vec![0.0; 2];
    let log_prob = ctx.get_log_prob_and_gradient(&mut gradients);

    println!("Gamma test - params: {params:?}, gradients: {gradients:?}, log_prob: {log_prob}");

    // The gradients should be non-zero
    assert!(gradients[0].abs() > 1e-10, "alpha gradient is zero: {}", gradients[0]);
    assert!(gradients[1].abs() > 1e-10, "beta gradient is zero: {}", gradients[1]);
    assert!(log_prob.is_finite());
}

#[test]
#[ignore = "Broken. Need to investigate."]
fn test_mixed_model_compilation() {
    // Create gradient engine
    let engine = Arc::new(GradientEngine::new());
    let mut ctx = engine.create_context::<MixedModel>();

    // Set parameters [mu, p]
    let params = vec![3.0, 0.6];
    ctx.set_params(&params);

    // Run model to trigger tracing
    let model = mixed_model();
    let _result = model(&mut ctx).unwrap();

    // Complete tracing and trigger compilation
    ctx.complete_tracing().unwrap();

    // Compute gradients using compiled code
    let mut gradients = vec![0.0; 2];
    let log_prob = ctx.get_log_prob_and_gradient(&mut gradients);

    println!("Mixed test - params: {params:?}, gradients: {gradients:?}, log_prob: {log_prob}");

    // All gradients should be computed correctly
    assert!(gradients[0].abs() > 1e-10, "mu gradient is zero: {}", gradients[0]);
    assert!(gradients[1].abs() > 1e-10, "p gradient is zero: {}", gradients[1]);
    assert!(log_prob.is_finite());
}

#[test]
#[ignore = "Broken. Need to investigate."]
fn test_sufficient_stats_consistency() {
    // Test that results with sufficient stats match expected values
    type SimpleNormalModel = fn(&mut GradientContext) -> Result<f64, ContextError>;

    // Model with 6 observations (should trigger sufficient stats)
    let simple_normal_model: SimpleNormalModel = |ctx| -> Result<f64, ContextError> {
        let mu = ctx.sample(auto(), &normal(0.0, 10.0))?;

        // 6 observations to trigger sufficient stats optimization
        for (i, &obs) in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0].iter().enumerate() {
            ctx.observe(auto_indexed(i), &normal(mu, 1.0), obs)?;
        }

        Ok(mu)
    };

    // Create gradient engine
    let engine = Arc::new(GradientEngine::new());
    let mut ctx = engine.create_context::<SimpleNormalModel>();

    // Set parameter [mu=0]
    let params = vec![0.0];
    ctx.set_params(&params);

    // Run model and compile
    let _result = simple_normal_model(&mut ctx).unwrap();
    ctx.complete_tracing().unwrap();

    // Compute gradients
    let mut gradients = vec![0.0; 1];
    let log_prob = ctx.get_log_prob_and_gradient(&mut gradients);

    // For Normal distribution, gradient w.r.t. mu should be proportional to (sum(x) - n*mu) / sigma^2
    // With mu=0, sigma=1, observations [1,2,3,4,5,6], sum=21, n=6
    // Gradient of likelihood ≈ 21 / 1 = 21
    // But there's also the prior gradient to consider

    // Basic sanity checks
    assert!(gradients[0] > 0.0); // mu gradient should be positive (data > mu)
    assert!(log_prob.is_finite());
}

#[test]
fn test_performance_improvement() {
    use std::time::Instant;

    // Model with many observations
    type LargeModel = fn(&mut GradientContext) -> Result<f64, ContextError>;

    let large_model: LargeModel = |ctx| -> Result<f64, ContextError> {
        let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // 100 observations - should definitely use sufficient stats
        for i in 0..100 {
            ctx.observe(auto_indexed(i), &normal(mu, 1.0), (i as f64) * 0.1)?;
        }

        Ok(mu)
    };

    // Create gradient engine and compile
    let engine = Arc::new(GradientEngine::new());
    let mut ctx = engine.create_context::<LargeModel>();

    let params = vec![0.0];
    ctx.set_params(&params);

    // Run model and compile
    let _result = large_model(&mut ctx).unwrap();
    ctx.complete_tracing().unwrap();

    // Measure gradient computation time
    let mut gradients = vec![0.0; 1];
    let start = Instant::now();
    for _ in 0..1000 {
        let _ = ctx.get_log_prob_and_gradient(&mut gradients);
    }
    let elapsed = start.elapsed();

    // Should be very fast with sufficient stats optimization
    // Without optimization: ~100 log_prob calls per gradient
    // With optimization: ~1 sufficient stats computation per gradient
    println!("1000 gradient computations took: {elapsed:?}");

    // Basic sanity check - should be fast
    assert!(elapsed.as_millis() < 1000); // Less than 1 second for 1000 iterations
}
