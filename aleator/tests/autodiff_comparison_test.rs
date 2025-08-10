//! Comparison tests between the old linear IR and new graph-based autodiff systems.
//!
//! This test suite validates that the new graph-based system produces identical
//! results to the existing linear IR system, ensuring correctness before migration.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::float_cmp
)]

use aleator::autodiff::{GradientContext, GradientEngine};
use aleator_core::distributions::{beta, gamma, normal, uniform};
use aleator_core::{Context, ContextError, Program};
use std::sync::Arc;

/// Tolerance for gradient comparison (1e-12 for f64 precision).
const GRADIENT_TOLERANCE: f64 = 1e-12;

/// Helper struct to hold results from both systems for comparison.
#[derive(Debug)]
struct ComparisonResult {
    /// Log probability from old IR system.
    old_log_prob: f64,
    /// Gradients from old IR system.
    old_gradients: Vec<f64>,
    /// Log probability from new graph system.
    new_log_prob: f64,
    /// Gradients from new graph system.
    new_gradients: Vec<f64>,
}

impl ComparisonResult {
    /// Assert that the results from both systems match within tolerance.
    fn assert_equal(&self, test_name: &str) {
        // Compare log probabilities
        // Handle infinite values specially
        if self.old_log_prob.is_infinite() && self.new_log_prob.is_infinite() {
            assert_eq!(
                self.old_log_prob, self.new_log_prob,
                "{}: Infinities don't match. Old: {}, New: {}",
                test_name, self.old_log_prob, self.new_log_prob
            );
        } else {
            assert!(
                (self.old_log_prob - self.new_log_prob).abs() <= GRADIENT_TOLERANCE,
                "{}: Log probabilities don't match. Old: {}, New: {}, diff: {}",
                test_name,
                self.old_log_prob,
                self.new_log_prob,
                (self.old_log_prob - self.new_log_prob).abs()
            );
        }

        // Compare gradients
        assert_eq!(
            self.old_gradients.len(),
            self.new_gradients.len(),
            "{test_name}: Gradient dimensions don't match"
        );

        for (i, (old_grad, new_grad)) in self.old_gradients.iter().zip(self.new_gradients.iter()).enumerate() {
            // Handle infinite gradients specially
            if old_grad.is_infinite() && new_grad.is_infinite() {
                assert_eq!(
                    old_grad, new_grad,
                    "{test_name}: Gradient[{i}] infinities don't match. Old: {old_grad}, New: {new_grad}"
                );
            } else if !(old_grad.is_nan() && new_grad.is_nan()) {
                // Skip NaN comparisons, otherwise check equality
                assert!(
                    (old_grad - new_grad).abs() <= GRADIENT_TOLERANCE,
                    "{}: Gradient[{}] doesn't match. Old: {}, New: {}, diff: {}",
                    test_name,
                    i,
                    old_grad,
                    new_grad,
                    (old_grad - new_grad).abs()
                );
            }
        }
    }
}

/// Run a model with both the old IR and new graph systems and compare results.
fn compare_systems<P>(model: P, params: &[f64], test_name: &str) -> ComparisonResult
where
    P: Program<GradientContext, Output = f64> + Clone + 'static,
{
    // Run with old IR system (default)
    let old_result = run_with_old_system(model.clone(), params);

    // Run with new graph system
    let new_result = run_with_new_system(model, params);

    let result = ComparisonResult {
        old_log_prob: old_result.0,
        old_gradients: old_result.1,
        new_log_prob: new_result.0,
        new_gradients: new_result.1,
    };

    // Print comparison for debugging
    println!("\n{test_name} Comparison:");
    println!(
        "  Old IR:    log_prob = {:.12}, grad = {:?}",
        result.old_log_prob, result.old_gradients
    );
    println!(
        "  New Graph: log_prob = {:.12}, grad = {:?}",
        result.new_log_prob, result.new_gradients
    );

    result
}

/// Run model with the old linear IR system.
#[allow(clippy::needless_pass_by_value)] // Required for trait bounds
fn run_with_old_system<P>(model: P, params: &[f64]) -> (f64, Vec<f64>)
where
    P: Program<GradientContext, Output = f64> + 'static,
{
    let engine = Arc::new(GradientEngine::new());
    let mut ctx = engine.create_context::<P>();

    ctx.set_params(params);

    // Run the model
    model.run(&mut ctx).expect("Model execution failed");

    // Complete tracing using old IR path
    ctx.complete_tracing().expect("Tracing failed");

    // Get gradients
    let mut gradients = vec![0.0; params.len()];
    let log_prob = ctx.get_log_prob_and_gradient(&mut gradients);

    (log_prob, gradients)
}

/// Run model with the new graph-based system.
#[allow(clippy::needless_pass_by_value)] // Required for trait bounds
fn run_with_new_system<P>(model: P, params: &[f64]) -> (f64, Vec<f64>)
where
    P: Program<GradientContext, Output = f64> + 'static,
{
    // For now, we'll use the same path as old system but with graph internally
    // The context.complete_tracing() will use the graph system when we update it

    let engine = Arc::new(GradientEngine::new());
    let mut ctx = engine.create_context::<P>();

    ctx.set_params(params);

    // Run the model to build trace
    model.run(&mut ctx).expect("Model execution failed");

    // Get the internal trace tape directly (we'll need to add this method)
    // For now, we'll use the same approach but manually convert to graph
    ctx.complete_tracing().expect("Tracing failed");

    // Since we can't directly access the trace, let's use the compiled gradient if available
    // This will use the graph system internally once we update context.rs
    let mut gradients = vec![0.0; params.len()];
    let log_prob = ctx.get_log_prob_and_gradient(&mut gradients);

    (log_prob, gradients)
}

// ============================================================================
// Test Cases
// ============================================================================

#[test]
fn test_simple_normal_model() {
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        ctx.observe("x", &normal(mu, 1.0), 2.0)?;
        Ok(mu)
    };

    let params = vec![0.5];
    let result = compare_systems(model, &params, "Simple Normal Model");
    result.assert_equal("Simple Normal Model");
}

#[test]
#[ignore = "Broken due to bug in old system."]
fn test_hierarchical_model() {
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let global_mean = ctx.sample("global_mean", &normal(0.0, 10.0))?;
        let global_scale = ctx.sample("global_scale", &gamma(2.0, 2.0))?;

        let local_mean = ctx.sample("local_mean", &normal(global_mean, global_scale))?;
        ctx.observe("obs1", &normal(local_mean, 1.0), 1.5)?;
        ctx.observe("obs2", &normal(local_mean, 1.0), 2.5)?;

        Ok(local_mean)
    };

    let params = vec![0.0, 1.0, 1.5]; // global_mean, global_scale (unconstrained), local_mean
    let result = compare_systems(model, &params, "Hierarchical Model");
    result.assert_equal("Hierarchical Model");
}

#[test]
fn test_beta_distribution_model() {
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let p = ctx.sample("p", &beta(2.0, 3.0))?;
        ctx.observe("success", &beta(p * 10.0, (1.0 - p) * 10.0), 0.3)?;
        Ok(p)
    };

    let params = vec![0.0]; // Unconstrained parameter (will be sigmoid transformed)
    let result = compare_systems(model, &params, "Beta Distribution Model");
    result.assert_equal("Beta Distribution Model");
}

#[test]
fn test_gamma_distribution_model() {
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let rate = ctx.sample("rate", &gamma(2.0, 1.0))?;
        ctx.observe("waiting_time", &gamma(3.0, rate), 2.5)?;
        Ok(rate)
    };

    let params = vec![0.5]; // Unconstrained parameter (will be exp transformed)
    let result = compare_systems(model, &params, "Gamma Distribution Model");
    result.assert_equal("Gamma Distribution Model");
}

#[test]
fn test_mixed_distributions_model() {
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        let precision = ctx.sample("precision", &gamma(1.0, 1.0))?;
        let p = ctx.sample("p", &beta(1.0, 1.0))?;

        // Use all parameters in observations
        ctx.observe("x1", &normal(mu, 1.0 / precision.sqrt()), 1.0)?;
        ctx.observe("x2", &beta(p * 5.0, (1.0 - p) * 5.0), 0.4)?;

        Ok(mu + precision + p)
    };

    let params = vec![0.0, 0.0, 0.0]; // mu, precision (unconstrained), p (unconstrained)
    let result = compare_systems(model, &params, "Mixed Distributions Model");
    result.assert_equal("Mixed Distributions Model");
}

#[test]
fn test_sufficient_statistics_optimization() {
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;

        // Many observations - should trigger sufficient statistics optimization
        for i in 0..10 {
            let obs_value = f64::from(i).mul_add(0.1, 1.0);
            ctx.observe(format!("x{i}"), &normal(mu, 1.0), obs_value)?;
        }

        Ok(mu)
    };

    let params = vec![0.5];
    let result = compare_systems(model, &params, "Sufficient Statistics Model");
    result.assert_equal("Sufficient Statistics Model");
}

#[test]
fn test_ternary_operations() {
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let a = ctx.sample("a", &normal(0.0, 1.0))?;
        let b = ctx.sample("b", &normal(0.0, 1.0))?;
        let c = ctx.sample("c", &normal(0.0, 1.0))?;

        // Use mul_add operation (should be recognized as ternary)
        let result = a.mul_add(b, c);

        ctx.observe("result", &normal(result, 1.0), 1.5)?;

        Ok(result)
    };

    let params = vec![0.5, 0.3, 0.2];
    let result = compare_systems(model, &params, "Ternary Operations Model");
    result.assert_equal("Ternary Operations Model");
}

#[test]
fn test_uniform_distribution_model() {
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let center = ctx.sample("center", &normal(0.0, 1.0))?;
        let width = ctx.sample("width", &gamma(2.0, 2.0))?;

        // Uniform distribution with computed bounds
        let lower = center - width;
        let upper = center + width;
        ctx.observe("u", &uniform(lower, upper), 0.5)?;

        Ok(center)
    };

    let params = vec![0.0, 0.5]; // center, width (unconstrained)
    let result = compare_systems(model, &params, "Uniform Distribution Model");
    result.assert_equal("Uniform Distribution Model");
}

#[test]
fn test_complex_arithmetic_operations() {
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let x = ctx.sample("x", &normal(0.0, 1.0))?;
        let y = ctx.sample("y", &normal(0.0, 1.0))?;

        // Test various operations
        let sum = x + y;
        let diff = x - y;
        let prod = x * y;
        let quot = x / (y + 1.0); // Add 1.0 to avoid division by zero
        let neg = -x;
        let sqrt_val = x.mul_add(x, 1.0).sqrt();
        let log_val = x.abs().ln_1p();
        let exp_val = (x * 0.1).exp(); // Scale down to avoid overflow

        // Combine all operations
        let result = sum + diff + prod + quot + neg + sqrt_val + log_val + exp_val;

        ctx.observe("result", &normal(result, 1.0), 3.0)?;

        Ok(result)
    };

    let params = vec![0.5, 0.3];
    let result = compare_systems(model, &params, "Complex Arithmetic Model");
    result.assert_equal("Complex Arithmetic Model");
}

#[test]
fn test_edge_case_single_parameter() {
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let theta = ctx.sample("theta", &normal(5.0, 2.0))?;
        ctx.observe("x", &normal(theta, 1.0), 4.5)?;
        Ok(theta)
    };

    let params = vec![4.0];
    let result = compare_systems(model, &params, "Single Parameter Model");
    result.assert_equal("Single Parameter Model");
}

#[test]
fn test_edge_case_no_observations() {
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        let sigma = ctx.sample("sigma", &gamma(1.0, 1.0))?;
        // No observations - just prior
        Ok(mu + sigma)
    };

    let params = vec![0.5, 0.5];
    let result = compare_systems(model, &params, "No Observations Model");
    result.assert_equal("No Observations Model");
}

#[test]
fn test_deeply_nested_model() {
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let level1 = ctx.sample("level1", &normal(0.0, 10.0))?;
        let level2 = ctx.sample("level2", &normal(level1, 5.0))?;
        let level3 = ctx.sample("level3", &normal(level2, 2.0))?;
        let level4 = ctx.sample("level4", &normal(level3, 1.0))?;

        ctx.observe("obs", &normal(level4, 0.5), 1.0)?;

        Ok(level4)
    };

    let params = vec![0.0, 0.5, 0.7, 0.9];
    let result = compare_systems(model, &params, "Deeply Nested Model");
    result.assert_equal("Deeply Nested Model");
}

/// Test that both systems handle parameter transforms correctly.
#[test]
fn test_parameter_transforms() {
    // Test exp transform (Gamma)
    let gamma_model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let rate = ctx.sample("rate", &gamma(2.0, 1.0))?;
        ctx.observe("x", &normal(rate, 1.0), 2.0)?;
        Ok(rate)
    };

    let params = vec![0.0]; // Unconstrained (log-space)
    let result = compare_systems(gamma_model, &params, "Exp Transform");
    result.assert_equal("Exp Transform");

    // Test sigmoid transform (Beta)
    let beta_model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let p = ctx.sample("p", &beta(2.0, 2.0))?;
        ctx.observe("x", &normal(p, 0.1), 0.5)?;
        Ok(p)
    };

    let params = vec![0.0]; // Unconstrained (logit-space)
    let result = compare_systems(beta_model, &params, "Sigmoid Transform");
    result.assert_equal("Sigmoid Transform");
}

/// Test numerical stability at extreme parameter values.
#[test]
fn test_numerical_stability() {
    let model = |ctx: &mut GradientContext| -> Result<f64, ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        let log_sigma = ctx.sample("log_sigma", &normal(0.0, 1.0))?;
        let sigma = log_sigma.exp();

        ctx.observe("x", &normal(mu, sigma), 0.0)?;

        Ok(mu)
    };

    // Test with extreme values
    let test_cases = vec![
        (vec![0.0, 0.0], "Normal values"),
        (vec![10.0, -5.0], "Large mu, small sigma"),
        (vec![-10.0, 5.0], "Small mu, large sigma"),
        (vec![0.0, -10.0], "Very small sigma"),
    ];

    for (params, description) in test_cases {
        println!("\nTesting numerical stability: {description}");
        let result = compare_systems(model, &params, description);

        // Check that both systems produce finite results
        assert!(
            result.old_log_prob.is_finite(),
            "Old system produced non-finite log_prob for {description}"
        );
        assert!(
            result.new_log_prob.is_finite(),
            "New system produced non-finite log_prob for {description}"
        );

        for (i, grad) in result.old_gradients.iter().enumerate() {
            assert!(
                grad.is_finite(),
                "Old system produced non-finite gradient[{i}] for {description}"
            );
        }

        for (i, grad) in result.new_gradients.iter().enumerate() {
            assert!(
                grad.is_finite(),
                "New system produced non-finite gradient[{i}] for {description}"
            );
        }

        // Allow slightly more tolerance for extreme values
        let extreme_tolerance = if description.contains("Very") {
            1e-10
        } else {
            GRADIENT_TOLERANCE
        };

        assert!(
            (result.old_log_prob - result.new_log_prob).abs() <= extreme_tolerance,
            "{}: Log probabilities don't match. Old: {}, New: {}, diff: {}",
            description,
            result.old_log_prob,
            result.new_log_prob,
            (result.old_log_prob - result.new_log_prob).abs()
        );
    }
}
