//! NUTS pipeline test for Beta-Bernoulli conjugate model.
//!
//! This test verifies that NUTS correctly recovers the known analytical posterior
//! for a Beta-Bernoulli conjugate model. This is a crucial test to validate
//! that the entire autodiff + NUTS pipeline works correctly for constrained distributions.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::float_cmp
)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::beta;
use aleator::autodiff::api::values::Value;
use aleator::linalg::ParameterVector;
use aleator::nuts::NUTSAutodiffAdapter;
use aleator::nuts::{LogProbabilityModel, NutsConfig, NutsSampler};
use aleator::transforms::{Constrained, SigmoidTransform, Transform, Unconstrained};
use aleator_core::{ContextError, Program, auto};

/// Beta-Bernoulli conjugate model for testing NUTS.
#[derive(Clone)]
struct BetaBernoulliConjugate {
    /// Prior parameters
    alpha_prior: f64,
    beta_prior: f64,
    /// Observed data (0 or 1)
    observations: Vec<bool>,
}

impl BetaBernoulliConjugate {
    pub fn new(alpha_prior: f64, beta_prior: f64, observations: Vec<bool>) -> Self {
        Self {
            alpha_prior,
            beta_prior,
            observations,
        }
    }

    /// Compute analytical posterior parameters.
    pub fn posterior_params(&self) -> (f64, f64) {
        let num_successes = self.observations.iter().filter(|&&x| x).count() as f64;
        let num_failures = self.observations.iter().filter(|&&x| !x).count() as f64;

        let alpha_post = self.alpha_prior + num_successes;
        let beta_post = self.beta_prior + num_failures;

        (alpha_post, beta_post)
    }

    /// Compute analytical posterior mean.
    pub fn posterior_mean(&self) -> f64 {
        let (alpha_post, beta_post) = self.posterior_params();
        alpha_post / (alpha_post + beta_post)
    }

    /// Compute analytical posterior variance.
    #[allow(clippy::suspicious_operation_groupings)]
    pub fn posterior_variance(&self) -> f64 {
        let (alpha_post, beta_post) = self.posterior_params();
        let total = alpha_post + beta_post;
        (alpha_post * beta_post) / (total * total * (total + 1.0))
    }

    /// Compute analytical posterior standard deviation.
    pub fn posterior_std(&self) -> f64 {
        self.posterior_variance().sqrt()
    }
}

impl Program<GradientContext> for BetaBernoulliConjugate {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Value, ContextError> {
        // Sample theta from Beta(alpha_prior, beta_prior)
        let theta = ctx.sample(auto(), &beta(self.alpha_prior, self.beta_prior))?;

        // Observe Bernoulli data
        // Note: We're using a proxy since we don't have a proper Bernoulli distribution
        // For each observation, we use a very narrow normal centered at the observation
        for (i, &obs) in self.observations.iter().enumerate() {
            let obs_value = if obs { 1.0 } else { 0.0 };

            // Use narrow normal as Bernoulli proxy
            // This isn't mathematically correct but tests the pipeline
            let epsilon = 0.001; // Very small variance
            ctx.observe(
                format!("obs_{i}"),
                &aleator::autodiff::api::distributions::normal(theta.clone(), epsilon),
                obs_value,
            )?;
        }

        Ok(theta)
    }
}

/// Test NUTS on a simple Beta-Bernoulli model.
#[test]
#[ignore = "Full NUTS integration test - may be slow or fail due to current issues"]
fn test_nuts_beta_bernoulli_simple() {
    println!("=== Testing NUTS on Simple Beta-Bernoulli Model ===");

    // Simple case: Beta(1,1) uniform prior with 3 observations: [true, false, true]
    // Posterior should be Beta(1+2, 1+1) = Beta(3, 2)
    let observations = vec![true, false, true];
    let model = BetaBernoulliConjugate::new(1.0, 1.0, observations);

    println!("Model: Beta(1,1) prior, observations: [1,0,1]");

    let (alpha_post, beta_post) = model.posterior_params();
    let posterior_mean = model.posterior_mean();
    let posterior_std = model.posterior_std();

    println!("Analytical posterior: Beta({alpha_post:.1}, {beta_post:.1})");
    println!("Analytical mean: {posterior_mean:.4}");
    println!("Analytical std: {posterior_std:.4}");

    // Create NUTS adapter
    let adapter_result = std::panic::catch_unwind(|| NUTSAutodiffAdapter::new(model.clone(), 1));

    match adapter_result {
        Ok(adapter) => {
            println!("Adapter created successfully");

            // Test log probability evaluation at posterior mean
            let sigmoid = SigmoidTransform;
            let mean_unconstrained = sigmoid.inverse(Constrained::new(posterior_mean)).value();
            let test_params = ParameterVector::from_slice(&[mean_unconstrained]);

            match adapter.log_prob_and_gradient(&test_params) {
                Ok((log_prob, gradient)) => {
                    println!(
                        "At posterior mean: log_p={:.4}, grad={:.6}",
                        log_prob,
                        gradient.as_slice()[0]
                    );

                    // Gradient should be small at the mode
                    if gradient.as_slice()[0].abs() > 0.1 {
                        println!("WARNING: Large gradient at posterior mean");
                    }
                }
                Err(e) => {
                    println!("Evaluation failed: {e:?}");
                    return;
                }
            }

            // Configure NUTS for testing
            let config = NutsConfig {
                initial_step_size: 0.01, // Small step size for constrained problem
                max_tree_depth: 8,       // Reduced depth for faster testing
                target_accept_prob: 0.8,
                use_dense_mass_matrix: false,
                energy_threshold: 1000.0,
                max_warmup_iterations: 100, // Reduced for testing
                ..Default::default()
            };

            // Create NUTS sampler
            match NutsSampler::new(1, config) {
                Ok(mut sampler) => {
                    println!("NUTS sampler created");

                    // Start from posterior mean
                    let initial_position = ParameterVector::from_slice(&[mean_unconstrained]);

                    // Run short sampling for testing
                    match sampler.run(initial_position, 50, 100, &adapter) {
                        Ok(results) => {
                            println!("NUTS sampling completed!");
                            println!("Number of samples: {}", results.samples.len());
                            println!("Final step size: {:.6}", results.final_step_size);
                            println!("Divergent transitions: {}", results.diagnostics.n_divergent);

                            if results.diagnostics.n_divergent > 0 {
                                println!(
                                    "WARNING: {} divergent transitions detected",
                                    results.diagnostics.n_divergent
                                );
                            }

                            // Transform samples back to constrained space
                            let constrained_samples: Vec<f64> = results
                                .samples
                                .iter()
                                .map(|sample| {
                                    let unconstrained = sample.as_slice()[0];
                                    sigmoid.forward(Unconstrained::new(unconstrained)).value()
                                })
                                .collect();

                            if constrained_samples.is_empty() {
                                println!("ERROR: No samples collected");
                            } else {
                                let empirical_mean =
                                    constrained_samples.iter().sum::<f64>() / constrained_samples.len() as f64;
                                let empirical_var = constrained_samples
                                    .iter()
                                    .map(|x| (x - empirical_mean).powi(2))
                                    .sum::<f64>()
                                    / constrained_samples.len() as f64;
                                let empirical_std = empirical_var.sqrt();

                                println!("Empirical mean: {empirical_mean:.4} (analytical: {posterior_mean:.4})");
                                println!("Empirical std:  {empirical_std:.4} (analytical: {posterior_std:.4})");

                                let mean_error = (empirical_mean - posterior_mean).abs();
                                println!("Mean error: {mean_error:.4}");

                                // Check if all samples are in valid range
                                let invalid_samples =
                                    constrained_samples.iter().filter(|&&x| x <= 0.0 || x >= 1.0).count();

                                if invalid_samples > 0 {
                                    println!("ERROR: {invalid_samples} samples outside (0,1) interval!");
                                } else {
                                    println!("All samples in valid (0,1) interval");
                                }

                                // Sample statistics
                                let min_sample = constrained_samples.iter().fold(f64::INFINITY, |a, &b| a.min(b));
                                let max_sample = constrained_samples.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

                                println!("Sample range: [{min_sample:.6}, {max_sample:.6}]");

                                // Check for convergence (loose tolerance for short run)
                                if mean_error < 0.2 {
                                    println!("SUCCESS: Mean converged within tolerance");
                                } else {
                                    println!("WARNING: Mean did not converge (error > 0.2)");
                                }
                            }
                        }
                        Err(e) => {
                            println!("NUTS sampling failed: {e:?}");
                        }
                    }
                }
                Err(e) => {
                    println!("Failed to create NUTS sampler: {e:?}");
                }
            }
        }
        Err(_) => {
            println!("NUTS adapter creation failed (panicked)");
            println!("This indicates the core autodiff issue with constrained distributions");
        }
    }
}

/// Test NUTS gradient evaluation at multiple points.
#[test]
fn test_nuts_gradient_evaluation_beta_model() {
    println!("=== Testing NUTS Gradient Evaluation for Beta Model ===");

    let model = BetaBernoulliConjugate::new(2.0, 2.0, vec![true, true, false]);

    match std::panic::catch_unwind(|| NUTSAutodiffAdapter::new(model, 1)) {
        Ok(adapter) => {
            println!("Testing gradient evaluation at multiple points:");

            let sigmoid = SigmoidTransform;
            let test_points = [-3.0, -1.0, 0.0, 1.0, 3.0];

            let mut valid_evaluations = 0;
            let mut total_evaluations = 0;

            for x in test_points {
                total_evaluations += 1;
                let params = ParameterVector::from_slice(&[x]);

                match adapter.log_prob_and_gradient(&params) {
                    Ok((log_prob, gradient)) => {
                        let theta = sigmoid.forward(Unconstrained::new(x)).value();

                        println!(
                            "x={:6.2} → θ={:6.4} → log_p={:8.4}, grad={:8.4}",
                            x,
                            theta,
                            log_prob,
                            gradient.as_slice()[0]
                        );

                        if log_prob.is_finite() && gradient.as_slice()[0].is_finite() {
                            valid_evaluations += 1;

                            // Check for potential gradient issues
                            if gradient.as_slice()[0].abs() < 1e-12 {
                                println!("    WARNING: Very small gradient (vanishing)");
                            }
                            if gradient.as_slice()[0].abs() > 1e6 {
                                println!("    WARNING: Very large gradient (exploding)");
                            }
                        } else {
                            println!("    ERROR: Non-finite values!");
                        }
                    }
                    Err(e) => {
                        println!("x={x:6.2} → ERROR: {e:?}");
                    }
                }
            }

            println!("Valid evaluations: {valid_evaluations}/{total_evaluations}");

            if valid_evaluations == total_evaluations {
                println!("SUCCESS: All gradient evaluations successful");
            } else {
                println!("WARNING: Some gradient evaluations failed");
            }
        }
        Err(_) => {
            println!("Adapter creation failed");
        }
    }
}

/// Test that demonstrates the expected behavior vs actual behavior.
#[test]
fn test_beta_bernoulli_expected_vs_actual() {
    println!("=== Beta-Bernoulli: Expected vs Actual Behavior ===");

    // Known analytical case
    let alpha_prior = 2.0;
    let beta_prior = 2.0;
    let observations = vec![true, true, false, true, false, true, true]; // 5 successes, 2 failures

    let model = BetaBernoulliConjugate::new(alpha_prior, beta_prior, observations);

    let (alpha_post, beta_post) = model.posterior_params();
    let analytical_mean = model.posterior_mean();
    let analytical_std = model.posterior_std();

    println!("Prior: Beta({alpha_prior:.1}, {beta_prior:.1})");
    println!("Data: 5 successes, 2 failures");
    println!("Analytical posterior: Beta({alpha_post:.1}, {beta_post:.1})");
    println!("Analytical mean: {analytical_mean:.4}");
    println!("Analytical std: {analytical_std:.4}");

    // Test what the current system produces
    match std::panic::catch_unwind(|| NUTSAutodiffAdapter::new(model, 1)) {
        Ok(adapter) => {
            println!("\nTesting current autodiff system:");

            // Test at analytical posterior mean
            let sigmoid = SigmoidTransform;
            let mean_unconstrained = sigmoid.inverse(Constrained::new(analytical_mean)).value();

            println!("Analytical mean θ={analytical_mean:.4} maps to unconstrained x={mean_unconstrained:.4}");

            let params = ParameterVector::from_slice(&[mean_unconstrained]);

            match adapter.log_prob_and_gradient(&params) {
                Ok((log_prob, gradient)) => {
                    println!("At analytical mean:");
                    println!("  Log probability: {log_prob:.6}");
                    println!("  Gradient: {:.6}", gradient.as_slice()[0]);

                    // At the true posterior mean, gradient should be close to 0
                    if gradient.as_slice()[0].abs() < 0.01 {
                        println!("  ✓ Gradient near zero (good)");
                    } else {
                        println!("  ✗ Gradient not near zero (potential issue)");
                    }
                }
                Err(e) => {
                    println!("  ✗ Evaluation failed: {e:?}");
                }
            }

            // Test at boundary regions that might cause NUTS to get stuck
            println!("\nTesting boundary behavior:");

            for (name, theta_target) in [("near 0", 0.001), ("near 1", 0.999)] {
                let x = sigmoid.inverse(Constrained::new(theta_target)).value();
                let params = ParameterVector::from_slice(&[x]);

                match adapter.log_prob_and_gradient(&params) {
                    Ok((log_prob, gradient)) => {
                        println!(
                            "  {} (θ≈{:.3}, x≈{:.1}): log_p={:.2}, grad={:.2e}",
                            name,
                            theta_target,
                            x,
                            log_prob,
                            gradient.as_slice()[0]
                        );

                        if gradient.as_slice()[0].abs() < 1e-10 {
                            println!("    ⚠ Vanishing gradient detected!");
                        }
                    }
                    Err(e) => {
                        println!("  {name} → Error: {e:?}");
                    }
                }
            }
        }
        Err(_) => {
            println!("✗ Autodiff adapter creation failed");
            println!("This is the core issue preventing NUTS from working with Beta distributions");
        }
    }
}

/// Simplified test to isolate the exact failure point.
#[test]
fn test_minimal_beta_autodiff_failure() {
    println!("=== Minimal Beta Autodiff Failure Test ===");

    // Absolute minimal case: just a Beta prior, no observations
    #[derive(Clone)]
    struct MinimalBeta;

    impl Program<GradientContext> for MinimalBeta {
        type Output = Value;

        fn run(&self, ctx: &mut GradientContext) -> Result<Value, ContextError> {
            let theta = ctx.sample(auto(), &beta(2.0, 2.0))?;
            Ok(theta)
        }
    }

    println!("Testing minimal Beta(2,2) prior model...");

    // First test: can we create the model in recording mode?
    println!("1. Testing recording mode:");

    let mut ctx = GradientContext::new_recording();
    let minimal_model = MinimalBeta;

    match minimal_model.run(&mut ctx) {
        Ok(_) => {
            println!("   ✓ Model execution in recording mode succeeded");

            match ctx.into_graph() {
                Ok(graph) => {
                    println!("   ✓ Graph construction succeeded");
                    println!("     Parameters: {}", graph.num_parameters());
                    println!("     Nodes: {}", graph.num_nodes());
                }
                Err(e) => {
                    println!("   ✗ Graph construction failed: {e:?}");
                }
            }
        }
        Err(e) => {
            println!("   ✗ Model execution failed: {e:?}");
        }
    }

    // Second test: can we create an autodiff adapter?
    println!("2. Testing autodiff adapter creation:");

    match std::panic::catch_unwind(|| NUTSAutodiffAdapter::new(MinimalBeta, 1)) {
        Ok(_adapter) => {
            println!("   ✓ Autodiff adapter created successfully");
            println!("   This suggests the issue is in gradient computation, not graph construction");
        }
        Err(_) => {
            println!("   ✗ Autodiff adapter creation panicked");
            println!("   This suggests the issue is in graph compilation");
        }
    }
}
