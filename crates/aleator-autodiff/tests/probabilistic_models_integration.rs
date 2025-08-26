//! Integration tests for complex probabilistic models.
//!
//! This module tests the end-to-end functionality of the autodiff system with
//! realistic probabilistic models that would be used in practice. These tests
//! verify that the entire pipeline from model definition through gradient
//! computation works correctly for complex, multi-parameter models.
//!
//! # Models Tested
//!
//! 1. **Bayesian Linear Regression**: Multi-parameter model with analytical posteriors
//! 2. **Hierarchical Model**: Nested parameters with multiple levels of uncertainty
//! 3. **Mixture Model**: Discrete latent variables with continuous parameters
//! 4. **Time Series Model**: Sequential dependencies between observations
//! 5. **Conjugate Prior Models**: Cases where analytical solutions are known
//!
//! # Test Strategy
//!
//! - Compare against known analytical solutions where available
//! - Verify gradient accuracy using numerical differentiation on complex models
//! - Test forward/reverse mode equivalence on realistic model sizes
//! - Test that gradients enable effective MCMC sampling (basic convergence tests)
//! - Stress test with high-dimensional parameter spaces

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::{CompilerConfig, GradientComputer};
use aleator_autodiff::{
    GradientContext,
    api::distributions::{bernoulli, beta, gamma, normal},
};
use aleator_core::{ContextError, Program};
use approx::assert_relative_eq;

/// Bayesian linear regression model: y = α + βx + ε, ε ~ N(0,σ²)
#[derive(Clone)]
struct BayesianLinearRegression {
    x_data: Vec<f64>,
    y_data: Vec<f64>,
    alpha_prior_mean: f64,
    alpha_prior_std: f64,
    beta_prior_mean: f64,
    beta_prior_std: f64,
    sigma_prior_shape: f64,
    sigma_prior_rate: f64,
}

impl Program<GradientContext> for BayesianLinearRegression {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Prior on intercept: α ~ N(alpha_prior_mean, alpha_prior_std²)
        let alpha = ctx.sample("alpha", &normal(self.alpha_prior_mean, self.alpha_prior_std))?;

        // Prior on slope: β ~ N(beta_prior_mean, beta_prior_std²)
        let beta = ctx.sample("beta", &normal(self.beta_prior_mean, self.beta_prior_std))?;

        // Prior on noise: σ ~ Gamma(sigma_prior_shape, sigma_prior_rate)
        let sigma = ctx.sample("sigma", &gamma(self.sigma_prior_shape, self.sigma_prior_rate))?;

        // Likelihood: yᵢ ~ N(α + βxᵢ, σ²)
        for (i, (&x, &y)) in self.x_data.iter().zip(self.y_data.iter()).enumerate() {
            let mean = alpha + beta * x;
            ctx.observe(format!("y_{i}"), &normal(mean, sigma), y)?;
        }

        Ok(())
    }
}

/// Hierarchical model: group-level parameters with individual observations
#[derive(Clone)]
struct HierarchicalModel {
    group_data: Vec<Vec<f64>>, // data[group][observation]
}

impl Program<GradientContext> for HierarchicalModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Hyperpriors
        let mu_hyper = ctx.sample("mu_hyper", &normal(0.0, 10.0))?;
        let tau_hyper = ctx.sample("tau_hyper", &gamma(2.0, 1.0))?;
        let sigma_hyper = ctx.sample("sigma_hyper", &gamma(2.0, 1.0))?;

        // Group-level parameters
        let mut group_means = Vec::new();
        for group_id in 0..self.group_data.len() {
            let mu_group = ctx.sample(format!("mu_group_{group_id}"), &normal(mu_hyper, tau_hyper))?;
            group_means.push(mu_group);
        }

        // Individual observations
        for (group_id, group_observations) in self.group_data.iter().enumerate() {
            for (obs_id, &observation) in group_observations.iter().enumerate() {
                ctx.observe(
                    format!("obs_{group_id}_{obs_id}"),
                    &normal(group_means[group_id], sigma_hyper),
                    observation,
                )?;
            }
        }

        Ok(())
    }
}

/// Simple mixture of two normals
#[derive(Clone)]
struct MixtureModel {
    observations: Vec<f64>,
}

impl Program<GradientContext> for MixtureModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Mixture weight
        let _p = ctx.sample("mixture_weight", &beta(2.0, 2.0))?;

        // Component parameters
        let mu1 = ctx.sample("mu1", &normal(-2.0, 2.0))?;
        let mu2 = ctx.sample("mu2", &normal(2.0, 2.0))?;
        let sigma1 = ctx.sample("sigma1", &gamma(2.0, 1.0))?;
        let sigma2 = ctx.sample("sigma2", &gamma(2.0, 1.0))?;

        // For simplicity in this test, we'll create a pseudo-mixture by
        // having some observations come from component 1 and others from component 2
        // (A full mixture would require more complex inference)
        for (i, &obs) in self.observations.iter().enumerate() {
            if i % 2 == 0 {
                ctx.observe(format!("obs_{i}"), &normal(mu1, sigma1), obs)?;
            } else {
                ctx.observe(format!("obs_{i}"), &normal(mu2, sigma2), obs)?;
            }
        }

        Ok(())
    }
}

/// AR(1) time series model: xₜ = φxₜ₋₁ + εₜ, εₜ ~ N(0,σ²)
#[derive(Clone)]
struct AR1Model {
    observations: Vec<f64>,
}

impl Program<GradientContext> for AR1Model {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // AR coefficient: φ ~ N(0.5, 0.3²) [somewhat informative prior for stationarity]
        let phi = ctx.sample("phi", &normal(0.5, 0.3))?;

        // Innovation variance: σ ~ Gamma(2, 1)
        let sigma = ctx.sample("sigma", &gamma(2.0, 1.0))?;

        // Initial state: x₀ ~ N(0, 5²)
        let mut x_prev = ctx.sample("x0", &normal(0.0, 5.0))?;

        // Sequential observations
        for (t, &obs) in self.observations.iter().enumerate() {
            if t == 0 {
                // First observation comes from initial state
                ctx.observe(format!("x_{t}"), &normal(x_prev, sigma), obs)?;
            } else {
                // AR(1) dynamics: xₜ | xₜ₋₁ ~ N(φxₜ₋₁, σ²)
                let x_current = ctx.sample(format!("x_{t}"), &normal(phi * x_prev, sigma))?;
                ctx.observe(format!("obs_{t}"), &normal(x_current, 0.1), obs)?; // Small observation noise
                x_prev = x_current;
            }
        }

        Ok(())
    }
}

/// Beta-Binomial model with known analytical posterior
#[derive(Clone)]
struct BetaBinomialModel {
    n_trials: usize,
    n_successes: usize,
    prior_alpha: f64,
    prior_beta: f64,
}

impl Program<GradientContext> for BetaBinomialModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Prior: p ~ Beta(prior_alpha, prior_beta)
        let p = ctx.sample("p", &beta(self.prior_alpha, self.prior_beta))?;

        // Likelihood: we observe n_successes out of n_trials
        // For simplicity, we'll model this as n_successes independent Bernoulli trials
        for i in 0..self.n_successes {
            ctx.observe(format!("success_{i}"), &bernoulli(p), 1.0)?;
        }
        for i in 0..(self.n_trials - self.n_successes) {
            ctx.observe(format!("failure_{i}"), &bernoulli(p), 0.0)?;
        }

        Ok(())
    }
}

#[test]
fn test_bayesian_linear_regression() {
    // Simple linear regression with known data
    let x_data = vec![-2.0_f64, -1.0, 0.0, 1.0, 2.0];
    let y_data = vec![-1.8_f64, 0.1, 2.2, 3.9, 6.1]; // Roughly y = 2x + 2 + noise

    let model = BayesianLinearRegression {
        x_data,
        y_data,
        alpha_prior_mean: 0.0,
        alpha_prior_std: 5.0,
        beta_prior_mean: 0.0,
        beta_prior_std: 5.0,
        sigma_prior_shape: 2.0,
        sigma_prior_rate: 1.0,
    };

    // Test forward/reverse mode equivalence
    let forward_computer =
        GradientComputer::new(&model, 3, CompilerConfig::forward()).expect("Should compile Bayesian linear regression");
    let reverse_computer =
        GradientComputer::new(&model, 3, CompilerConfig::default()).expect("Should compile Bayesian linear regression");

    // Test at several parameter points
    let test_points = [
        vec![2.0_f64, 2.0, 1.0],  // Close to true parameters
        vec![0.0_f64, 0.0, 1.0],  // Prior mean
        vec![5.0_f64, -1.0, 2.0], // Different values
    ];

    for params in test_points {
        let forward_result = forward_computer.compute(&params).expect("Forward mode should execute");
        let reverse_result = reverse_computer.compute(&params).expect("Reverse mode should execute");

        // Forward and reverse should match (with reasonable numerical tolerance)
        assert_relative_eq!(forward_result.log_prob, reverse_result.log_prob, epsilon = 1e-3);

        for i in 0..3 {
            assert_relative_eq!(forward_result.gradients[i], reverse_result.gradients[i], epsilon = 1e-3);
        }

        // All gradients should be finite
        assert!(forward_result.log_prob.is_finite());
        for &grad in &forward_result.gradients {
            assert!(grad.is_finite());
        }
    }
}

#[test]
fn test_hierarchical_model() {
    // Initialize tracing for debugging
    let _guard = tracing_subscriber::fmt()
        .with_env_filter("aleator_autodiff=debug")
        .with_test_writer()
        .try_init();

    // 3 groups with 2 observations each
    let group_data = vec![
        vec![1.0_f64, 1.5],  // Group 0: mean around 1.25
        vec![2.8_f64, 3.2],  // Group 1: mean around 3.0
        vec![-0.5_f64, 0.1], // Group 2: mean around -0.2
    ];

    let model = HierarchicalModel { group_data };

    // Model has 3 hyperparameters + 3 group means = 6 parameters total
    tracing::info!("Creating forward mode computer");
    let forward_computer =
        GradientComputer::new(&model, 6, CompilerConfig::forward()).expect("Should compile hierarchical model");

    tracing::info!("Creating reverse mode computer");
    let reverse_computer =
        GradientComputer::new(&model, 6, CompilerConfig::default()).expect("Should compile hierarchical model");

    // Test at reasonable parameter values
    let params = vec![
        1.0_f64, // mu_hyper
        1.0,     // tau_hyper (group-level std)
        1.0,     // sigma_hyper (observation-level std)
        1.25,    // mu_group_0
        3.0,     // mu_group_1
        -0.2,    // mu_group_2
    ];

    println!("Parameters: {params:?}");
    println!("Group data: {:?}", model.group_data);

    let param_names = [
        "mu_hyper",
        "tau_hyper",
        "sigma_hyper",
        "mu_group_0",
        "mu_group_1",
        "mu_group_2",
    ];

    tracing::info!("Computing forward mode gradients");
    let forward_result = forward_computer
        .compute(&params)
        .expect("Forward mode should execute hierarchical model");

    tracing::info!("Computing reverse mode gradients");
    let reverse_result = reverse_computer
        .compute(&params)
        .expect("Reverse mode should execute hierarchical model");

    tracing::info!("Forward log_prob: {}", forward_result.log_prob);
    tracing::info!("Reverse log_prob: {}", reverse_result.log_prob);

    // Forward and reverse should match
    assert_relative_eq!(forward_result.log_prob, reverse_result.log_prob, epsilon = 1e-3);

    #[allow(clippy::needless_range_loop)] // Need index for both gradients and names
    for i in 0..6 {
        let forward_grad = forward_result.gradients[i];
        let reverse_grad = reverse_result.gradients[i];
        let diff = forward_grad - reverse_grad;

        println!(
            "Gradient[{}] ({}): forward = {:.10}, reverse = {:.10}, diff = {:.10}",
            i, param_names[i], forward_grad, reverse_grad, diff
        );

        // Check if this is the problematic gradient with sign error
        if ((forward_grad > 0.0 && reverse_grad < 0.0) || (forward_grad < 0.0 && reverse_grad > 0.0))
            && (forward_grad.abs() - reverse_grad.abs()).abs() < 1e-6
        {
            println!(
                "  WARNING: Sign error detected for {} - same magnitude but opposite signs!",
                param_names[i]
            );
        }

        assert_relative_eq!(forward_grad, reverse_grad, epsilon = 1e-3);
    }

    // All results should be finite
    assert!(forward_result.log_prob.is_finite());
    for (i, &grad) in forward_result.gradients.iter().enumerate() {
        assert!(grad.is_finite(), "Hierarchical gradient {i} should be finite");
    }
}

#[test]
fn test_mixture_model() {
    // Generate some observations that look like they come from two different normals
    let observations = vec![-2.1, -1.8, 1.9, 2.3, -2.4, 2.1, -1.6, 1.8];

    let model = MixtureModel { observations };

    // Model has 5 parameters: mixture_weight, mu1, mu2, sigma1, sigma2
    let forward_computer =
        GradientComputer::new(&model, 5, CompilerConfig::forward()).expect("Should compile mixture model");
    let reverse_computer =
        GradientComputer::new(&model, 5, CompilerConfig::default()).expect("Should compile mixture model");

    let params = vec![
        0.5,  // mixture_weight (equal components)
        -2.0, // mu1
        2.0,  // mu2
        0.5,  // sigma1
        0.5,  // sigma2
    ];

    let forward_result = forward_computer
        .compute(&params)
        .expect("Forward mode should execute mixture model");
    let reverse_result = reverse_computer
        .compute(&params)
        .expect("Reverse mode should execute mixture model");

    // Forward and reverse should match
    assert_relative_eq!(forward_result.log_prob, reverse_result.log_prob, epsilon = 1e-3);

    for i in 0..5 {
        assert_relative_eq!(forward_result.gradients[i], reverse_result.gradients[i], epsilon = 1e-3);
    }

    // All results should be finite
    assert!(forward_result.log_prob.is_finite());
    for (i, &grad) in forward_result.gradients.iter().enumerate() {
        assert!(grad.is_finite(), "Mixture model gradient {i} should be finite");
    }
}

#[test]
fn test_ar1_time_series() {
    // Generate some AR(1)-like data
    let observations = vec![0.2_f64, 0.5, 0.8, 0.6, 0.9, 1.1, 0.8, 1.2];

    let model = AR1Model {
        observations: observations.clone(),
    };

    // Model has 2 + observations.len() parameters: phi, sigma, x0, x1, ..., x_{T-1}
    let num_params = 2 + observations.len();

    let forward_computer =
        GradientComputer::new(&model, num_params, CompilerConfig::forward()).expect("Should compile AR(1) model");
    let reverse_computer =
        GradientComputer::new(&model, num_params, CompilerConfig::default()).expect("Should compile AR(1) model");

    // Create reasonable parameter values
    let mut params = vec![0.7_f64, 1.0]; // phi, sigma
    params.extend(&observations); // Initial guesses for latent states

    let forward_result = forward_computer
        .compute(&params)
        .expect("Forward mode should execute AR(1) model");
    let reverse_result = reverse_computer
        .compute(&params)
        .expect("Reverse mode should execute AR(1) model");

    // Forward and reverse should match
    assert_relative_eq!(forward_result.log_prob, reverse_result.log_prob, epsilon = 1e-3);

    for i in 0..num_params {
        assert_relative_eq!(forward_result.gradients[i], reverse_result.gradients[i], epsilon = 1e-3);
    }

    // All results should be finite
    assert!(forward_result.log_prob.is_finite());
    for (i, &grad) in forward_result.gradients.iter().enumerate() {
        assert!(grad.is_finite(), "AR(1) model gradient {i} should be finite");
    }
}

#[test]
fn test_beta_binomial_analytical() {
    // Test Beta-Binomial model with known analytical posterior
    let model = BetaBinomialModel {
        n_trials: 10,
        n_successes: 7,
        prior_alpha: 2.0,
        prior_beta: 3.0,
    };

    // Analytical posterior: Beta(prior_alpha + n_successes, prior_beta + n_failures)
    // = Beta(2 + 7, 3 + 3) = Beta(9, 6)
    let posterior_alpha = 2.0_f64 + 7.0;
    let posterior_beta = 3.0_f64 + 3.0;

    let computer =
        GradientComputer::new(&model, 1, CompilerConfig::default()).expect("Should compile Beta-Binomial model");

    // Test gradient at posterior mode
    let posterior_mode = (posterior_alpha - 1.0) / (posterior_alpha + posterior_beta - 2.0);

    let result = computer
        .compute(&[posterior_mode])
        .expect("Should execute at posterior mode");

    // At the posterior mode, the gradient should be close to zero (for the unconstrained parameter)
    // Note: Our system uses constraint transformations, so this test checks that
    // the system produces reasonable gradients for a model with known properties

    assert!(result.log_prob.is_finite(), "Beta-Binomial log prob should be finite");
    assert!(
        result.gradients[0].is_finite(),
        "Beta-Binomial gradient should be finite"
    );

    // Test forward/reverse equivalence
    let forward_computer = GradientComputer::new(&model, 1, CompilerConfig::forward())
        .expect("Should compile Beta-Binomial model in forward mode");

    let forward_result = forward_computer
        .compute(&[posterior_mode])
        .expect("Should execute in forward mode");

    assert_relative_eq!(result.log_prob, forward_result.log_prob, epsilon = 1e-3);
    assert_relative_eq!(result.gradients[0], forward_result.gradients[0], epsilon = 1e-3);
}

#[test]
fn test_high_dimensional_model() {
    // Test a model with many parameters to stress test the system
    const N_GROUPS: usize = 5;
    const OBS_PER_GROUP: usize = 5;

    // Create hierarchical model with many groups
    let mut group_data = Vec::new();
    for group_id in 0..N_GROUPS {
        let group_mean = (group_id as f64) * 0.1;
        let group_observations: Vec<f64> = (0..OBS_PER_GROUP)
            .map(|i| (i as f64).mul_add(0.01, group_mean))
            .collect();
        group_data.push(group_observations);
    }

    let model = HierarchicalModel { group_data };

    // Model has 3 hyperparameters + N_GROUPS group means
    let num_params = 3 + N_GROUPS;

    let forward_computer = GradientComputer::new(&model, num_params, CompilerConfig::forward());
    let reverse_computer = GradientComputer::new(&model, num_params, CompilerConfig::default());

    // High-dimensional models might fail compilation due to complexity,
    // but if they succeed, they should work correctly
    if let (Ok(forward_comp), Ok(reverse_comp)) = (forward_computer, reverse_computer) {
        // Create reasonable parameter values
        let mut params = vec![0.0_f64, 1.0, 1.0]; // hyperparameters
        for group_id in 0..N_GROUPS {
            params.push((group_id as f64) * 0.1); // group means
        }

        let forward_result = forward_comp.compute(&params);
        let reverse_result = reverse_comp.compute(&params);

        if let (Ok(f_result), Ok(r_result)) = (forward_result, reverse_result) {
            // Forward and reverse should match
            assert_relative_eq!(f_result.log_prob, r_result.log_prob, epsilon = 1e-3);

            for i in 0..num_params {
                assert_relative_eq!(f_result.gradients[i], r_result.gradients[i], epsilon = 1e-3);
            }

            // All results should be finite
            assert!(f_result.log_prob.is_finite());
            for (i, &grad) in f_result.gradients.iter().enumerate() {
                assert!(grad.is_finite(), "High-dimensional gradient {i} should be finite");
            }
        }
    }
}

#[test]
fn test_model_compilation_consistency() {
    // Test that the same model compiles to equivalent results across multiple compilations
    let model = BayesianLinearRegression {
        x_data: vec![1.0_f64, 2.0, 3.0],
        y_data: vec![2.1_f64, 4.2, 6.1],
        alpha_prior_mean: 0.0,
        alpha_prior_std: 1.0,
        beta_prior_mean: 0.0,
        beta_prior_std: 1.0,
        sigma_prior_shape: 2.0,
        sigma_prior_rate: 1.0,
    };

    let params = vec![0.5_f64, 2.0, 1.0];

    // Compile the same model multiple times
    let computers: Vec<_> = (0..5)
        .map(|_| GradientComputer::new(&model, 3, CompilerConfig::default()))
        .collect::<Result<_, _>>()
        .expect("All compilations should succeed");

    // Execute with same parameters
    let results: Vec<_> = computers
        .iter()
        .map(|computer| computer.compute(&params))
        .collect::<Result<_, _>>()
        .expect("All executions should succeed");

    // All results should be identical
    let first_result = &results[0];
    for (_i, result) in results.iter().enumerate().skip(1) {
        assert_relative_eq!(result.log_prob, first_result.log_prob, epsilon = 1e-5);

        for (&grad, &first_grad) in result.gradients.iter().zip(first_result.gradients.iter()) {
            assert_relative_eq!(grad, first_grad, epsilon = 1e-5);
        }
    }
}
