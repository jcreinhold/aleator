//! Phase 5: Complete Autodiff Integration Tests
//!
//! These tests verify the complete end-to-end integration of the autodiff compiler:
//! - Complex models can be compiled successfully
//! - Gradients are computed correctly for MCMC algorithms
//! - Hamiltonian dynamics can be simulated
//! - Log probability and gradients match analytical solutions

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::many_single_char_names)]

use aleator_autodiff::JitCompiler;
use aleator_autodiff::api::TrackedValue;
use aleator_autodiff::infrastructure::config::CompilerConfig;
use aleator_autodiff::{
    GradientContext,
    api::distributions::{gamma, normal},
};
use aleator_core::{ContextError, Program};

/// Simple Gaussian model for testing analytical posteriors
#[derive(Clone)]
struct GaussianModel {
    prior_mean: f64,
    prior_std: f64,
    obs_std: f64,
    observation: f64,
}

impl Program<GradientContext> for GaussianModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        let mu = ctx.sample("mu", &normal(self.prior_mean, self.prior_std))?;
        ctx.observe("obs", &normal(mu, self.obs_std), self.observation)?;
        Ok(())
    }
}

#[test]
fn test_gaussian_posterior_gradient() {
    // Gaussian conjugate posterior - we know the exact gradient
    let prior_mean = 0.0f64;
    let prior_std = 1.0f64;
    let obs_std = 1.0f64;
    let observation = 2.0f64;

    let model = GaussianModel {
        prior_mean,
        prior_std,
        obs_std,
        observation,
    };

    // Record model
    let mut ctx = GradientContext::new_recording();

    // Run model with the new safe API
    let _ = ctx.record_program(|ctx| model.run(ctx)).unwrap();

    let graph = ctx.build_graph().unwrap();

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test gradient at different points
    for mu_val in &[0.0f64, 0.5, 1.0, 1.5, 2.0] {
        let params = vec![*mu_val];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let log_prob = result.log_prob;
        let gradients = result.gradients;

        // Analytical gradient: d/dmu log P(mu, obs) = -(mu - prior_mean)/prior_std^2 + (obs - mu)/obs_std^2
        let prior_variance = prior_std * prior_std;
        let obs_variance = obs_std * obs_std;
        let prior_term = -(mu_val - prior_mean) / prior_variance;
        let obs_term = (observation - mu_val) / obs_variance;
        let expected_grad = prior_term + obs_term;

        assert!(
            (gradients[0] - expected_grad).abs() < 1e-10,
            "Gradient mismatch at mu={}: got {}, expected {}",
            mu_val,
            gradients[0],
            expected_grad
        );

        // Verify log probability is finite
        assert!(log_prob.is_finite(), "Log prob should be finite at mu={mu_val}");
    }
}

#[test]
fn test_hamiltonian_dynamics_simulation() {
    // Test that we can simulate Hamiltonian dynamics using the gradients
    let model = GaussianModel {
        prior_mean: 0.0,
        prior_std: 1.0,
        obs_std: 1.0,
        observation: 1.0,
    };

    // Record and compile
    let mut ctx = GradientContext::new_recording();

    // Run model with the new safe API
    let _ = ctx.record_program(|ctx| model.run(ctx)).unwrap();

    let graph = ctx.build_graph().unwrap();
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Simulate one step of Hamiltonian dynamics
    let mut position = vec![0.0f64]; // Start at mu=0
    let mut momentum = [1.0f64]; // Initial momentum
    let step_size = 0.01f64;

    // Leapfrog integration step
    // 1. Half step for momentum
    let result = slice.execute(&compiled, &position).expect("Failed to execute");
    let gradients = result.gradients;
    momentum[0] += 0.5f64 * step_size * gradients[0];

    // 2. Full step for position
    position[0] += step_size * momentum[0];

    // 3. Half step for momentum
    let result = slice.execute(&compiled, &position).expect("Failed to execute");
    let gradients = result.gradients;
    momentum[0] += 0.5f64 * step_size * gradients[0];

    // Verify energy is approximately conserved
    let result = slice.execute(&compiled, &[0.0f64]).expect("Failed to execute");
    let initial_log_prob = result.log_prob;
    let result = slice.execute(&compiled, &position).expect("Failed to execute");
    let final_log_prob = result.log_prob;

    let initial_energy = (0.5f64 * 1.0).mul_add(1.0f64, -initial_log_prob); // -log_prob + kinetic
    let final_energy = (0.5f64 * momentum[0]).mul_add(momentum[0], -final_log_prob);

    // Energy should be approximately conserved (small error due to discretization)
    assert!(
        (initial_energy - final_energy).abs() < 0.1,
        "Energy not conserved: initial={}, final={}, diff={}",
        initial_energy,
        final_energy,
        (initial_energy - final_energy).abs()
    );
}

#[test]
fn test_hierarchical_model_compilation() {
    // Complex hierarchical model to test compilation
    #[derive(Clone)]
    struct HierarchicalModel {
        observations: Vec<f64>,
    }

    impl Program<GradientContext> for HierarchicalModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            // Hyperprior on group mean
            let group_mean = ctx.sample("group_mean", &normal(0.0, 10.0))?;

            // Hyperprior on group precision
            let group_tau = ctx.sample("group_tau", &gamma(2.0, 2.0))?;
            let group_std = (TrackedValue::immediate(1.0) / group_tau).sqrt();

            // Individual effects
            for i in 0..self.observations.len() {
                let effect = ctx.sample(format!("effect_{i}"), &normal(group_mean, group_std))?;
                ctx.observe(format!("obs_{i}"), &normal(effect, 1.0), self.observations[i])?;
            }

            Ok(())
        }
    }

    let observations = vec![1.2f64, 0.8, 1.5, 0.9, 1.1];
    let model = HierarchicalModel {
        observations: observations.clone(),
    };

    // Record
    let mut ctx = GradientContext::new_recording();

    // Run model with the new safe API
    let _ = ctx.record_program(|ctx| model.run(ctx)).unwrap();

    let graph = ctx.build_graph().unwrap();

    // Graph should have correct number of parameters
    let num_params = 2 + observations.len(); // group_mean, group_tau, + individual effects
    assert_eq!(graph.num_parameters, num_params, "Should have {num_params} parameters");

    // Compile
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test with reasonable parameter values
    let mut params = vec![0.0f64; num_params];
    params[0] = 1.0f64; // group_mean near empirical mean
    params[1] = 0.0f64; // group_tau (unconstrained, will be exp-transformed)

    let result = slice.execute(&compiled, &params).expect("Failed to execute");
    let log_prob = result.log_prob;
    let gradients = result.gradients;

    // Should compute valid log prob and gradients
    assert!(log_prob.is_finite(), "Log prob should be finite");
    assert!(log_prob < 0.0, "Log prob should be negative");

    for (i, &grad) in gradients.iter().enumerate() {
        assert!(grad.is_finite(), "Gradient {i} should be finite");
    }
}

#[test]
fn test_linear_regression_model() {
    // Linear regression for testing multiparameter models
    #[derive(Clone)]
    struct LinearRegression {
        x_values: Vec<f64>,
        y_values: Vec<f64>,
    }

    impl Program<GradientContext> for LinearRegression {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            let intercept = ctx.sample("intercept", &normal(0.0, 10.0))?;
            let slope = ctx.sample("slope", &normal(0.0, 10.0))?;
            let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

            for (i, (&x, &y)) in self.x_values.iter().zip(&self.y_values).enumerate() {
                let mean = intercept + slope * TrackedValue::immediate(x);
                ctx.observe(format!("obs_{i}"), &normal(mean, sigma), y)?;
            }

            Ok(())
        }
    }

    // Data: y = 2 + 3*x + noise
    let x_values = vec![0.0f64, 1.0, 2.0, 3.0, 4.0];
    let y_values = vec![2.1f64, 5.2, 7.9, 11.1, 13.8];

    let model = LinearRegression { x_values, y_values };

    // Record and compile
    let mut ctx = GradientContext::new_recording();

    // Run model with the new safe API
    let _ = ctx.record_program(|ctx| model.run(ctx)).unwrap();

    let graph = ctx.build_graph().unwrap();
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test at true parameters
    let params = vec![2.0f64, 3.0, 0.0]; // intercept=2, slope=3, sigma=exp(0)=1
    let result = slice.execute(&compiled, &params).expect("Failed to execute");
    let log_prob = result.log_prob;
    let gradients = result.gradients;

    // Near true parameters, gradients should be small
    assert!(
        gradients[0].abs() < 1.0,
        "Intercept gradient should be small near truth"
    );
    assert!(gradients[1].abs() < 1.0, "Slope gradient should be small near truth");

    // Log prob should be reasonable
    assert!(
        log_prob.is_finite() && log_prob < 0.0,
        "Log prob should be finite and negative"
    );
}

#[test]
fn test_model_with_transformations() {
    // Test various mathematical transformations
    #[derive(Clone)]
    struct TransformedModel;

    impl Program<GradientContext> for TransformedModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            // Parameters with different transforms
            let a = ctx.sample("a", &normal(0.0, 1.0))?;
            let b = ctx.sample("b", &gamma(2.0, 2.0))?; // Positive constraint

            // Various transformations
            let c = a.exp();
            let d = b.ln();
            let e = (a * b).sqrt();
            let f = a.sin() + b.cos();

            // Observe transformed values
            ctx.observe("obs1", &normal(c, 1.0), 1.0)?;
            ctx.observe("obs2", &normal(d, 1.0), 0.0)?;
            ctx.observe("obs3", &normal(e, 1.0), 0.5)?;
            ctx.observe("obs4", &normal(f, 1.0), 0.0)?;

            Ok(())
        }
    }

    let model = TransformedModel;

    // Record and compile
    let mut ctx = GradientContext::new_recording();

    // Run model with the new safe API
    let _ = ctx.record_program(|ctx| model.run(ctx)).unwrap();

    let graph = ctx.build_graph().unwrap();
    let mut compiler = JitCompiler::with_config(CompilerConfig::debug());
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Test gradient computation
    let params = vec![1.0f64, 0.0]; // a=0, b=exp(0)=1
    let result = slice.execute(&compiled, &params).expect("Failed to execute");
    let log_prob = result.log_prob;
    let gradients = result.gradients;

    // Verify all values are finite
    assert!(log_prob.is_finite(), "Log prob should be finite");
    assert!(gradients[0].is_finite(), "Gradient for a should be finite");
    assert!(gradients[1].is_finite(), "Gradient for b should be finite");
}

#[test]
fn test_gradient_accumulation_correctness() {
    // Test that gradients accumulate correctly for repeated parameters
    #[derive(Clone)]
    struct RepeatedParamModel;

    impl Program<GradientContext> for RepeatedParamModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;

            // Use x multiple times
            let y1 = x * TrackedValue::immediate(2.0);
            let y2 = x + TrackedValue::immediate(3.0);
            let y3 = x.exp();

            // Multiple observations involving x
            ctx.observe("obs1", &normal(y1, 1.0), 4.0)?;
            ctx.observe("obs2", &normal(y2, 1.0), 3.5)?;
            ctx.observe("obs3", &normal(y3, 1.0), 1.0)?;

            Ok(())
        }
    }

    let model = RepeatedParamModel;

    // Record and compile
    let mut ctx = GradientContext::new_recording();

    // Run model with the new safe API
    let _ = ctx.record_program(|ctx| model.run(ctx)).unwrap();

    let graph = ctx.build_graph().unwrap();
    let mut compiler = JitCompiler::new();
    let compiled = compiler.compile_graph(&graph).unwrap();

    // Compute gradient numerically for comparison
    let x_val = 0.5f64;
    let eps = 1e-7f64;

    let result_plus = slice.execute(&compiled, &[x_val + eps]).expect("Failed to execute");
    let log_prob_plus = result_plus.log_prob;
    let result_minus = slice.execute(&compiled, &[x_val - eps]).expect("Failed to execute");
    let log_prob_minus = result_minus.log_prob;
    let numerical_grad = (log_prob_plus - log_prob_minus) / (2.0f64 * eps);

    // Compute analytical gradient
    let result = slice.execute(&compiled, &[x_val]).expect("Failed to execute");
    let gradients = result.gradients;

    // Should match within numerical precision
    assert!(
        (gradients[0] - numerical_grad).abs() < 1e-5,
        "Gradient mismatch: analytical={}, numerical={}",
        gradients[0],
        numerical_grad
    );
}
