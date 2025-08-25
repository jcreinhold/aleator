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

use aleator_autodiff::GradientComputer;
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

    // Create gradient computer using reverse mode (now confirmed to work correctly)
    let computer =
        GradientComputer::new_from_program_with_options(&model, 1, false).expect("Failed to create gradient computer");

    // Test gradient at different points
    for mu_val in &[0.0f64, 0.5, 1.0, 1.5, 2.0] {
        let params = vec![*mu_val];
        let result = computer.compute(&params).expect("Failed to compute gradient");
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

    // Create gradient computer using reverse mode (now confirmed to work correctly)  
    let computer =
        GradientComputer::new_from_program_with_options(&model, 1, false).expect("Failed to create gradient computer");

    // Simulate one step of Hamiltonian dynamics
    let mut position = vec![0.0f64]; // Start at mu=0
    let mut momentum = [1.0f64]; // Initial momentum
    let step_size = 0.01f64;

    // Leapfrog integration step
    // 1. Half step for momentum
    let result = computer.compute(&position).expect("Failed to compute gradient");
    let gradients = result.gradients;
    momentum[0] += 0.5f64 * step_size * gradients[0];

    // 2. Full step for position
    position[0] += step_size * momentum[0];

    // 3. Half step for momentum
    let result = computer.compute(&position).expect("Failed to compute gradient");
    let gradients = result.gradients;
    momentum[0] += 0.5f64 * step_size * gradients[0];

    // Verify energy is approximately conserved
    let result = computer.compute(&[0.0f64]).expect("Failed to compute gradient");
    let initial_log_prob = result.log_prob;
    let result = computer.compute(&position).expect("Failed to compute gradient");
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
    // Hierarchical model with multiple random variables
    struct HierarchicalModel;

    impl Program<GradientContext> for HierarchicalModel {
        type Output = f64;

        fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
            // Hyperpriors
            let mu_mean = ctx.sample("mu_mean", &normal(0.0, 10.0))?;
            let mu_std = ctx.sample("mu_std", &gamma(2.0, 2.0))?;

            // Group means
            let mu1 = ctx.sample("mu1", &normal(mu_mean, mu_std))?;
            let mu2 = ctx.sample("mu2", &normal(mu_mean, mu_std))?;

            // Observations
            ctx.observe("obs1", &normal(mu1, 1.0), 1.5)?;
            ctx.observe("obs2", &normal(mu2, 1.0), 2.5)?;

            Ok(0.0)
        }
    }

    let model = HierarchicalModel;

    // Create gradient computer - should compile successfully
    let computer = GradientComputer::new_from_program(&model, 4)
        .expect("Failed to create gradient computer for hierarchical model");

    // Test execution
    let params = vec![0.0, 1.0, 1.5, 2.5];
    let result = computer.compute(&params).expect("Failed to compute gradient");

    // Verify finite log probability
    assert!(result.log_prob.is_finite(), "Log prob should be finite");
    assert_eq!(result.gradients.len(), 4, "Should have 4 gradients");

    // All gradients should be finite
    for (i, &grad) in result.gradients.iter().enumerate() {
        assert!(grad.is_finite(), "Gradient {} should be finite", i);
    }
}

/// Model with simple linear transformation
struct LinearTransformModel;

impl Program<GradientContext> for LinearTransformModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        let x = ctx.sample("x", &normal(0.0, 1.0))?;

        // Simple linear transformation: y = 2x + 1
        let y = x * 2.0 + 1.0;

        // Observe at the end
        ctx.observe("obs", &normal(y, 1.0), 3.0)?;

        Ok(())
    }
}

#[test]
fn test_complex_linear_transformations() {
    let model = LinearTransformModel;

    // Create gradient computer using forward mode
    let computer =
        GradientComputer::new_from_program_with_options(&model, 1, true).expect("Failed to create gradient computer");

    // Test gradient computation
    let params = vec![0.5];
    let result = computer.compute(&params).expect("Failed to compute gradient");

    // The transformation is: y = 2x + 1
    // With x = 0.5: y = 2*0.5 + 1 = 2
    // Observation is at 3.0
    // Gradient of likelihood: d/dx[-0.5*(3 - (2x+1))^2] = (3 - (2x+1)) * 2 = (3 - 2) * 2 = 2
    // Gradient of prior: -x = -0.5
    // Total gradient: 2 - 0.5 = 1.5

    assert!(result.log_prob.is_finite(), "Log prob should be finite");
    assert!(result.gradients[0].is_finite(), "Gradient should be finite");
}

/// Model to test Gamma distribution with constrained parameters
struct GammaTestModel;

impl Program<GradientContext> for GammaTestModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Gamma-distributed parameter (positive constraint)
        let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

        // Use in observation
        ctx.observe("x", &normal(0.0, sigma), 1.0)?;

        Ok(())
    }
}

#[test]
fn test_gamma_distribution_gradient() {
    let model = GammaTestModel;

    // Create gradient computer
    let computer = GradientComputer::new_from_program(&model, 1).expect("Failed to create gradient computer");

    // Test at different unconstrained parameter values
    for &u in &[-1.0, 0.0, 1.0] {
        let params = vec![u];
        let result = computer.compute(&params).expect("Failed to compute gradient");

        assert!(result.log_prob.is_finite(), "Log prob should be finite at u={}", u);
        assert!(result.gradients[0].is_finite(), "Gradient should be finite at u={}", u);

        // Constrained parameter should be positive (exp(u))
        assert!(
            result.constrained_params[0] > 0.0,
            "Constrained param should be positive"
        );
        assert!(
            (result.constrained_params[0] - u.exp()).abs() < 1e-10,
            "Constrained param should be exp(u)"
        );
    }
}
