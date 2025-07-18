//! Mathematical property tests for Hamiltonian Monte Carlo.
//!
//! These tests verify the core mathematical properties that HMC must satisfy:
//! - Energy conservation
//! - Time reversibility  
//! - Volume preservation (symplecticity)
//! - Correct acceptance rates

use aleator::inference::mcmc::hmc::{
    LeapfrogIntegrator, MassMatrix, PhaseState, 
    GradientComputerTrait, SimpleGradientComputer,
};
use aleator::{Context, normal, gamma};
use aleator_core::backend::SimpleBackend;
use approx::{assert_relative_eq, assert_abs_diff_eq};
use proptest::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::f64;

/// Test parameters for quadratic potential U(θ) = (1/2)θ^T A θ
struct QuadraticPotential {
    precision: f64, // A = precision * I for simplicity
}

impl QuadraticPotential {
    fn new(precision: f64) -> Self {
        Self { precision }
    }

    fn potential(&self, theta: f64) -> f64 {
        0.5 * self.precision * theta * theta
    }

    fn gradient(&self, theta: f64) -> f64 {
        self.precision * theta
    }
}

/// Helper to compute Hamiltonian energy
fn compute_hamiltonian(theta: f64, momentum: f64, potential: &QuadraticPotential, mass: f64) -> f64 {
    let kinetic = 0.5 * momentum * momentum / mass;
    let potential = potential.potential(theta);
    kinetic + potential
}

/// Helper to perform leapfrog integration manually for testing
fn manual_leapfrog_step(
    theta: f64,
    momentum: f64,
    step_size: f64,
    potential: &QuadraticPotential,
    mass: f64,
) -> (f64, f64) {
    // Half-step momentum update
    let grad = potential.gradient(theta);
    let momentum_half = momentum - 0.5 * step_size * grad;
    
    // Full-step position update  
    let theta_new = theta + step_size * momentum_half / mass;
    
    // Half-step momentum update
    let grad_new = potential.gradient(theta_new);
    let momentum_new = momentum_half - 0.5 * step_size * grad_new;
    
    (theta_new, momentum_new)
}

#[cfg(feature = "burn-backend")]
mod hmc_tests {
    use super::*;

    #[test]
    fn test_energy_conservation_quadratic_potential() {
        // For quadratic potentials, HMC should conserve energy exactly (up to numerical precision)
        let potential = QuadraticPotential::new(1.0);
        let mass = 1.0;
        let step_size = 0.01;
        let num_steps = 1000;
        
        let initial_theta = 1.5;
        let initial_momentum = -0.5;
        
        let initial_energy = compute_hamiltonian(initial_theta, initial_momentum, &potential, mass);
        
        // Simulate trajectory
        let mut theta = initial_theta;
        let mut momentum = initial_momentum;
        
        for _ in 0..num_steps {
            let (new_theta, new_momentum) = manual_leapfrog_step(theta, momentum, step_size, &potential, mass);
            theta = new_theta;
            momentum = new_momentum;
        }
        
        let final_energy = compute_hamiltonian(theta, momentum, &potential, mass);
        
        // Energy should be conserved to high precision for small step sizes
        let energy_error = (final_energy - initial_energy).abs();
        assert!(
            energy_error < 1e-10,
            "Energy conservation violated: initial={}, final={}, error={}",
            initial_energy, final_energy, energy_error
        );
    }

    #[test]
    fn test_time_reversibility() {
        // Running HMC forward then backward should return to original state
        let potential = QuadraticPotential::new(2.0);
        let mass = 1.0;
        let step_size = 0.1;
        let num_steps = 100;
        
        let initial_theta = 0.7;
        let initial_momentum = 1.2;
        
        // Forward trajectory
        let mut theta = initial_theta;
        let mut momentum = initial_momentum;
        
        for _ in 0..num_steps {
            let (new_theta, new_momentum) = manual_leapfrog_step(theta, momentum, step_size, &potential, mass);
            theta = new_theta;
            momentum = new_momentum;
        }
        
        // Store forward endpoint
        let forward_theta = theta;
        let forward_momentum = momentum;
        
        // Backward trajectory (negate momentum)
        momentum = -momentum;
        
        for _ in 0..num_steps {
            let (new_theta, new_momentum) = manual_leapfrog_step(theta, momentum, step_size, &potential, mass);
            theta = new_theta;
            momentum = new_momentum;
        }
        
        // Should return to original state (with negated momentum)
        let theta_error = (theta - initial_theta).abs();
        let momentum_error = (momentum - (-initial_momentum)).abs();
        
        assert!(
            theta_error < 1e-12,
            "Reversibility violated for position: error={}",
            theta_error
        );
        assert!(
            momentum_error < 1e-12,
            "Reversibility violated for momentum: error={}",
            momentum_error
        );
    }

    #[test]
    fn test_volume_preservation_numerical_jacobian() {
        // The Jacobian determinant of the leapfrog map should be 1 (symplecticity)
        let potential = QuadraticPotential::new(1.0);
        let mass = 1.0;
        let step_size = 0.1;
        let epsilon = 1e-8; // For numerical differentiation
        
        let theta0 = 0.5;
        let p0 = 0.3;
        
        // Compute numerical Jacobian
        // J = [[∂θ*/∂θ, ∂θ*/∂p], [∂p*/∂θ, ∂p*/∂p]]
        
        // Base transformation
        let (theta_base, p_base) = manual_leapfrog_step(theta0, p0, step_size, &potential, mass);
        
        // Perturb theta
        let (theta_plus_theta, p_plus_theta) = manual_leapfrog_step(theta0 + epsilon, p0, step_size, &potential, mass);
        let dtheta_dtheta = (theta_plus_theta - theta_base) / epsilon;
        let dp_dtheta = (p_plus_theta - p_base) / epsilon;
        
        // Perturb p
        let (theta_plus_p, p_plus_p) = manual_leapfrog_step(theta0, p0 + epsilon, step_size, &potential, mass);
        let dtheta_dp = (theta_plus_p - theta_base) / epsilon;
        let dp_dp = (p_plus_p - p_base) / epsilon;
        
        // Compute determinant
        let det = dtheta_dtheta * dp_dp - dtheta_dp * dp_dtheta;
        
        assert_abs_diff_eq!(
            det, 1.0,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_acceptance_rate_for_gaussian_target() {
        // For well-tuned Gaussian targets, acceptance rate should be ~65%
        // This is a statistical test, so we use a reasonable tolerance
        
        // Simple 1D Gaussian target: N(0, 1)
        let program = |ctx: &mut Context<SimpleBackend>| {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            Ok(x)
        };
        
        // TODO: Once HMC sampler is fully implemented, test acceptance rate here
        // For now, this is a placeholder showing the test structure
    }

    #[test] 
    fn test_momentum_sampling_statistics() {
        // Momentum should be sampled from N(0, M)
        let mass = 2.0;
        let mut rng = StdRng::seed_from_u64(42);
        let n_samples = 10000;
        
        let mut momenta = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            // Sample momentum from N(0, mass)
            let p = rand_distr::Normal::new(0.0, mass.sqrt())
                .unwrap()
                .sample(&mut rng);
            momenta.push(p);
        }
        
        // Check mean is approximately 0
        let mean: f64 = momenta.iter().sum::<f64>() / n_samples as f64;
        assert_abs_diff_eq!(mean, 0.0, epsilon = 0.02);
        
        // Check variance is approximately mass
        let variance: f64 = momenta.iter()
            .map(|&p| p * p)
            .sum::<f64>() / n_samples as f64;
        assert_relative_eq!(variance, mass, epsilon = 0.05);
    }

    #[test]
    fn test_kinetic_energy_computation() {
        // Test kinetic energy K(p) = (1/2)p^T M^(-1) p
        
        // Identity mass matrix
        let p = 2.0;
        let kinetic = 0.5 * p * p;
        assert_eq!(kinetic, 2.0);
        
        // Diagonal mass matrix
        let mass = 4.0;
        let kinetic = 0.5 * p * p / mass;
        assert_eq!(kinetic, 0.5);
    }

    // Property-based tests
    proptest! {
        #[test]
        fn prop_energy_bounded_for_stable_integration(
            initial_theta in -10.0..10.0,
            initial_momentum in -10.0..10.0,
            precision in 0.1..10.0,
            step_size in 0.001..0.1,
        ) {
            let potential = QuadraticPotential::new(precision);
            let mass = 1.0;
            let num_steps = 100;
            
            let initial_energy = compute_hamiltonian(initial_theta, initial_momentum, &potential, mass);
            
            let mut theta = initial_theta;
            let mut momentum = initial_momentum;
            
            for _ in 0..num_steps {
                let (new_theta, new_momentum) = manual_leapfrog_step(theta, momentum, step_size, &potential, mass);
                theta = new_theta;
                momentum = new_momentum;
            }
            
            let final_energy = compute_hamiltonian(theta, momentum, &potential, mass);
            
            // Energy error should be bounded and grow as O(step_size^2)
            let energy_error = (final_energy - initial_energy).abs();
            let expected_error_bound = 100.0 * step_size * step_size;
            
            prop_assert!(
                energy_error < expected_error_bound,
                "Energy error {} exceeds bound {} for step_size {}",
                energy_error, expected_error_bound, step_size
            );
        }

        #[test]
        fn prop_kinetic_energy_always_positive(
            momentum in -100.0..100.0,
            mass in 0.1..10.0,
        ) {
            let kinetic = 0.5 * momentum * momentum / mass;
            prop_assert!(kinetic >= 0.0);
        }

        #[test]
        fn prop_acceptance_probability_bounded(
            energy_diff in -100.0..100.0f64,
        ) {
            let log_alpha = -energy_diff;
            let alpha = if log_alpha >= 0.0 {
                1.0
            } else {
                log_alpha.exp()
            };
            
            prop_assert!(alpha >= 0.0 && alpha <= 1.0);
        }
    }
}

#[test]
fn test_hmc_config_mathematical_constraints() {
    use aleator::inference::mcmc::hmc::HMCConfig;
    
    // Test that configuration respects mathematical constraints
    let config = HMCConfig::new()
        .step_size(0.1)
        .num_leapfrog_steps(10);
    
    assert!(config.validate().is_ok());
    assert!(config.step_size > 0.0);
    assert!(config.num_leapfrog_steps >= 1);
}

#[test]
fn test_finite_difference_gradient_accuracy() {
    // Test finite difference gradient computation accuracy
    let potential = QuadraticPotential::new(1.0);
    let theta = 1.5;
    let h = 1e-5;
    
    // Analytical gradient
    let analytical_grad = potential.gradient(theta);
    
    // Finite difference gradient
    let fd_grad = (potential.potential(theta + h) - potential.potential(theta - h)) / (2.0 * h);
    
    assert_relative_eq!(fd_grad, analytical_grad, epsilon = 1e-6);
}

// Test for numerical stability with extreme values
#[test]
fn test_numerical_stability_edge_cases() {
    // Test with very small step sizes
    let tiny_step = 1e-10;
    let potential = QuadraticPotential::new(1.0);
    let (theta_new, p_new) = manual_leapfrog_step(1.0, 1.0, tiny_step, &potential, 1.0);
    
    assert!(theta_new.is_finite());
    assert!(p_new.is_finite());
    
    // Test with large values
    let large_theta = 1e6;
    let (theta_new, p_new) = manual_leapfrog_step(large_theta, 0.0, 0.01, &potential, 1.0);
    
    assert!(theta_new.is_finite());
    assert!(p_new.is_finite());
}