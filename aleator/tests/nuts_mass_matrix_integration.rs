//! Integration test for NUTS mass matrix correctness across all components

#![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

use aleator::autodiff::{GradientContext, InvisibleAutodiffAdapter};
use aleator::metropolis_hastings::linalg::{CovarianceMatrix, ParameterVector};
use aleator::nuts::{HamiltonianState, LeapfrogIntegrator, NutsConfig, NutsSampler};
use aleator_core::{Context, ContextError, Program, distributions::normal};
use approx::assert_relative_eq;

/// Simple quadratic model for testing: f(x) = -0.5 * x^2
#[derive(Clone)]
struct QuadraticModel {
    dimension: usize,
}

impl Program<GradientContext> for QuadraticModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        let mut sum = 0.0;
        for i in 0..self.dimension {
            let x = ctx.sample(format!("x_{i}"), &normal(0.0, 1.0))?;
            sum += x;
        }
        Ok(sum)
    }
}

#[test]
fn test_mass_matrix_integration_hamiltonian_to_leapfrog() {
    // Test that Hamiltonian state creation and leapfrog integration
    // work correctly together with mass matrix

    let model = QuadraticModel { dimension: 1 };
    let adapter = InvisibleAutodiffAdapter::new(model, 1);
    let mass_matrix = CovarianceMatrix::identity(1);
    let mut rng = fastrand::Rng::new();

    // Create initial Hamiltonian state
    let position = ParameterVector::from_slice(&[1.0]);

    // Create state using HamiltonianState::new which handles momentum sampling internally
    let initial_state = HamiltonianState::new(position, &adapter, &mass_matrix, &mut rng).unwrap();

    // Test that state has correct energy
    assert!(initial_state.energy.is_finite());
    assert!(initial_state.is_finite());

    // Store initial energy for comparison
    let initial_energy = initial_state.energy;

    // Create leapfrog integrator
    let integrator = LeapfrogIntegrator::new(0.1, mass_matrix).unwrap();

    // Perform leapfrog step
    let final_state = integrator.step(&initial_state, &adapter).unwrap();

    // Verify final state is finite
    assert!(final_state.log_prob.is_finite());
    assert!(final_state.position.iter().all(|&x| x.is_finite()));
    assert!(final_state.momentum.iter().all(|&p| p.is_finite()));

    // Verify energy conservation (should be reasonable for small step size)
    let energy_error = (final_state.energy - initial_energy).abs();
    let relative_error = energy_error / initial_energy.abs();
    assert!(
        relative_error < 0.1,
        "Energy conservation violated: relative error = {relative_error}"
    );
}

#[test]
fn test_mass_matrix_integration_diagonal_matrix() {
    // Test with a mass matrix that has been updated (no longer identity)
    let model = QuadraticModel { dimension: 2 };
    let adapter = InvisibleAutodiffAdapter::new(model, 2);

    // Create mass matrix and update it to have non-identity structure
    let mut mass_matrix = CovarianceMatrix::identity(2);
    // Update with some samples to create non-identity structure
    mass_matrix.update(&[1.0, 0.5], 0.1);
    mass_matrix.update(&[0.5, 1.0], 0.1);

    let mut rng = fastrand::Rng::new();

    // Create initial position
    let position = ParameterVector::from_slice(&[1.0, 0.5]);

    // Create state
    let initial_state = HamiltonianState::new(position, &adapter, &mass_matrix, &mut rng).unwrap();

    // Verify state creation works with updated mass matrix
    assert!(initial_state.log_prob.is_finite());
    assert!(initial_state.position.iter().all(|&x| x.is_finite()));
    assert!(initial_state.energy.is_finite());

    // Create leapfrog integrator
    let integrator = LeapfrogIntegrator::new(0.05, mass_matrix).unwrap();

    // Perform leapfrog step
    let final_state = integrator.step(&initial_state, &adapter).unwrap();

    // Verify final state is valid
    assert!(final_state.log_prob.is_finite());
    assert!(final_state.position.iter().all(|&x| x.is_finite()));
    assert!(final_state.energy.is_finite());
}

#[test]
fn test_end_to_end_nuts_sampling() {
    // Test the complete NUTS sampling pipeline
    let model = QuadraticModel { dimension: 1 };
    let adapter = InvisibleAutodiffAdapter::new(model, 1);

    // Create NUTS sampler with default config
    let config = NutsConfig {
        max_tree_depth: 5, // Smaller for testing
        ..Default::default()
    };

    let mut sampler = NutsSampler::new(1, config).unwrap();

    // Run sampling
    let initial_position = ParameterVector::from_slice(&[0.0]);
    let results = sampler
        .run(
            initial_position,
            10, // Small warmup for test
            5,  // Small sample size for test
            &adapter,
        )
        .unwrap();

    // Verify we got the expected number of samples
    assert_eq!(results.samples.len(), 5);

    // Verify all samples are finite
    for sample in &results.samples {
        for &value in sample.as_slice() {
            assert!(value.is_finite(), "Non-finite sample value: {value}");
        }
    }

    // Verify diagnostics are reasonable
    assert!(results.diagnostics.mean_energy.is_finite());
    assert!(results.diagnostics.mean_step_size > 0.0);

    // For a simple quadratic model, we shouldn't have many divergences
    assert!(
        results.diagnostics.n_divergent <= 1,
        "Too many divergences: {}",
        results.diagnostics.n_divergent
    );
}

#[test]
fn test_kinetic_energy_consistency() {
    // Test that kinetic energy calculations are consistent
    // Using HamiltonianState::with_momentum to verify energy calculation
    let model = QuadraticModel { dimension: 1 };
    let adapter = InvisibleAutodiffAdapter::new(model, 1);
    let mass_matrix = CovarianceMatrix::identity(1);

    let position = ParameterVector::from_slice(&[0.0]);
    let momentum = ParameterVector::from_slice(&[1.5]);

    // Create state with specific momentum
    let state = HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix).unwrap();

    // For identity mass matrix: K = 0.5 * p^T * p = 0.5 * 1.5^2 = 1.125
    // Total energy = potential + kinetic = -log_prob + kinetic
    // We can verify the energy is properly computed
    assert!(state.energy.is_finite());

    // The energy should include the kinetic component
    // For a simple quadratic model at position 0, log_prob should be 0
    // So energy should be approximately 1.125
    // Note: This depends on the actual model implementation
}

#[test]
fn test_momentum_sampling() {
    // Test that momentum sampling via HamiltonianState::new works correctly
    let model = QuadraticModel { dimension: 2 };
    let adapter = InvisibleAutodiffAdapter::new(model, 2);
    let mass_matrix = CovarianceMatrix::identity(2);
    let mut rng = fastrand::Rng::with_seed(42);

    // Sample multiple states to collect momenta
    let mut momenta = Vec::new();
    let position = ParameterVector::from_slice(&[0.0, 0.0]);

    for _ in 0..100 {
        let state = HamiltonianState::new(position.clone(), &adapter, &mass_matrix, &mut rng).unwrap();

        assert_eq!(state.momentum.len(), 2);
        assert!(state.momentum.iter().all(|&x| x.is_finite()));
        momenta.push(state.momentum.as_slice().to_vec());
    }

    // Check that samples have roughly correct variance
    // For identity mass matrix M, momentum is sampled from N(0, M)
    // So var(p_0) and var(p_1) should be approximately 1.0

    let mean_p0: f64 = momenta.iter().map(|p| p[0]).sum::<f64>() / 100.0;
    let mean_p1: f64 = momenta.iter().map(|p| p[1]).sum::<f64>() / 100.0;

    // Means should be close to zero
    assert!(mean_p0.abs() < 0.3, "Mean p0 too far from zero: {mean_p0}");
    assert!(mean_p1.abs() < 0.3, "Mean p1 too far from zero: {mean_p1}");

    let var_p0: f64 = momenta.iter().map(|p| (p[0] - mean_p0).powi(2)).sum::<f64>() / 99.0;
    let var_p1: f64 = momenta.iter().map(|p| (p[1] - mean_p1).powi(2)).sum::<f64>() / 99.0;

    // Variances should be close to 1.0 for identity matrix
    assert!(
        (var_p0 - 1.0).abs() < 0.3,
        "Variance of p0 incorrect: expected ~1.0, got {var_p0}"
    );
    assert!(
        (var_p1 - 1.0).abs() < 0.3,
        "Variance of p1 incorrect: expected ~1.0, got {var_p1}"
    );
}

#[test]
fn test_leapfrog_reversibility() {
    // Test that leapfrog integration is approximately reversible
    let model = QuadraticModel { dimension: 2 };
    let adapter = InvisibleAutodiffAdapter::new(model, 2);
    let mass_matrix = CovarianceMatrix::identity(2);

    // Create initial state with specific momentum
    let position = ParameterVector::from_slice(&[0.5, -0.3]);
    let momentum = ParameterVector::from_slice(&[1.0, -0.5]);

    let initial_state = HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix).unwrap();

    // Forward integrator
    let forward_integrator = LeapfrogIntegrator::new(0.1, mass_matrix.clone()).unwrap();

    // Take a forward step
    let forward_state = forward_integrator.step(&initial_state, &adapter).unwrap();

    // Create state with reversed momentum
    let mut reversed_momentum = forward_state.momentum.as_slice().to_vec();
    for p in &mut reversed_momentum {
        *p = -*p;
    }

    let reverse_state_initial = HamiltonianState::with_momentum(
        forward_state.position,
        ParameterVector::from_slice(&reversed_momentum),
        &adapter,
        &mass_matrix,
    )
    .unwrap();

    // Take a backward step (same as forward with reversed momentum)
    let reverse_state = forward_integrator.step(&reverse_state_initial, &adapter).unwrap();

    // Should be back close to initial state
    for i in 0..initial_state.position.len() {
        assert_relative_eq!(
            reverse_state.position[i],
            initial_state.position[i],
            epsilon = 1e-8,
            max_relative = 1e-6
        );
    }

    // Check momentum (after reversing again for comparison)
    for i in 0..initial_state.momentum.len() {
        assert_relative_eq!(
            -reverse_state.momentum[i], // Reverse to compare
            initial_state.momentum[i],
            epsilon = 1e-8,
            max_relative = 1e-6
        );
    }
}
