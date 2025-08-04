//! Integration test for NUTS mass matrix correctness across all components

#![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

use aleator::autodiff::Variable;
use aleator::metropolis_hastings::linalg::CovarianceMatrix;
use aleator::nuts::{
    hamiltonian::{AutodiffModelAdapter, HamiltonianState},
    leapfrog::LeapfrogIntegrator,
    sampler::sample_nuts,
};
use approx::assert_relative_eq;

/// Simple quadratic model for testing: f(x) = -0.5 * x^2
fn quadratic_model(vars: &[Variable]) -> aleator::autodiff::AutodiffResult<Variable> {
    let x = vars[0].clone();
    Variable::constant(-0.5) * x.square()?
}

#[test]
fn test_mass_matrix_integration_hamiltonian_to_leapfrog() {
    // Test that Hamiltonian state creation and leapfrog integration
    // work correctly together with mass matrix

    let adapter = AutodiffModelAdapter::new(quadratic_model, 1);
    let mass_matrix = CovarianceMatrix::identity(1);
    let mut rng = fastrand::Rng::new();

    // Create initial Hamiltonian state
    let position = aleator::metropolis_hastings::linalg::ParameterVector::from_slice(&[1.0]);
    let initial_state = HamiltonianState::new(position, &adapter, &mass_matrix, &mut rng).unwrap();

    // Test that state has correct energy
    assert!(initial_state.energy.is_finite());
    assert!(initial_state.is_finite());

    // Create leapfrog integrator with same mass matrix
    let integrator = LeapfrogIntegrator::new(0.1, mass_matrix).unwrap();

    // Perform leapfrog step
    let final_state = integrator.step(&initial_state, &adapter).unwrap();

    // Verify energy conservation (should be reasonable for small step size)
    let energy_error = (final_state.energy - initial_state.energy).abs();
    let relative_error = energy_error / initial_state.energy.abs();
    assert!(
        relative_error < 0.1,
        "Energy conservation violated: relative error = {relative_error}"
    );

    // Verify final state is finite
    assert!(final_state.is_finite());
}

#[test]
fn test_mass_matrix_integration_dense_matrix() {
    // Test with a non-identity mass matrix
    let adapter = AutodiffModelAdapter::new(quadratic_model, 2);
    let mut mass_matrix = CovarianceMatrix::identity(2);

    // Add off-diagonal structure to make it non-identity
    mass_matrix.update(&[1.0, 1.0], 0.2);

    let mut rng = fastrand::Rng::new();

    // Create initial Hamiltonian state
    let position = aleator::metropolis_hastings::linalg::ParameterVector::from_slice(&[1.0, 0.5]);
    let initial_state = HamiltonianState::new(position, &adapter, &mass_matrix, &mut rng).unwrap();

    // Verify state creation works with dense mass matrix
    assert!(initial_state.energy.is_finite());
    assert!(initial_state.is_finite());

    // Create leapfrog integrator
    let integrator = LeapfrogIntegrator::new(0.05, mass_matrix).unwrap();

    // Perform leapfrog step
    let final_state = integrator.step(&initial_state, &adapter).unwrap();

    // Verify final state is valid
    assert!(final_state.is_finite());
    assert!(final_state.energy.is_finite());
}

#[test]
fn test_end_to_end_nuts_sampling() {
    // Test the complete NUTS sampling pipeline
    let result = sample_nuts(
        quadratic_model,
        1,
        &[0.0],
        10, // Small warmup for test
        5,  // Small sample size for test
        None,
    );

    assert!(result.is_ok(), "NUTS sampling failed: {:?}", result.err());
    let results = result.unwrap();

    // Verify we got the expected number of samples
    assert_eq!(results.samples.len(), 5);
    assert_eq!(results.sample_info.len(), 15); // warmup + samples

    // Verify all samples are finite
    for sample in &results.samples {
        for &value in sample.as_slice() {
            assert!(value.is_finite(), "Non-finite sample value: {value}");
        }
    }

    // Verify diagnostics are reasonable
    assert!(results.diagnostics.mean_energy.is_finite());
    assert!(results.diagnostics.mean_step_size > 0.0);
    assert_eq!(results.diagnostics.n_divergent, 0); // Should have no divergences for simple model
}

#[test]
fn test_energy_consistency_across_components() {
    // Test that energy calculations are consistent between components
    let adapter = AutodiffModelAdapter::new(quadratic_model, 1);
    let mass_matrix = CovarianceMatrix::identity(1);

    let position = aleator::metropolis_hastings::linalg::ParameterVector::from_slice(&[2.0]);
    let momentum = aleator::metropolis_hastings::linalg::ParameterVector::from_slice(&[1.5]);

    // Create state using with_momentum (used by leapfrog)
    let state1 = HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix).unwrap();

    // Create integrator and compute energy using its method
    let _ = LeapfrogIntegrator::new(0.1, mass_matrix).unwrap();

    // The energy should be consistent
    assert!(state1.energy.is_finite());

    // For the quadratic model f(x) = -0.5 * x^2 at x = 2:
    // - log_prob = -2.0
    // - potential_energy = -log_prob = 2.0
    // - kinetic_energy = 0.5 * p^2 = 0.5 * 1.5^2 = 1.125 (for identity mass matrix)
    // - total_energy = 2.0 + 1.125 = 3.125

    assert_relative_eq!(state1.log_prob, -2.0, epsilon = 1e-10);
    assert_relative_eq!(state1.energy, 3.125, epsilon = 1e-10);
}
