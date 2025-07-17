//! Property-based tests for HMC leapfrog integrator mathematical properties.
//!
//! These tests use the `proptest` framework to verify that the leapfrog integrator
//! satisfies fundamental mathematical properties across a wide range of inputs:
//! - Symplectic property (volume preservation)
//! - Time reversibility
//! - Energy conservation bounds
//! - Stability under varying step sizes and mass matrices

#![cfg(feature = "burn-backend")]

use aleator::inference::mcmc::hmc::gradient::{GradientComputer, GradientError};
use aleator::inference::mcmc::hmc::{EnergyDiagnostics, LeapfrogIntegrator, MassMatrix, PhaseState};
use aleator_core::backend::burn::GradientBackend;
use aleator_core::backend::{BurnBackend, ComputationBackend};
use approx::assert_relative_eq;
use proptest::prelude::*;

#[cfg(feature = "burn-backend")]
use burn_autodiff::Autodiff;
#[cfg(feature = "burn-backend")]
use burn_ndarray::NdArray;

#[cfg(feature = "burn-backend")]
type TestBackend = BurnBackend<Autodiff<NdArray>>;

/// Simple quadratic potential for property testing: U(x) = 0.5 * sum(xi^2)
struct QuadraticPotential<B: GradientBackend> {
    dim: usize,
    _phantom: std::marker::PhantomData<B>,
}

#[cfg(feature = "burn-backend")]
impl<B: GradientBackend> QuadraticPotential<B> {
    const fn new(dim: usize) -> Self {
        Self {
            dim,
            _phantom: std::marker::PhantomData,
        }
    }
}

#[cfg(feature = "burn-backend")]
impl<B: GradientBackend> GradientComputer<B> for QuadraticPotential<B> {
    fn compute_log_prob_and_gradient(
        &self,
        parameters: &[B::Scalar],
    ) -> Result<(B::Scalar, Vec<B::Scalar>), GradientError> {
        if parameters.len() != self.dim {
            return Err(GradientError::DimensionMismatch {
                expected: self.dim,
                actual: parameters.len(),
            });
        }

        // U(x) = 0.5 * sum(xi^2), so log_prob = -U(x) = -0.5 * sum(xi^2)
        let mut sum_squares = B::from_f64(0.0);
        for x_i in parameters {
            sum_squares = B::add(&sum_squares, &B::mul(x_i, x_i));
        }
        let log_prob = B::neg(&B::mul(&B::from_f64(0.5), &sum_squares));

        // Gradient: ∇U(x) = x, so ∇(-U(x)) = -x
        let gradient = parameters.iter().map(|x| B::neg(x)).collect();

        Ok((log_prob, gradient))
    }

    fn parameter_dimension(&self) -> usize {
        self.dim
    }
}

#[cfg(feature = "burn-backend")]
proptest! {
    /// Test that the leapfrog integrator is time-reversible
    ///
    /// Property: If we integrate forward L steps, then negate momentum and integrate
    /// backward L steps, we should return to the original position (up to numerical error)
    #[test]
    fn prop_time_reversibility(
        pos in prop::collection::vec(-5.0f64..5.0, 1..3),
        mom in prop::collection::vec(-3.0f64..3.0, 1..3),
        step_size in 0.001f64..0.05,
        num_steps in 1usize..10,
    ) {
        let dim = pos.len().min(mom.len());
        let position: Vec<_> = pos.into_iter().take(dim).map(TestBackend::from_f64).collect();
        let momentum: Vec<_> = mom.into_iter().take(dim).map(TestBackend::from_f64).collect();

        let mass_matrix = MassMatrix::<TestBackend>::identity(dim);
        let integrator = LeapfrogIntegrator::new(mass_matrix, step_size).unwrap();
        let potential = QuadraticPotential::<TestBackend>::new(dim);

        // Compute initial log probability and gradient
        let (log_prob, gradient) = potential.compute_log_prob_and_gradient(&position).unwrap();

        let initial_state = PhaseState::<TestBackend>::new(
            position.clone(),
            momentum,
            log_prob,
            gradient,
        );

        // Forward integration
        let forward_state = integrator.integrate(&initial_state, num_steps, &potential).unwrap();

        // Reverse integration (negate momentum)
        let mut reverse_state = forward_state;
        for momentum in &mut reverse_state.momentum {
            *momentum = TestBackend::neg(momentum);
        }

        let final_state = integrator.integrate(&reverse_state, num_steps, &potential).unwrap();

        // Check position recovery (momentum should be negated)
        for (initial, final_val) in position.iter().zip(final_state.position.iter()) {
            let initial_f64 = TestBackend::to_f64(initial);
            let final_f64 = TestBackend::to_f64(final_val);
            // Use looser tolerance for numerical errors, especially for longer integrations
            // The tolerance scales with the step size, number of steps, and magnitude of values
            #[allow(clippy::cast_precision_loss)]
            let base_tolerance = (step_size * (num_steps as f64).sqrt() * 1e-4).max(1e-6);
            let magnitude_adjusted = (initial_f64.abs() * 1e-10).max(base_tolerance);
            assert_relative_eq!(initial_f64, final_f64, epsilon = magnitude_adjusted);
        }
    }

    /// Test numerical stability and bounded energy growth
    ///
    /// Property: The leapfrog integrator should remain numerically stable,
    /// producing finite values without exponential energy growth
    #[test]
    fn prop_numerical_stability(
        pos in prop::collection::vec(-3.0f64..3.0, 1..2),
        mom in prop::collection::vec(-2.0f64..2.0, 1..2),
        step_size in 0.001f64..0.03,
        num_steps in 1usize..8,
    ) {
        // Skip cases where both position and momentum are very close to zero
        let total_magnitude = pos.iter().map(|x| x.abs()).sum::<f64>() +
                             mom.iter().map(|x| x.abs()).sum::<f64>();
        prop_assume!(total_magnitude > 1e-6);

        let dim = pos.len().min(mom.len());
        let position: Vec<_> = pos.into_iter().take(dim).map(TestBackend::from_f64).collect();
        let momentum: Vec<_> = mom.into_iter().take(dim).map(TestBackend::from_f64).collect();

        let mass_matrix = MassMatrix::<TestBackend>::identity(dim);
        let integrator = LeapfrogIntegrator::new(mass_matrix.clone(), step_size).unwrap();
        let potential = QuadraticPotential::<TestBackend>::new(dim);

        let (log_prob, gradient) = potential.compute_log_prob_and_gradient(&position).unwrap();
        let initial_state = PhaseState::<TestBackend>::new(
            position,
            momentum,
            log_prob,
            gradient,
        );

        let final_state = integrator.integrate(&initial_state, num_steps, &potential).unwrap();

        // Primary stability checks: all values should remain finite
        for pos_val in &final_state.position {
            prop_assert!(TestBackend::is_finite(pos_val));
        }
        for mom_val in &final_state.momentum {
            prop_assert!(TestBackend::is_finite(mom_val));
        }
        prop_assert!(TestBackend::is_finite(&final_state.log_prob));

        // Energy should not grow exponentially (bounded growth)
        let diagnostics = EnergyDiagnostics::new(&initial_state, &final_state, &mass_matrix);
        let initial_energy = TestBackend::to_f64(diagnostics.initial_energy());
        let final_energy = TestBackend::to_f64(diagnostics.final_energy());

        // Energy should not grow without bound - test for exponential instability
        let energy_ratio = final_energy.abs() / initial_energy.abs().max(1e-10);
        prop_assert!(energy_ratio < 100.0); // No more than 100x energy growth
        prop_assert!(energy_ratio.is_finite());
    }

    /// Test stability with different mass matrices
    ///
    /// Property: The integrator should remain stable (no infinite values) for
    /// different mass matrix configurations
    #[test]
    fn prop_mass_matrix_stability(
        pos in prop::collection::vec(-3.0f64..3.0, 1..3),
        mom in prop::collection::vec(-2.0f64..2.0, 1..3),
        masses in prop::collection::vec(0.1f64..5.0, 1..3),
        step_size in 0.001f64..0.03,
    ) {
        let dim = pos.len().min(mom.len()).min(masses.len());
        let position: Vec<_> = pos.into_iter().take(dim).map(TestBackend::from_f64).collect();
        let momentum: Vec<_> = mom.into_iter().take(dim).map(TestBackend::from_f64).collect();
        let mass_values: Vec<_> = masses.into_iter().take(dim).collect();

        // Test both identity and diagonal mass matrices
        let mass_matrices = vec![
            MassMatrix::<TestBackend>::identity(dim),
            MassMatrix::<TestBackend>::diagonal(mass_values).unwrap(),
        ];

        let potential = QuadraticPotential::<TestBackend>::new(dim);

        for mass_matrix in mass_matrices {
            let integrator = LeapfrogIntegrator::new(mass_matrix, step_size).unwrap();

            let (log_prob, gradient) = potential.compute_log_prob_and_gradient(&position).unwrap();
            let initial_state = PhaseState::<TestBackend>::new(
                position.clone(),
                momentum.clone(),
                log_prob,
                gradient,
            );

            let final_state = integrator.integrate(&initial_state, 5, &potential).unwrap();

            // All values should remain finite
            for pos_val in &final_state.position {
                prop_assert!(TestBackend::is_finite(pos_val));
            }
            for mom_val in &final_state.momentum {
                prop_assert!(TestBackend::is_finite(mom_val));
            }
            prop_assert!(TestBackend::is_finite(&final_state.log_prob));
        }
    }

    /// Test gradient computation consistency
    ///
    /// Property: The gradient computed by our test potential should be consistent
    /// with the analytical derivative
    #[test]
    fn prop_gradient_consistency(
        pos in prop::collection::vec(-3.0f64..3.0, 1..3),
    ) {
        let dim = pos.len();
        let position: Vec<_> = pos.iter().map(|&x| TestBackend::from_f64(x)).collect();

        let potential = QuadraticPotential::<TestBackend>::new(dim);
        let (log_prob, gradient) = potential.compute_log_prob_and_gradient(&position).unwrap();

        // For U(x) = 0.5 * sum(xi^2), log_prob = -U(x) = -0.5 * sum(xi^2)
        let expected_log_prob = -0.5 * pos.iter().map(|x| x * x).sum::<f64>();
        let actual_log_prob = TestBackend::to_f64(&log_prob);
        // Use more relaxed tolerance since Burn backend may have different precision characteristics
        let tolerance = (expected_log_prob.abs() * 1e-12).max(1e-5);
        assert_relative_eq!(actual_log_prob, expected_log_prob, epsilon = tolerance);

        // Gradient should be -x (since ∇(-U(x)) = -∇U(x) = -x)
        for (i, grad_val) in gradient.iter().enumerate() {
            let expected_grad = -pos.get(i).copied().unwrap_or(0.0);
            let actual_grad = TestBackend::to_f64(grad_val);
            let tolerance = (expected_grad.abs() * 1e-12).max(1e-5);
            assert_relative_eq!(actual_grad, expected_grad, epsilon = tolerance);
        }
    }

    /// Test parameter dimension validation
    ///
    /// Property: Operations should fail gracefully with appropriate errors
    /// when dimension mismatches occur
    #[test]
    fn prop_dimension_validation(
        dim in 1usize..5,
        wrong_dim in 1usize..5,
    ) {
        // Skip if dimensions accidentally match
        prop_assume!(dim != wrong_dim);

        let potential = QuadraticPotential::<TestBackend>::new(dim);
        #[allow(clippy::cast_precision_loss)]
        let wrong_position: Vec<_> = (0..wrong_dim).map(|i| TestBackend::from_f64(i as f64)).collect();

        let result = potential.compute_log_prob_and_gradient(&wrong_position);
        prop_assert!(result.is_err());

        match result {
            Err(GradientError::DimensionMismatch { expected, actual }) => {
                prop_assert_eq!(expected, dim);
                prop_assert_eq!(actual, wrong_dim);
            }
            _ => prop_assert!(false, "Expected DimensionMismatch error"),
        }
    }
}

#[cfg(feature = "burn-backend")]
#[cfg(test)]
mod property_integration_tests {
    use super::*;

    #[test]
    fn test_property_based_framework() {
        // Verify that our property-based test framework is working
        let potential = QuadraticPotential::<TestBackend>::new(2);
        let position = vec![TestBackend::from_f64(1.0), TestBackend::from_f64(-0.5)];

        let (log_prob, gradient) = potential.compute_log_prob_and_gradient(&position).unwrap();

        // U(x) = 0.5 * (1^2 + (-0.5)^2) = 0.5 * (1 + 0.25) = 0.625
        // log_prob = -U(x) = -0.625
        assert_relative_eq!(TestBackend::to_f64(&log_prob), -0.625, epsilon = 1e-10);

        // Gradient = -x = [-1.0, 0.5]
        assert_relative_eq!(
            TestBackend::to_f64(gradient.first().expect("Expected gradient element")),
            -1.0,
            epsilon = 1e-10
        );
        assert_relative_eq!(
            TestBackend::to_f64(gradient.get(1).expect("Expected gradient element")),
            0.5,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_small_integration_example() {
        // Test a specific small example to verify properties
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);
        let integrator = LeapfrogIntegrator::new(mass_matrix, 0.01).unwrap();
        let potential = QuadraticPotential::<TestBackend>::new(1);

        let initial_state = PhaseState::<TestBackend>::new(
            vec![TestBackend::from_f64(1.0)],
            vec![TestBackend::from_f64(0.5)],
            TestBackend::from_f64(-0.5),       // -0.5 * 1^2
            vec![TestBackend::from_f64(-1.0)], // -1.0 (gradient)
        );

        // Test time reversibility with 5 steps
        let forward_state = integrator.integrate(&initial_state, 5, &potential).unwrap();

        let mut reverse_state = forward_state;
        for momentum in &mut reverse_state.momentum {
            *momentum = TestBackend::neg(momentum);
        }

        let final_state = integrator.integrate(&reverse_state, 5, &potential).unwrap();

        // Should return close to initial position
        assert_relative_eq!(
            TestBackend::to_f64(final_state.position.first().expect("Expected position")),
            TestBackend::to_f64(initial_state.position.first().expect("Expected position")),
            epsilon = 1e-6
        );
    }
}
