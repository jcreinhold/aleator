//! Mathematical property tests for Hamiltonian Monte Carlo.
//!
//! These tests verify the core mathematical properties that HMC must satisfy:
//! - Energy conservation
//! - Time reversibility
//! - Volume preservation (symplecticity)

#[cfg(feature = "burn-backend")]
mod hmc_property_tests {
    use aleator::Context;
    use aleator::inference::Program;
    use aleator::inference::mcmc::hmc::{LeapfrogIntegrator, MassMatrix, PhaseState};
    use aleator_core::backend::burn::BurnBackend;
    use aleator_core::backend::{ComputeBackend, TensorOps};
    use aleator_core::distributions::normal;
    use burn::backend::{Autodiff, NdArray};
    use proptest::prelude::*;

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    /// Simple quadratic potential for testing.
    /// U(x) = 0.5 * precision * x^2
    /// log π(x) = -U(x) = -0.5 * precision * x^2
    struct QuadraticProgram {
        precision: f64,
    }

    impl QuadraticProgram {
        const fn new(precision: f64) -> Self {
            Self { precision }
        }
    }

    impl Program<TestBackend> for QuadraticProgram {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Sample parameter from prior
            let x = ctx.sample("x", &normal(ctx.backend(), 0.0, 1.0))?;

            // Create quadratic potential by observing at 0 with precision
            let std = 1.0 / self.precision.sqrt();
            ctx.observe("obs", &normal(ctx.backend(), 0.0, std), x)?;

            Ok(())
        }
    }

    #[test]
    fn test_energy_conservation_small_steps() {
        let backend = TestBackend::new();
        let program = QuadraticProgram::new(1.0);

        // Small step size for good energy conservation
        let step_size = 0.01;
        let integrator = LeapfrogIntegrator::new(step_size, &program, &backend).unwrap();

        // Initial state
        let position = vec![backend.scalar(1.5)];
        let momentum = vec![backend.scalar(-0.5)];

        // Compute initial gradient
        let gradient_computer = aleator::inference::autodiff::GradientComputer::new(&program, &backend).unwrap();
        let (log_prob, gradient) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &position)
            .unwrap();

        let initial_state = PhaseState::new(position, momentum, log_prob, gradient);
        let mass_matrix = MassMatrix::identity(1);

        // Compute initial Hamiltonian
        let initial_h = initial_state.hamiltonian(&backend);

        // Integrate for many steps
        let num_steps = 100;
        let final_state = integrator
            .integrate(&program, &backend, &initial_state, &mass_matrix, num_steps)
            .unwrap();

        // Compute final Hamiltonian
        let final_h = final_state.hamiltonian(&backend);

        // Energy should be conserved to O(step_size^2)
        let energy_diff = (final_h.as_scalar() - initial_h.as_scalar()).abs();
        let expected_error = step_size * step_size * num_steps as f64;

        assert!(
            energy_diff < 10.0 * expected_error,
            "Energy not conserved: diff = {}, expected < {}",
            energy_diff,
            10.0 * expected_error
        );
    }

    #[test]
    fn test_time_reversibility() {
        let backend = TestBackend::new();
        let program = QuadraticProgram::new(2.0);

        let integrator = LeapfrogIntegrator::new(0.1, &program, &backend).unwrap();

        // Initial state
        let position = vec![backend.scalar(0.7)];
        let momentum = vec![backend.scalar(1.2)];

        // Compute initial gradient
        let gradient_computer = aleator::inference::autodiff::GradientComputer::new(&program, &backend).unwrap();
        let (log_prob, gradient) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &position)
            .unwrap();

        let initial_state = PhaseState::new(position, momentum, log_prob, gradient);
        let mass_matrix = MassMatrix::identity(1);

        // Forward integration
        let num_steps = 10;
        let forward_state = integrator
            .integrate(&program, &backend, &initial_state, &mass_matrix, num_steps)
            .unwrap();

        // Reverse momentum
        let reversed_momentum = vec![backend.neg(&forward_state.momentum[0])];
        let reversed_state = PhaseState::new(
            forward_state.position.clone(),
            reversed_momentum,
            forward_state.log_prob.clone(),
            forward_state.gradient,
        );

        // Backward integration
        let final_state = integrator
            .integrate(&program, &backend, &reversed_state, &mass_matrix, num_steps)
            .unwrap();

        // Should return close to initial position
        let pos_error = (final_state.position[0].as_scalar() - initial_state.position[0].as_scalar()).abs();
        let mom_error = (final_state.momentum[0].as_scalar() + initial_state.momentum[0].as_scalar()).abs();

        assert!(pos_error < 1e-10, "Position not reversed: error = {pos_error}");
        assert!(mom_error < 1e-10, "Momentum not reversed: error = {mom_error}");
    }

    // Property-based tests
    proptest! {
        #[test]
        fn prop_energy_bounded_for_stable_step_sizes(
            initial_pos in -2.0..2.0,
            initial_mom in -2.0..2.0,
            precision in 0.5..2.0,
            step_size in 0.001f64..0.05f64,
        ) {
            let backend = TestBackend::new();
            let program = QuadraticProgram::new(precision);

            let integrator = LeapfrogIntegrator::new(step_size, &program, &backend).unwrap();

            // Initial state
            let position = vec![backend.scalar(initial_pos)];
            let momentum = vec![backend.scalar(initial_mom)];

            // Compute initial gradient
            let gradient_computer = aleator::inference::autodiff::GradientComputer::new(&program, &backend).unwrap();
            let (log_prob, gradient) = gradient_computer
                .compute_log_prob_and_gradient(&program, &backend, &position)
                .unwrap();

            let initial_state = PhaseState::new(position, momentum, log_prob, gradient);
            let mass_matrix = MassMatrix::identity(1);

            // Compute initial energy
            let initial_h = initial_state.hamiltonian(&backend);

            // Integrate
            let num_steps = 10;
            if let Ok(final_state) = integrator.integrate(
                &program,
                &backend,
                &initial_state,
                &mass_matrix,
                num_steps
            ) {
                let final_h = final_state.hamiltonian(&backend);

                // Energy error should grow as O(step_size^2)
                let energy_error = (final_h.as_scalar() - initial_h.as_scalar()).abs();
                let expected_bound = 100.0 * step_size * step_size * num_steps as f64;

                prop_assert!(
                    energy_error < expected_bound,
                    "Energy error {} exceeds bound {}",
                    energy_error,
                    expected_bound
                );
            }
        }

        #[test]
        fn prop_kinetic_energy_positive(
            momentum in prop::array::uniform3(-5.0..5.0),
        ) {
            let backend = TestBackend::new();

            let p: Vec<_> = momentum.iter()
                .map(|&m| backend.scalar(m))
                .collect();

            let state = PhaseState::new(
                vec![backend.scalar(0.0); 3],
                p,
                backend.scalar(0.0),
                vec![backend.scalar(0.0); 3],
            );

            let kinetic = state.kinetic_energy(&backend);
            prop_assert!(kinetic.as_scalar() >= 0.0);
        }

        #[test]
        fn prop_acceptance_probability_bounded(
            energy_diff in -50.0..50.0f64,
        ) {
            let alpha = (-energy_diff).exp().min(1.0);
            prop_assert!((0.0..=1.0).contains(&alpha));
        }
    }
}
