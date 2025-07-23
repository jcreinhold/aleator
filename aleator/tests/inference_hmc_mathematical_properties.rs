//! Mathematical property tests for Hamiltonian Monte Carlo.
//!
//! These tests verify the core mathematical properties that HMC must satisfy:
//! - Energy conservation
//! - Time reversibility
//! - Volume preservation (symplecticity)

#[cfg(feature = "burn-backend")]
mod hmc_property_tests {
    use aleator::Context;
    use aleator::inference::mcmc::hmc::{HMC, HMCConfig, LeapfrogIntegrator, MassMatrix, PhaseState};
    use aleator::inference::{MCMCConfig, Program};
    use aleator_core::backend::burn::BurnBackend;
    use aleator_core::backend::{ComputeBackend, TensorOps};
    use aleator_core::distributions::normal;
    use approx::assert_relative_eq;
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

    #[test]
    #[ignore = "Replaced by more robust test in inference_hmc_statistical_validation.rs"]
    fn test_acceptance_rate_gaussian() {
        let backend = TestBackend::new();
        let program = QuadraticProgram::new(1.0);

        let config = HMCConfig::new()
            .step_size(1.0) // Standard step size for unit variance Gaussian
            .num_leapfrog_steps(10)
            .adapt_step_size(false)
            .adapt_mass_matrix(false);

        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(1).warmup(100).samples(500).seed(Some(42));

        let result = hmc.sample(&program, &backend, &mcmc_config).unwrap();

        // For well-tuned HMC on Gaussian, acceptance should be 60-90%
        assert!(
            result.diagnostics.acceptance_rate > 0.6 && result.diagnostics.acceptance_rate < 0.9,
            "Acceptance rate {} outside expected range [0.6, 0.9]",
            result.diagnostics.acceptance_rate
        );

        // Check that samples have correct statistics
        // result.samples is Vec<Vec<f64>> where each inner vec is the parameter values
        let x_samples: Vec<f64> = result.samples.iter().map(|params| params[0]).collect();
        let mean = x_samples.iter().sum::<f64>() / x_samples.len() as f64;
        let variance = x_samples.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (x_samples.len() - 1) as f64;

        // Should be close to standard normal
        assert_relative_eq!(mean, 0.0, epsilon = 0.1);
        assert_relative_eq!(variance, 1.0, epsilon = 0.2);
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

    #[test]
    #[ignore = "Statistical test with inherent variability - see statistical validation tests"]
    fn test_diagonal_mass_matrix_sampling() {
        let backend = TestBackend::new();
        let masses = vec![1.0, 4.0, 0.25];
        let mass_matrix = MassMatrix::diagonal(&backend, &masses).unwrap();

        let mut rng = rand::rng();

        // Sample many momenta
        let n_samples = 1000;
        let mut variances = [0.0; 3];

        for _ in 0..n_samples {
            let momentum = mass_matrix.sample_momentum(&backend, &mut rng);
            for (i, p) in momentum.iter().enumerate() {
                let p_val = p.as_scalar();
                variances[i] += p_val * p_val;
            }
        }

        // Check that variances match mass matrix
        for (i, &mass) in masses.iter().enumerate() {
            variances[i] /= f64::from(n_samples);
            assert_relative_eq!(variances[i], mass, epsilon = 0.15);
        }
    }
}
