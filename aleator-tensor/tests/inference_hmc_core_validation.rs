//! Core validation tests for HMC implementation.
//!
//! These tests verify the essential mathematical properties of HMC components
//! using simple, analytically verifiable test cases.

#[cfg(feature = "burn-backend")]
#[allow(clippy::uninlined_format_args)]
mod hmc_core_tests {
    use aleator::Context;
    use aleator::inference::mcmc::hmc::{LeapfrogIntegrator, MassMatrix, PhaseState};
    use aleator::inference::{Program, autodiff::GradientComputer};
    use aleator_core::backend::burn::BurnBackend;
    use aleator_core::backend::{ComputeBackend, TensorOps};
    use aleator_core::sampling::new_rng_seeded;
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    /// Harmonic oscillator with unit frequency.
    /// Potential: U(x) = 0.5 * x^2
    /// This gives us exact analytical solutions to compare against.
    struct HarmonicOscillator;

    impl Program<TestBackend> for HarmonicOscillator {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Sample from a very wide prior (essentially uniform)
            let x = ctx.sample("x", &aleator_core::distributions::normal(ctx.backend(), 0.0, 1000.0))?;

            // Observe x with unit variance centered at 0
            // This creates potential U(x) = 0.5 * x^2
            ctx.observe("obs", &aleator_core::distributions::normal(ctx.backend(), 0.0, 1.0), x)?;

            Ok(())
        }
    }

    #[test]
    fn test_leapfrog_exact_trajectory() {
        let backend = TestBackend::new();
        let program = HarmonicOscillator;

        // Small step size for accuracy
        let step_size = 0.01;
        let integrator = LeapfrogIntegrator::new(step_size, &program, &backend).unwrap();
        let mass_matrix = MassMatrix::identity(1);

        // Initial conditions: x₀ = 1, p₀ = 0
        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();
        let position = vec![backend.scalar(1.0)];
        let momentum = vec![backend.scalar(0.0)];

        let (log_prob, gradient) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &position)
            .unwrap();

        let initial_state = PhaseState::new(position, momentum, log_prob, gradient);

        // Integrate for time T = π/2 (quarter period)
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let num_steps = ((std::f64::consts::PI / 2.0) / step_size).round() as usize;
        let final_state = integrator
            .integrate(&program, &backend, &initial_state, &mass_matrix, num_steps)
            .unwrap();

        // Analytical solution at t = π/2:
        // x(π/2) = x₀cos(π/2) + p₀sin(π/2) = 0 + 0 = 0
        // p(π/2) = p₀cos(π/2) - x₀sin(π/2) = 0 - 1 = -1
        let final_x = final_state.position[0].as_scalar();
        let final_p = final_state.momentum[0].as_scalar();

        assert!(final_x.abs() < 0.001, "Position at π/2 should be 0, got {}", final_x);
        assert!(
            (final_p + 1.0).abs() < 0.001,
            "Momentum at π/2 should be -1, got {}",
            final_p
        );
    }

    #[test]
    fn test_momentum_flip_symmetry() {
        let backend = TestBackend::new();
        let program = HarmonicOscillator;

        let integrator = LeapfrogIntegrator::new(0.1, &program, &backend).unwrap();
        let mass_matrix = MassMatrix::identity(1);

        // Start with zero position and some momentum
        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();
        let position = vec![backend.scalar(0.0)];
        let momentum_value = 1.5;

        // Test trajectory with positive momentum
        let momentum_pos = vec![backend.scalar(momentum_value)];
        let (log_prob, gradient) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &position)
            .unwrap();

        let state_pos = PhaseState::new(position.clone(), momentum_pos, log_prob.clone(), gradient.clone());

        // Test trajectory with negative momentum
        let momentum_neg = vec![backend.scalar(-momentum_value)];
        let state_neg = PhaseState::new(position, momentum_neg, log_prob, gradient);

        // Integrate both for same number of steps
        let steps = 20;
        let result_pos = integrator
            .integrate(&program, &backend, &state_pos, &mass_matrix, steps)
            .unwrap();
        let result_neg = integrator
            .integrate(&program, &backend, &state_neg, &mass_matrix, steps)
            .unwrap();

        // For harmonic oscillator starting at x=0:
        // With p=+p₀: trajectory goes positive then returns
        // With p=-p₀: trajectory goes negative then returns
        // Final positions should be opposite: x(t) vs -x(t)
        let final_x_pos = result_pos.position[0].as_scalar();
        let final_x_neg = result_neg.position[0].as_scalar();

        assert!(
            (final_x_pos + final_x_neg).abs() < 1e-10,
            "Positions should be opposite for flipped momentum: {} vs {}",
            final_x_pos,
            final_x_neg
        );

        // Final momenta should also be opposite
        let final_p_pos = result_pos.momentum[0].as_scalar();
        let final_p_neg = result_neg.momentum[0].as_scalar();

        assert!(
            (final_p_pos + final_p_neg).abs() < 1e-10,
            "Momenta should be opposite: {} vs {}",
            final_p_pos,
            final_p_neg
        );
    }

    #[test]
    fn test_diagonal_mass_matrix() {
        let backend = TestBackend::new();

        // Create diagonal mass matrix with values [4, 9, 16]
        let masses = vec![4.0, 9.0, 16.0];
        let mass_matrix = MassMatrix::diagonal(&backend, &masses).unwrap();

        // Test momentum vector
        let momentum = vec![backend.scalar(2.0), backend.scalar(3.0), backend.scalar(4.0)];

        // Apply M^(-1) * p
        let m_inv_p = mass_matrix.apply_inverse(&backend, &momentum);

        // Should get [2/4, 3/9, 4/16] = [0.5, 0.333..., 0.25]
        assert!((m_inv_p[0].as_scalar() - 0.5).abs() < 1e-10);
        assert!((m_inv_p[1].as_scalar() - 1.0 / 3.0).abs() < 1e-10);
        assert!((m_inv_p[2].as_scalar() - 0.25).abs() < 1e-10);

        // Test kinetic energy: K = 0.5 * p^T * M^(-1) * p
        let kinetic = mass_matrix.kinetic_energy(&backend, &momentum);

        // K = 0.5 * (2*0.5 + 3*(1/3) + 4*0.25) = 0.5 * (1 + 1 + 1) = 1.5
        assert!(
            (kinetic.as_scalar() - 1.5).abs() < 1e-10,
            "Kinetic energy should be 1.5, got {}",
            kinetic.as_scalar()
        );
    }

    #[test]
    fn test_hamiltonian_computation() {
        let backend = TestBackend::new();

        // Create a simple state
        let position = vec![backend.scalar(2.0)];
        let momentum = vec![backend.scalar(3.0)];
        let log_prob = backend.scalar(-2.5); // log π(q)
        let gradient = vec![backend.scalar(-2.0)];

        let state = PhaseState::new(position, momentum, log_prob, gradient);

        // Test potential energy: U = -log π(q)
        let potential = state.potential_energy(&backend);
        assert!(
            (potential.as_scalar() - 2.5).abs() < 1e-10,
            "Potential energy should be -log_prob = 2.5, got {}",
            potential.as_scalar()
        );

        // Test kinetic energy: K = 0.5 * p^T * p (for identity mass matrix)
        let kinetic = state.kinetic_energy(&backend);
        assert!(
            (kinetic.as_scalar() - 4.5).abs() < 1e-10,
            "Kinetic energy should be 0.5 * 3^2 = 4.5, got {}",
            kinetic.as_scalar()
        );

        // Test Hamiltonian: H = U + K
        let hamiltonian = state.hamiltonian(&backend);
        assert!(
            (hamiltonian.as_scalar() - 7.0).abs() < 1e-10,
            "Hamiltonian should be 2.5 + 4.5 = 7.0, got {}",
            hamiltonian.as_scalar()
        );
    }

    #[test]
    fn test_momentum_independence() {
        let backend = TestBackend::new();
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);

        let mut rng = new_rng_seeded(99999);

        // Sample momentum many times and check they're different
        let mut prev_momentum: Option<f64> = None;
        let mut same_count = 0;

        for _ in 0..50 {
            let momentum = mass_matrix.sample_momentum(&backend, &mut rng);
            let p_val = momentum[0].as_scalar();

            if let Some(prev) = prev_momentum {
                if (p_val - prev).abs() < 1e-15 {
                    same_count += 1;
                }
            }
            prev_momentum = Some(p_val);
        }

        assert!(
            same_count == 0,
            "Found {} identical consecutive momentum samples out of 50",
            same_count
        );
    }

    #[test]
    fn test_gradient_matches_finite_difference() {
        let backend = TestBackend::new();
        let program = HarmonicOscillator;

        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();

        // Test at several points
        let test_points = [0.0, 0.5, 1.0, -1.0, 2.0];
        let eps = 1e-7;

        for &x in &test_points {
            // Autodiff gradient
            let position = vec![backend.scalar(x)];
            let (_, gradient) = gradient_computer
                .compute_log_prob_and_gradient(&program, &backend, &position)
                .unwrap();
            let autodiff_grad = gradient[0].as_scalar();

            // Finite difference gradient
            let pos_plus = vec![backend.scalar(x + eps)];
            let pos_minus = vec![backend.scalar(x - eps)];

            let (log_prob_plus, _) = gradient_computer
                .compute_log_prob_and_gradient(&program, &backend, &pos_plus)
                .unwrap();
            let (log_prob_minus, _) = gradient_computer
                .compute_log_prob_and_gradient(&program, &backend, &pos_minus)
                .unwrap();

            let finite_diff_grad = (log_prob_plus.as_scalar() - log_prob_minus.as_scalar()) / (2.0 * eps);

            assert!(
                (autodiff_grad - finite_diff_grad).abs() < 1e-5,
                "Gradient mismatch at x={}: autodiff {} vs finite diff {}",
                x,
                autodiff_grad,
                finite_diff_grad
            );
        }
    }
}
