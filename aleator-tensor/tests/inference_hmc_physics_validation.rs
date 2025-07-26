//! Deterministic physics validation tests for HMC.
//!
//! These tests verify the core Hamiltonian mechanics properties
//! without any stochastic components.

#[cfg(feature = "burn-backend")]
#[allow(clippy::uninlined_format_args)]
mod hmc_physics_tests {
    use aleator::Context;
    use aleator::inference::mcmc::hmc::{LeapfrogIntegrator, MassMatrix};
    use aleator::inference::{Program, autodiff::GradientComputer};
    use aleator_core::backend::burn::BurnBackend;
    use aleator_core::backend::{ComputeBackend, TensorOps};
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    /// 1D Harmonic oscillator - simplest test case.
    struct HarmonicOscillator;

    impl Program<TestBackend> for HarmonicOscillator {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Sample x from a wide prior
            let x = ctx.sample("x", &aleator_core::distributions::normal(ctx.backend(), 0.0, 10.0))?;

            // Observe x=0 with unit variance
            // This creates log_prob = -0.5 * x^2 (plus constant)
            ctx.observe("obs", &aleator_core::distributions::normal(ctx.backend(), 0.0, 1.0), x)?;
            Ok(())
        }
    }

    #[test]
    fn test_gradient_computation() {
        // First verify that our gradient computation is correct
        let backend = TestBackend::new();
        let program = HarmonicOscillator;

        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();

        // Test at x = 2.0
        let position = vec![backend.scalar(2.0)];
        let (_log_prob, gradient) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &position)
            .unwrap();

        // For harmonic oscillator centered at 0:
        // Prior N(0, 10): contributes -x/100 to gradient
        // Likelihood N(0, 1): contributes -x to gradient
        // Total gradient = -x - x/100 = -x(1 + 1/100) = -x * 1.01
        let expected_gradient = -2.0 * 1.01;
        let actual_gradient = gradient[0].as_scalar();

        assert!(
            (actual_gradient - expected_gradient).abs() < 1e-10,
            "Gradient incorrect: expected {expected_gradient}, got {actual_gradient}"
        );
    }

    #[test]
    fn test_energy_conservation_single_step() {
        let backend = TestBackend::new();
        let program = HarmonicOscillator;

        // Small step size for good energy conservation
        let integrator = LeapfrogIntegrator::new(0.01, &program, &backend).unwrap();
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);

        // Compute gradient at initial position
        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();
        let position = vec![backend.scalar(1.0)];
        let momentum = vec![backend.scalar(0.5)];

        let (log_prob, gradient) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &position)
            .unwrap();

        let initial_state = aleator::inference::mcmc::hmc::PhaseState::new(position, momentum, log_prob, gradient);

        // Compute initial energy
        let initial_energy = initial_state.hamiltonian(&backend);

        // Take one leapfrog step
        let final_state = integrator
            .step(&program, &backend, &initial_state, &mass_matrix)
            .unwrap();

        let final_energy = final_state.hamiltonian(&backend);

        // Energy should be conserved to high precision with small step
        // For step size 0.01, expect error ~ O(step_size^2) ~ 1e-4
        let energy_error = (final_energy.as_scalar() - initial_energy.as_scalar()).abs();
        assert!(energy_error < 1e-6, "Energy not conserved: error = {energy_error}");
    }

    #[test]
    fn test_time_reversibility() {
        let backend = TestBackend::new();
        let program = HarmonicOscillator;

        let integrator = LeapfrogIntegrator::new(0.1, &program, &backend).unwrap();
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);

        // Initial state
        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();
        let position = vec![backend.scalar(1.5)];
        let momentum = vec![backend.scalar(-0.5)];

        let (log_prob, gradient) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &position)
            .unwrap();

        let initial_state = aleator::inference::mcmc::hmc::PhaseState::new(position, momentum, log_prob, gradient);

        // Forward integration: 10 steps
        let forward_state = integrator
            .integrate(&program, &backend, &initial_state, &mass_matrix, 10)
            .unwrap();

        // Reverse momentum
        let reversed_momentum = vec![backend.neg(&forward_state.momentum[0])];
        let reversed_state = aleator::inference::mcmc::hmc::PhaseState::new(
            forward_state.position.clone(),
            reversed_momentum,
            forward_state.log_prob.clone(),
            forward_state.gradient,
        );

        // Backward integration: 10 steps
        let final_state = integrator
            .integrate(&program, &backend, &reversed_state, &mass_matrix, 10)
            .unwrap();

        // Should return close to initial position (momentum flipped)
        let position_error = (final_state.position[0].as_scalar() - initial_state.position[0].as_scalar()).abs();
        let momentum_error = (final_state.momentum[0].as_scalar() + initial_state.momentum[0].as_scalar()).abs();

        assert!(position_error < 1e-6, "Position not reversed: error = {position_error}");
        assert!(momentum_error < 1e-6, "Momentum not reversed: error = {momentum_error}");
    }

    #[test]
    fn test_energy_conservation_long_trajectory() {
        let backend = TestBackend::new();
        let program = HarmonicOscillator;

        // Very small step size for long trajectory
        let integrator = LeapfrogIntegrator::new(0.001, &program, &backend).unwrap();
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);

        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();
        let position = vec![backend.scalar(0.5)];
        let momentum = vec![backend.scalar(0.5)];

        let (log_prob, gradient) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &position)
            .unwrap();

        let initial_state = aleator::inference::mcmc::hmc::PhaseState::new(position, momentum, log_prob, gradient);

        let initial_energy = initial_state.hamiltonian(&backend);

        // Long trajectory: 1000 steps
        let final_state = integrator
            .integrate(&program, &backend, &initial_state, &mass_matrix, 1000)
            .unwrap();

        let final_energy = final_state.hamiltonian(&backend);

        // Energy drift should be minimal even after many steps
        // For 1000 steps with step size 0.001, expect some accumulation
        let relative_error =
            (final_energy.as_scalar() - initial_energy.as_scalar()).abs() / initial_energy.as_scalar().abs();

        assert!(
            relative_error < 1e-6,
            "Energy drift too large: relative error = {relative_error}"
        );
    }

    #[test]
    fn test_step_size_scaling() {
        // Test that energy error scales as O(step_size^2)
        let backend = TestBackend::new();
        let program = HarmonicOscillator;
        let mass_matrix = MassMatrix::<TestBackend>::identity(1);

        let step_sizes = [0.1, 0.05, 0.025];
        let mut energy_errors = Vec::new();

        for &step_size in &step_sizes {
            let integrator = LeapfrogIntegrator::new(step_size, &program, &backend).unwrap();

            let gradient_computer = GradientComputer::new(&program, &backend).unwrap();
            let position = vec![backend.scalar(1.0)];
            let momentum = vec![backend.scalar(1.0)];

            let (log_prob, gradient) = gradient_computer
                .compute_log_prob_and_gradient(&program, &backend, &position)
                .unwrap();

            let initial_state = aleator::inference::mcmc::hmc::PhaseState::new(position, momentum, log_prob, gradient);

            let initial_energy = initial_state.hamiltonian(&backend);

            // Take 10 steps
            let final_state = integrator
                .integrate(&program, &backend, &initial_state, &mass_matrix, 10)
                .unwrap();

            let final_energy = final_state.hamiltonian(&backend);
            let error = (final_energy.as_scalar() - initial_energy.as_scalar()).abs();
            energy_errors.push(error);
        }

        // Check that error scales as step_size^2
        // When step size is halved, error should be ~1/4
        let ratio1 = energy_errors[1] / energy_errors[0];
        let ratio2 = energy_errors[2] / energy_errors[1];

        // Allow wider range due to numerical precision
        assert!(
            ratio1 < 0.4 && ratio1 > 0.1,
            "Energy error scaling incorrect: ratio = {ratio1}, expected ~0.25"
        );
        assert!(
            ratio2 < 0.4 && ratio2 > 0.1,
            "Energy error scaling incorrect: ratio = {ratio2}, expected ~0.25"
        );
    }
}
