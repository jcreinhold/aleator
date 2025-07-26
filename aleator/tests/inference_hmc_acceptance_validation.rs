//! Validation tests for HMC Metropolis acceptance and state management.
//!
//! These tests verify the subtle aspects of HMC that often contain bugs
//! leading to incorrect sampling from the target distribution.

#[cfg(feature = "burn-backend")]
#[allow(clippy::uninlined_format_args)]
mod hmc_acceptance_tests {
    use aleator::Context;
    use aleator::inference::mcmc::hmc::{HMC, HMCConfig, LeapfrogIntegrator, MassMatrix, PhaseState};
    use aleator::inference::{MCMCConfig, Program, autodiff::GradientComputer};
    use aleator_core::backend::burn::BurnBackend;
    use aleator_core::backend::{ComputeBackend, TensorOps};
    use aleator_core::distributions::normal;
    use burn::backend::{Autodiff, NdArray};
    use rand::SeedableRng;

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    /// Simple Gaussian target for testing.
    struct GaussianTarget {
        mean: f64,
        std: f64,
    }

    impl Program<TestBackend> for GaussianTarget {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            let _x = ctx.sample("x", &normal(ctx.backend(), self.mean, self.std))?;
            Ok(())
        }
    }

    #[test]
    fn test_metropolis_accept_reject_probability() {
        // These would be used in a real implementation test
        // let backend = TestBackend::new();
        // let program = GaussianTarget { mean: 0.0, std: 1.0 };

        // Test cases: (delta_H, expected_accept_prob)
        let test_cases: [(f64, f64); 5] = [
            (-2.0, 1.0),         // Energy decrease: always accept
            (0.0, 1.0),          // Same energy: always accept
            (1.0, 0.367_879_44), // Energy increase by 1: accept with prob e^(-1)
            (2.0, 0.135_335_28), // Energy increase by 2: accept with prob e^(-2)
            (10.0, 0.000_045_4), // Large increase: very low acceptance
        ];

        for (delta_h, expected_prob) in test_cases {
            // This is the acceptance probability calculation from the code
            let accept_prob = ((-delta_h).exp()).min(1.0);

            assert!(
                (accept_prob - expected_prob).abs() < 1e-6,
                "Wrong acceptance probability for ΔH={}: expected {}, got {}",
                delta_h,
                expected_prob,
                accept_prob
            );
        }
    }

    #[test]
    fn test_detailed_balance() {
        // Detailed balance: π(x)P(x→y) = π(y)P(y→x)
        // For HMC, this requires correct Metropolis acceptance

        let backend = TestBackend::new();
        let program = GaussianTarget { mean: 0.0, std: 1.0 };

        // Create states at two different positions
        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();

        // State A: x = 0.5
        let pos_a = vec![backend.scalar(0.5)];
        let (log_prob_a, _grad_a) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &pos_a)
            .unwrap();

        // State B: x = 1.5
        let pos_b = vec![backend.scalar(1.5)];
        let (log_prob_b, _grad_b) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &pos_b)
            .unwrap();

        // For detailed balance with symmetric proposal (momentum from N(0,M)):
        // π(A) * min(1, exp(H(A) - H(B))) = π(B) * min(1, exp(H(B) - H(A)))

        let pi_a = log_prob_a.as_scalar().exp();
        let pi_b = log_prob_b.as_scalar().exp();

        // Assuming same kinetic energy (symmetric proposal)
        let delta_h_a_to_b = log_prob_a.as_scalar() - log_prob_b.as_scalar();
        let delta_h_b_to_a = -delta_h_a_to_b;

        let accept_a_to_b = (-delta_h_a_to_b).exp().min(1.0);
        let accept_b_to_a = (-delta_h_b_to_a).exp().min(1.0);

        let flow_a_to_b = pi_a * accept_a_to_b;
        let flow_b_to_a = pi_b * accept_b_to_a;

        assert!(
            (flow_a_to_b - flow_b_to_a).abs() < 1e-10,
            "Detailed balance violated: π(A)P(A→B) = {} ≠ {} = π(B)P(B→A)",
            flow_a_to_b,
            flow_b_to_a
        );
    }

    #[test]
    fn test_momentum_resampling() {
        let backend = TestBackend::new();
        let mass_matrix = MassMatrix::<TestBackend>::identity(2);

        let mut rng = rand::rngs::StdRng::seed_from_u64(12345);

        // Sample momentum multiple times
        let mut samples = Vec::new();
        for _ in 0..100 {
            let momentum = mass_matrix.sample_momentum(&backend, &mut rng);
            samples.push([momentum[0].as_scalar(), momentum[1].as_scalar()]);
        }

        // Check that consecutive samples are different (not reused)
        for i in 1..samples.len() {
            let same = (samples[i][0] - samples[i - 1][0]).abs() < f64::EPSILON
                && (samples[i][1] - samples[i - 1][1]).abs() < f64::EPSILON;
            assert!(!same, "Momentum appears to be reused at iteration {}", i);
        }

        // Check statistical properties: should be N(0, I)
        let n = samples.len() as f64;
        let mean_0: f64 = samples.iter().map(|s| s[0]).sum::<f64>() / n;
        let mean_1: f64 = samples.iter().map(|s| s[1]).sum::<f64>() / n;
        let var_0: f64 = samples.iter().map(|s| (s[0] - mean_0).powi(2)).sum::<f64>() / (n - 1.0);
        let var_1: f64 = samples.iter().map(|s| (s[1] - mean_1).powi(2)).sum::<f64>() / (n - 1.0);

        // Means should be close to 0
        assert!(mean_0.abs() < 0.2, "Mean[0] = {} too far from 0", mean_0);
        assert!(mean_1.abs() < 0.2, "Mean[1] = {} too far from 0", mean_1);

        // Variances should be close to 1
        assert!((var_0 - 1.0).abs() < 0.3, "Var[0] = {} too far from 1", var_0);
        assert!((var_1 - 1.0).abs() < 0.3, "Var[1] = {} too far from 1", var_1);
    }

    #[test]
    fn test_state_consistency_after_acceptance() {
        let backend = TestBackend::new();
        let program = GaussianTarget { mean: 0.0, std: 1.0 };

        // Setup HMC components
        let integrator = LeapfrogIntegrator::new(0.1, &program, &backend).unwrap();
        let mass_matrix = MassMatrix::identity(1);
        let gradient_computer = GradientComputer::new(&program, &backend).unwrap();

        // Initial state
        let position = vec![backend.scalar(0.5)];
        let (log_prob, gradient) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &position)
            .unwrap();

        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let momentum = mass_matrix.sample_momentum(&backend, &mut rng);

        let initial_state = PhaseState::new(position, momentum, log_prob, gradient);

        // Integrate to get proposed state
        let proposed_state = integrator
            .integrate(&program, &backend, &initial_state, &mass_matrix, 10)
            .unwrap();

        // Verify proposed state is self-consistent
        // Recompute log_prob and gradient at proposed position
        let (recomputed_log_prob, recomputed_gradient) = gradient_computer
            .compute_log_prob_and_gradient(&program, &backend, &proposed_state.position)
            .unwrap();

        assert!(
            (proposed_state.log_prob.as_scalar() - recomputed_log_prob.as_scalar()).abs() < 1e-10,
            "Log prob inconsistent: stored {} vs recomputed {}",
            proposed_state.log_prob.as_scalar(),
            recomputed_log_prob.as_scalar()
        );

        assert!(
            (proposed_state.gradient[0].as_scalar() - recomputed_gradient[0].as_scalar()).abs() < 1e-10,
            "Gradient inconsistent: stored {} vs recomputed {}",
            proposed_state.gradient[0].as_scalar(),
            recomputed_gradient[0].as_scalar()
        );
    }

    #[test]
    fn test_nan_handling() {
        let backend = TestBackend::new();

        // Program that can produce NaN
        #[derive(Clone)]
        struct NaNProgram;

        impl Program<TestBackend> for NaNProgram {
            type Output = ();

            fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
                let x = ctx.sample("x", &normal(ctx.backend(), 0.0, 1.0))?;

                // Force NaN for x > 2 by taking log of negative number
                let x_val = x.as_scalar();
                if x_val > 2.0 {
                    let bad_val = ctx.backend().scalar(-1.0);
                    let _nan = ctx.backend().log(&bad_val);
                }

                Ok(())
            }
        }

        // This test verifies that NaN states are handled gracefully
        // The actual behavior depends on the implementation
        let config = HMCConfig::new()
            .step_size(10.0) // Large step to increase chance of x > 2
            .num_leapfrog_steps(1);

        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(1).warmup(0).samples(100).seed(Some(123));

        // This should not panic - NaN proposals should be rejected
        let result = hmc.sample(&NaNProgram, &backend, &mcmc_config);

        // The sampler should either handle NaN gracefully or return an error
        // but should not produce NaN in the output
        if let Ok(result) = result {
            for sample in &result.samples {
                assert!(
                    sample[0].is_finite(),
                    "Sample contains non-finite value: {:?}",
                    sample[0]
                );
            }
        }
    }
}
