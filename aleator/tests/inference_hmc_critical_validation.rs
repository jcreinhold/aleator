//! Critical validation tests for HMC implementation bugs.
//!
//! These tests target specific implementation issues that could
//! silently produce incorrect sampling results.

#[cfg(feature = "burn-backend")]
#[allow(clippy::uninlined_format_args)]
mod hmc_critical_tests {
    use aleator::Context;
    use aleator::inference::mcmc::hmc::{HMC, HMCConfig};
    use aleator::inference::{MCMCConfig, Program};
    use aleator_core::backend::burn::BurnBackend;
    use aleator_core::backend::{ComputeBackend, TensorOps};
    use aleator_core::distributions::normal;
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    /// Program with non-standard prior to test initialization.
    #[derive(Clone)]
    struct NonStandardPrior {
        prior_mean: f64,
        prior_std: f64,
    }

    impl Program<TestBackend> for NonStandardPrior {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Sample from a non-standard prior
            let _x = ctx.sample("x", &normal(ctx.backend(), self.prior_mean, self.prior_std))?;
            Ok(())
        }
    }

    #[test]
    fn test_prior_initialization() {
        let backend = TestBackend::new();

        // Use a prior far from N(0,1) to make the bug obvious
        let program = NonStandardPrior {
            prior_mean: 10.0,
            prior_std: 0.5,
        };

        let config = HMCConfig::new().step_size(0.1).num_leapfrog_steps(5);
        let hmc = HMC::new(config).unwrap();

        // Run very short chains with no warmup to see initial samples
        let mcmc_config = MCMCConfig::new().chains(10).warmup(0).samples(10).seed(Some(12345));

        let result = hmc.sample(&program, &backend, &mcmc_config).unwrap();

        // First samples from each chain should be near prior mean
        for chain_idx in 0..10 {
            let first_sample = result.chains[chain_idx][0][0];

            // If initialized from prior N(10, 0.5), should be within 3 sigma
            let distance_from_prior = (first_sample - 10.0).abs();
            assert!(
                distance_from_prior < 1.5, // 3 * 0.5
                "Chain {} first sample {} too far from prior mean 10.0",
                chain_idx,
                first_sample
            );
        }
    }

    #[test]
    fn test_warmup_boundary() {
        let backend = TestBackend::new();

        // Simple program that converges quickly
        #[derive(Clone)]
        struct SimpleNormal;
        impl Program<TestBackend> for SimpleNormal {
            type Output = ();
            fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
                let _x = ctx.sample("x", &normal(ctx.backend(), 0.0, 1.0))?;
                Ok(())
            }
        }

        let config = HMCConfig::new().step_size(1.0).num_leapfrog_steps(10);
        let hmc = HMC::new(config).unwrap();

        // Run with specific warmup/sample split
        let warmup = 100;
        let samples = 200;
        let mcmc_config = MCMCConfig::new()
            .chains(1)
            .warmup(warmup)
            .samples(samples)
            .seed(Some(42));

        let result = hmc.sample(&SimpleNormal, &backend, &mcmc_config).unwrap();

        // Verify sample count
        assert_eq!(
            result.samples.len(),
            samples,
            "Should have exactly {} samples, not {}",
            samples,
            result.samples.len()
        );

        // Verify acceptance rate is computed only from post-warmup
        // With good tuning, should have reasonable acceptance
        assert!(
            result.diagnostics.acceptance_rate > 0.5 && result.diagnostics.acceptance_rate < 1.0,
            "Acceptance rate {} suggests warmup samples may be included",
            result.diagnostics.acceptance_rate
        );
    }

    #[test]
    fn test_integration_failure_handling() {
        let backend = TestBackend::new();

        // Program that causes NaN for large x values
        #[derive(Clone)]
        struct UnstableProgram;
        impl Program<TestBackend> for UnstableProgram {
            type Output = ();

            fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
                let x = ctx.sample("x", &normal(ctx.backend(), 0.0, 1.0))?;

                // Create instability: log of potentially negative value
                let x_val = x.as_scalar();
                if x_val > 1.5 {
                    // This could cause issues in gradient computation
                    let bad_val = ctx.backend().scalar(1.5 - x_val);
                    let _log_bad = ctx.backend().log(&bad_val);
                }

                Ok(())
            }
        }

        // Use large step size to increase chance of hitting unstable region
        let config = HMCConfig::new().step_size(5.0).num_leapfrog_steps(10);
        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(99));

        // Should handle failures gracefully
        let result = hmc.sample(&UnstableProgram, &backend, &mcmc_config);

        if let Ok(result) = result {
            // All samples should be finite
            for (i, sample) in result.samples.iter().enumerate() {
                assert!(
                    sample[0].is_finite(),
                    "Sample {} contains non-finite value: {:?}",
                    i,
                    sample[0]
                );
            }

            // Low acceptance rate expected due to failures
            assert!(
                result.diagnostics.acceptance_rate < 0.8,
                "High acceptance rate {} suggests failures aren't being handled",
                result.diagnostics.acceptance_rate
            );
        }
    }

    #[test]
    fn test_multi_chain_convergence() {
        let backend = TestBackend::new();

        // Well-specified target
        #[derive(Clone)]
        struct TargetNormal;
        impl Program<TestBackend> for TargetNormal {
            type Output = ();
            fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
                let x = ctx.sample("x", &normal(ctx.backend(), 0.0, 10.0))?; // Wide prior
                ctx.observe("obs", &normal(ctx.backend(), 2.0, 1.0), x)?; // Observe x ~ N(2, 1)
                Ok(())
            }
        }

        let config = HMCConfig::new().step_size(0.5).num_leapfrog_steps(10);
        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(4).warmup(200).samples(500).seed(Some(123));

        let result = hmc.sample(&TargetNormal, &backend, &mcmc_config).unwrap();

        // Compute mean for each chain
        let chain_means: Vec<f64> = result
            .chains
            .iter()
            .map(|chain| chain.iter().map(|params| params[0]).sum::<f64>() / chain.len() as f64)
            .collect();

        // All chains should converge to similar means
        let overall_mean = chain_means.iter().sum::<f64>() / chain_means.len() as f64;

        for (i, &chain_mean) in chain_means.iter().enumerate() {
            assert!(
                (chain_mean - overall_mean).abs() < 0.2,
                "Chain {} mean {} differs from overall mean {}",
                i,
                chain_mean,
                overall_mean
            );
        }

        // Mean should be close to posterior mean
        // With prior N(0,10) and likelihood N(2,1), posterior is approximately N(2,1)
        assert!(
            (overall_mean - 2.0).abs() < 0.2,
            "Overall mean {} should be close to true posterior mean 2.0",
            overall_mean
        );
    }
}
