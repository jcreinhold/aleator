//! Debug test for HMC transform handling

#![allow(clippy::panic)]

#[cfg(feature = "burn-backend")]
mod debug_tests {
    use aleator::Context;
    use aleator::inference::mcmc::hmc::{HMC, HMCConfig};
    use aleator::inference::{MCMCConfig, Program};
    use aleator_core::backend::TensorOps;
    use aleator_core::backend::burn::BurnBackend;
    use aleator_core::distributions::{gamma, normal};
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    /// Simple program with Gamma prior
    #[derive(Clone)]
    struct SimpleGamma;

    impl Program<TestBackend> for SimpleGamma {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Sample from Gamma(2, 1) - mean = 2
            let x = ctx.sample("x", &gamma(ctx.backend(), 2.0, 1.0))?;

            // No observation - just prior
            println!("Sampled x = {}", x.as_scalar());

            Ok(())
        }
    }

    #[test]
    fn test_simple_gamma_prior() {
        let backend = TestBackend::new();

        let config = HMCConfig::new().step_size(0.1).num_leapfrog_steps(10);

        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(1).warmup(20).samples(50).seed(Some(42));

        let result = hmc.sample(&SimpleGamma, &backend, &mcmc_config).unwrap();

        // Compute statistics
        let mean = result.samples.iter().map(|s| s[0]).sum::<f64>() / result.samples.len() as f64;
        let variance =
            result.samples.iter().map(|s| (s[0] - mean).powi(2)).sum::<f64>() / (result.samples.len() - 1) as f64;
        let std = variance.sqrt();

        println!("Prior sampling results:");
        println!("  Mean: {mean:.4} (expected: 2.0)");
        println!("  Std:  {:.4} (expected: {:.4})", std, 2.0_f64.sqrt());
        println!("  Acceptance rate: {:.4}", result.diagnostics.acceptance_rate);

        // Check if all samples are positive
        let negative_count = result.samples.iter().filter(|s| s[0] <= 0.0).count();
        println!("  Negative samples: {negative_count}");

        // Should be close to theoretical values (with relaxed tolerance due to small sample size)
        assert!((mean - 2.0).abs() < 0.5, "Mean {mean} too far from 2.0");
        assert!(negative_count == 0, "Found {negative_count} negative samples");
        assert!(
            result.diagnostics.acceptance_rate > 0.5,
            "Acceptance rate too low: {}",
            result.diagnostics.acceptance_rate
        );
    }

    /// Program with Gamma prior and observation
    #[derive(Clone)]
    struct ObservedGamma;

    impl Program<TestBackend> for ObservedGamma {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Sample from Gamma(3, 1) - mean = 3
            let x = ctx.sample("x", &gamma(ctx.backend(), 3.0, 1.0))?;

            // Observe with tight variance
            ctx.observe("obs", &normal(ctx.backend(), 3.0, 0.1), x)?;

            Ok(())
        }
    }

    #[test]
    fn test_observed_gamma() {
        let backend = TestBackend::new();

        let config = HMCConfig::new()
            .step_size(0.01) // Very small step size for stability
            .num_leapfrog_steps(50);

        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(1).warmup(100).samples(100).seed(Some(123));

        let result = hmc.sample(&ObservedGamma, &backend, &mcmc_config).unwrap();

        // Compute statistics
        let mean = result.samples.iter().map(|s| s[0]).sum::<f64>() / result.samples.len() as f64;
        let variance =
            result.samples.iter().map(|s| (s[0] - mean).powi(2)).sum::<f64>() / (result.samples.len() - 1) as f64;
        let std = variance.sqrt();

        println!("Posterior sampling results:");
        println!("  Mean: {mean:.4} (expected: ~3.0)");
        println!("  Std:  {std:.4}");
        println!("  Acceptance rate: {:.4}", result.diagnostics.acceptance_rate);

        // Check if all samples are positive
        let negative_count = result.samples.iter().filter(|s| s[0] <= 0.0).count();
        println!("  Negative samples: {negative_count}");

        // With tight observation, posterior should be close to 3.0
        assert!((mean - 3.0).abs() < 0.2, "Mean {mean} too far from 3.0");
        assert!(negative_count == 0, "Found {negative_count} negative samples");
        assert!(
            result.diagnostics.acceptance_rate > 0.3,
            "Acceptance rate too low: {}",
            result.diagnostics.acceptance_rate
        );
    }
}
