//! Debug test for Jacobian corrections

#![allow(clippy::panic)]

#[cfg(feature = "burn-backend")]
mod debug_jacobian {
    use aleator::Context;
    use aleator::inference::mcmc::hmc::{HMC, HMCConfig};
    use aleator::inference::{MCMCConfig, Program};
    use aleator_core::backend::burn::BurnBackend;
    use aleator_core::distributions::{gamma, normal};
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    /// Test if Gamma prior sampling works correctly
    #[derive(Clone)]
    struct GammaPriorOnly;

    impl Program<TestBackend> for GammaPriorOnly {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Sample from Gamma(3, 1) - mean = 3, variance = 3
            let x = ctx.sample("x", &gamma(ctx.backend(), 3.0, 1.0))?;
            // No observation
            let _ = x; // Use it to avoid warning
            Ok(())
        }
    }

    #[test]
    fn test_gamma_prior_only() {
        let backend = TestBackend::new();

        let config = HMCConfig::new().step_size(0.1).num_leapfrog_steps(10);

        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(42));

        let result = hmc.sample(&GammaPriorOnly, &backend, &mcmc_config).unwrap();

        let mean = result.samples.iter().map(|s| s[0]).sum::<f64>() / result.samples.len() as f64;
        let variance =
            result.samples.iter().map(|s| (s[0] - mean).powi(2)).sum::<f64>() / (result.samples.len() - 1) as f64;
        let std = variance.sqrt();

        println!("Gamma(3,1) prior sampling:");
        println!("  Mean: {mean:.4} (expected: 3.0)");
        println!("  Std:  {:.4} (expected: {:.4})", std, 3.0_f64.sqrt());
        println!("  Acceptance rate: {:.4}", result.diagnostics.acceptance_rate);

        assert!((mean - 3.0).abs() < 0.2, "Mean {mean} too far from 3.0");
        assert!(result.diagnostics.acceptance_rate > 0.5, "Acceptance rate too low");
    }

    /// Test the exact same program as in the failing test
    #[derive(Clone)]
    struct ExactTransformTest;

    impl Program<TestBackend> for ExactTransformTest {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Sample from Gamma(3, 1)
            let scale = ctx.sample("scale", &gamma(ctx.backend(), 3.0, 1.0))?;

            // Tight observation at 3.0
            ctx.observe("obs", &normal(ctx.backend(), 3.0, 0.1), scale)?;

            Ok(())
        }
    }

    #[test]
    fn test_exact_transform() {
        let backend = TestBackend::new();

        // Use smaller step size than the failing test
        let config = HMCConfig::new().step_size(0.01).num_leapfrog_steps(50);

        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(456));

        let result = hmc.sample(&ExactTransformTest, &backend, &mcmc_config).unwrap();

        let mean = result.samples.iter().map(|s| s[0]).sum::<f64>() / result.samples.len() as f64;
        let std = {
            let variance =
                result.samples.iter().map(|s| (s[0] - mean).powi(2)).sum::<f64>() / (result.samples.len() - 1) as f64;
            variance.sqrt()
        };

        println!("Gamma with tight observation:");
        println!("  Mean: {mean:.4} (expected: ~3.0)");
        println!("  Std:  {std:.4} (should be < 0.1)");
        println!("  Acceptance rate: {:.4}", result.diagnostics.acceptance_rate);

        // With tight observation at 3.0, posterior should be very close to 3.0
        assert!((mean - 3.0).abs() < 0.1, "Mean {mean} too far from 3.0");
        assert!(std < 0.2, "Std {std} too large");
    }
}
