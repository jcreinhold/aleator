//! Tests demonstrating HMC bugs with constrained distributions.
//!
//! These tests reveal that HMC cannot correctly sample from
//! distributions with parameter constraints.

#![allow(clippy::panic)]

#[cfg(feature = "burn-backend")]
#[allow(clippy::uninlined_format_args)]
mod hmc_constrained_bugs {
    use aleator::Context;
    use aleator::inference::mcmc::hmc::{HMC, HMCConfig};
    use aleator::inference::{MCMCConfig, Program};
    use aleator_core::backend::TensorOps;
    use aleator_core::backend::burn::BurnBackend;
    use aleator_core::distributions::{beta, gamma, normal};
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    /// Program with Beta prior - constrained to [0,1].
    #[derive(Clone)]
    struct BetaPrior;

    impl Program<TestBackend> for BetaPrior {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Beta is constrained to [0,1]
            let p = ctx.sample("p", &beta(ctx.backend(), 2.0, 2.0))?;

            // Observe some data that pushes p toward boundaries
            let p_val = p.as_scalar();
            if p_val < 0.5 {
                // Push toward 0
                ctx.observe("obs", &normal(ctx.backend(), 0.1, 0.1), p)?;
            } else {
                // Push toward 1
                ctx.observe("obs", &normal(ctx.backend(), 0.9, 0.1), p)?;
            }

            Ok(())
        }
    }

    /// Program with Gamma prior - constrained to positive values.
    #[derive(Clone)]
    struct GammaPrior;

    impl Program<TestBackend> for GammaPrior {
        type Output = ();

        fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
            // Gamma is constrained to positive values
            let rate = ctx.sample("rate", &gamma(ctx.backend(), 2.0, 1.0))?;

            // Observe data that might push rate toward zero
            ctx.observe("obs", &normal(ctx.backend(), 0.1, 0.5), rate)?;

            Ok(())
        }
    }

    #[test]
    #[ignore = "Slow test"]
    fn test_hmc_beta_boundaries() {
        let backend = TestBackend::new();

        // Large step size to increase chance of boundary violations
        let config = HMCConfig::new().step_size(2.0).num_leapfrog_steps(10);

        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(1).warmup(100).samples(1000).seed(Some(42));

        let result = hmc.sample(&BetaPrior, &backend, &mcmc_config);

        match result {
            Ok(result) => {
                // Check all samples are in valid range [0,1]
                let mut violations = 0;
                for (i, sample) in result.samples.iter().enumerate() {
                    let p = sample[0];
                    if !(0.0..=1.0).contains(&p) {
                        violations += 1;
                        println!("Sample {} violates Beta constraint: p = {}", i, p);
                    }
                }

                assert_eq!(
                    violations, 0,
                    "Found {} samples outside [0,1] - HMC needs transform support",
                    violations
                );
            }
            Err(e) => {
                // HMC might fail due to numerical issues at boundaries
                panic!("HMC failed with constrained distribution: {:?}", e);
            }
        }
    }

    #[test]
    #[ignore = "Slow test"]
    fn test_hmc_gamma_positivity() {
        let backend = TestBackend::new();

        // Configuration that might cause negative proposals
        let config = HMCConfig::new().step_size(1.5).num_leapfrog_steps(20);

        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(1).warmup(100).samples(1000).seed(Some(123));

        let result = hmc.sample(&GammaPrior, &backend, &mcmc_config);

        match result {
            Ok(result) => {
                // Check all samples are positive
                let mut violations = 0;
                for (i, sample) in result.samples.iter().enumerate() {
                    let rate = sample[0];
                    if rate <= 0.0 {
                        violations += 1;
                        println!("Sample {} violates Gamma constraint: rate = {}", i, rate);
                    }
                }

                assert_eq!(
                    violations, 0,
                    "Found {} non-positive samples - HMC needs transform support",
                    violations
                );

                // Also check for numerical issues near zero
                let near_zero = result.samples.iter().filter(|s| s[0] < 0.01).count();

                println!("Samples very close to zero boundary: {}", near_zero);
            }
            Err(e) => {
                panic!("HMC failed with positive-constrained distribution: {:?}", e);
            }
        }
    }

    #[test]
    #[ignore = "Slow test"]
    fn test_hmc_boundary_efficiency() {
        // Test that HMC has poor efficiency near boundaries
        let backend = TestBackend::new();

        // Program with Beta pushed toward boundary
        #[derive(Clone)]
        struct BoundaryBeta;
        impl Program<TestBackend> for BoundaryBeta {
            type Output = ();

            fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
                // Start near boundary
                let p = ctx.sample("p", &beta(ctx.backend(), 0.5, 10.0))?; // Mean ≈ 0.048

                // Strong observation pushing toward 0
                ctx.observe("obs", &normal(ctx.backend(), 0.01, 0.01), p)?;

                Ok(())
            }
        }

        let config = HMCConfig::new().step_size(0.5).num_leapfrog_steps(10);

        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(1).warmup(200).samples(500).seed(Some(789));

        let result = hmc.sample(&BoundaryBeta, &backend, &mcmc_config).unwrap();

        // With transforms, HMC should work well even near boundaries
        // because it operates in unconstrained space
        println!("Acceptance rate near boundary: {}", result.diagnostics.acceptance_rate);

        assert!(
            result.diagnostics.acceptance_rate > 0.5,
            "Low acceptance rate {} suggests transforms aren't working properly",
            result.diagnostics.acceptance_rate
        );

        // Check how many samples are very close to boundary
        let near_boundary = result.samples.iter().filter(|s| s[0] < 0.02).count();

        println!(
            "Samples within 0.02 of boundary: {}/{}",
            near_boundary,
            result.samples.len()
        );
    }

    #[test]
    #[ignore = "Very slow test - runs 500 warmup + 2000 samples (takes ~85 seconds)"]
    fn test_hmc_transform_jacobian() {
        let backend = TestBackend::new();

        // Program where transform Jacobian matters
        #[derive(Clone)]
        struct TransformTest;
        impl Program<TestBackend> for TransformTest {
            type Output = ();

            fn call(&self, ctx: &mut Context<TestBackend>) -> Result<(), aleator::context::ContextError> {
                // Sample from Gamma - should use log transform
                let scale = ctx.sample("scale", &gamma(ctx.backend(), 3.0, 1.0))?;

                // Tight observation to test if Jacobian correction is applied
                ctx.observe("obs", &normal(ctx.backend(), 3.0, 0.1), scale)?;

                Ok(())
            }
        }

        let config = HMCConfig::new().step_size(0.01).num_leapfrog_steps(50);

        let hmc = HMC::new(config).unwrap();

        let mcmc_config = MCMCConfig::new().chains(2).warmup(500).samples(2000).seed(Some(456));

        let result = hmc.sample(&TransformTest, &backend, &mcmc_config).unwrap();

        // Without proper Jacobian, posterior will be biased
        let mean = result.samples.iter().map(|s| s[0]).sum::<f64>() / result.samples.len() as f64;
        let std = {
            let variance =
                result.samples.iter().map(|s| (s[0] - mean).powi(2)).sum::<f64>() / (result.samples.len() - 1) as f64;
            variance.sqrt()
        };

        println!("Posterior mean: {mean:.4}, std: {std:.4}");
        println!("Acceptance rate: {:.4}", result.diagnostics.acceptance_rate);

        // True posterior should be close to 3.0
        // Without Jacobian correction, it will be biased
        assert!(
            (mean - 3.0).abs() < 0.1,
            "Mean {mean} suggests missing Jacobian correction",
        );
    }
}
