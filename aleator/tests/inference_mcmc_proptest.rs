//! Property-based tests for MCMC algorithms.
//!
//! These tests verify mathematical invariants and properties that should hold
//! for any MCMC algorithm, regardless of specific parameter values.

use aleator::{
    beta,
    context::MCMCContext,
    gamma,
    inference::MCMCConfig,
    inference::mcmc::{MCMCSampler, MetropolisHastings},
    normal,
};
use aleator_core::backend::{NativeBackend, TensorOps};
use proptest::prelude::*;

/// Test that MCMC samples are always finite for valid inputs.
#[test]
fn test_mcmc_samples_always_finite() {
    proptest!(|(
        step_size in 0.001f64..1.0,
        mean in -10.0f64..10.0,
        std in 0.1f64..5.0,
        obs in -50.0f64..50.0
    )| {
        let mcmc = MetropolisHastings::new(step_size).unwrap();
        let config = MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(42));

        let result = mcmc.sample(|ctx: &mut MCMCContext<NativeBackend<f64>>| {
            let x = ctx.sample("x", &normal(ctx.backend(), mean, std))?;
            ctx.observe("obs", &normal(ctx.backend(), x.as_scalar(), 1.0), ctx.backend().scalar(obs))?;
            Ok(x.as_scalar())
        }, config);

        if let Ok(mcmc_result) = result {
            // All samples must be finite
            for &sample in &mcmc_result.samples {
                prop_assert!(sample.is_finite(), "Sample {} is not finite", sample);
            }

            // Diagnostics must be valid
            prop_assert!(mcmc_result.diagnostics.r_hat >= 1.0, "R-hat must be >= 1.0");
            prop_assert!(mcmc_result.diagnostics.ess >= 0.0, "ESS must be non-negative");
            prop_assert!(
                mcmc_result.diagnostics.acceptance_rate >= 0.0 &&
                mcmc_result.diagnostics.acceptance_rate <= 1.0,
                "Acceptance rate must be in [0,1]"
            );
        }
    });
}

/// Test that Beta distribution samples stay in [0,1] bounds.
#[test]
fn test_beta_samples_in_bounds() {
    proptest!(|(
        alpha in 0.1f64..5.0,
        beta_param in 0.1f64..5.0,
        step_size in 0.01f64..0.5
    )| {
        let mcmc = MetropolisHastings::new(step_size).unwrap();
        let config = MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(123));

        let result = mcmc.sample(|ctx: &mut MCMCContext<NativeBackend<f64>>| {
            let x = ctx.sample("x", &beta(ctx.backend(), alpha, beta_param))?;
            Ok(x.as_scalar())
        }, config);

        if let Ok(mcmc_result) = result {
            for &sample in &mcmc_result.samples {
                prop_assert!((0.0..=1.0).contains(&sample),
                    "Beta sample {} not in [0,1]", sample);
            }
        }
    });
}

/// Test that Gamma distribution samples are positive.
#[test]
fn test_gamma_samples_positive() {
    proptest!(|(
        shape in 0.1f64..5.0,
        rate in 0.1f64..5.0,
        step_size in 0.01f64..0.5
    )| {
        let mcmc = MetropolisHastings::new(step_size).unwrap();
        let config = MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(456));

        let result = mcmc.sample(|ctx: &mut MCMCContext<NativeBackend<f64>>| {
            let x = ctx.sample("x", &gamma(ctx.backend(), shape, rate))?;
            Ok(x.as_scalar())
        }, config);

        if let Ok(mcmc_result) = result {
            for &sample in &mcmc_result.samples {
                prop_assert!(sample > 0.0, "Gamma sample {} not positive", sample);
            }
        }
    });
}

/// Test that MCMC with multiple chains produces consistent results.
#[test]
fn test_multi_chain_consistency() {
    proptest!(|(
        chains in 2usize..6,
        step_size in 0.05f64..0.5
    )| {
        let mcmc = MetropolisHastings::new(step_size).unwrap();
        let config = MCMCConfig::new()
            .chains(chains)
            .warmup(100)
            .samples(200)
            .seed(Some(789));

        let result = mcmc.sample(|ctx: &mut MCMCContext<NativeBackend<f64>>| {
            let x = ctx.sample("x", &normal(ctx.backend(), 0.0, 1.0))?;
            Ok(x.as_scalar())
        }, config);

        if let Ok(mcmc_result) = result {
            // Should have samples from all chains
            prop_assert_eq!(mcmc_result.chains.len(), chains);

            // Each chain should have the expected number of samples
            let expected_samples_per_chain = 200; // samples parameter
            for (i, chain) in mcmc_result.chains.iter().enumerate() {
                prop_assert_eq!(chain.len(), expected_samples_per_chain,
                    "Chain {} has wrong length", i);
            }

            // Total samples should equal sum of chain samples
            #[allow(clippy::arithmetic_side_effects)]
            let total_expected = chains * expected_samples_per_chain;
            prop_assert_eq!(mcmc_result.samples.len(), total_expected);
        }
    });
}

/// Test that step size affects acceptance rate in expected direction.
#[test]
fn test_step_size_acceptance_relationship() {
    let small_step = 0.01;
    let large_step = 1.0;

    let config = MCMCConfig::new().chains(1).warmup(50).samples(500).seed(Some(42));

    let simple_model = |ctx: &mut MCMCContext<NativeBackend<f64>>| {
        let x = ctx.sample("x", &normal(ctx.backend(), 0.0, 1.0))?;
        Ok(x.as_scalar())
    };

    let small_mcmc = MetropolisHastings::new(small_step).unwrap();
    let large_mcmc = MetropolisHastings::new(large_step).unwrap();

    let small_result = small_mcmc.sample(simple_model, config.clone()).unwrap();
    let large_result = large_mcmc.sample(simple_model, config).unwrap();

    // Small steps should generally have higher acceptance rate
    // (though this is probabilistic, so we allow some tolerance)
    assert!(
        small_result.diagnostics.acceptance_rate >= large_result.diagnostics.acceptance_rate - 0.1,
        "Small step acceptance ({:.3}) should be >= large step acceptance ({:.3}) - 0.1",
        small_result.diagnostics.acceptance_rate,
        large_result.diagnostics.acceptance_rate
    );
}

/// Test that MCMC diagnostics satisfy mathematical constraints.
#[test]
fn test_diagnostics_mathematical_constraints() {
    proptest!(|(step_size in 0.01f64..1.0)| {
        let mcmc = MetropolisHastings::new(step_size).unwrap();
        let config = MCMCConfig::new()
            .chains(2)
            .warmup(100)
            .samples(200)
            .seed(Some(999));

        let result = mcmc.sample(|ctx: &mut MCMCContext<NativeBackend<f64>>| {
            let x = ctx.sample("x", &normal(ctx.backend(), 0.0, 1.0))?;
            Ok(x.as_scalar())
        }, config);

        if let Ok(mcmc_result) = result {
            let diag = &mcmc_result.diagnostics;

            // R-hat must be >= 1.0 (mathematical constraint)
            prop_assert!(diag.r_hat >= 1.0, "R-hat = {} < 1.0", diag.r_hat);

            // ESS must be positive and <= total samples
            prop_assert!(diag.ess > 0.0, "ESS = {} <= 0", diag.ess);
            #[allow(clippy::cast_precision_loss)]
            {
                prop_assert!(diag.ess <= mcmc_result.samples.len() as f64 + 1.0,
                    "ESS = {} > total samples = {}", diag.ess, mcmc_result.samples.len());
            }

            // Acceptance rate in [0, 1]
            prop_assert!(diag.acceptance_rate >= 0.0 && diag.acceptance_rate <= 1.0,
                "Acceptance rate = {} not in [0,1]", diag.acceptance_rate);

            // ESS per second should be reasonable
            prop_assert!(diag.ess_per_second >= 0.0, "ESS/sec = {} < 0", diag.ess_per_second);
        }
    });
}

proptest! {
    /// Test that validation catches common configuration errors.
    #[test]
    fn test_config_validation_catches_errors(
        chains in 0usize..10,
        warmup in 0usize..100,
        samples in 0usize..100,
        thin in 0usize..10
    ) {
        let config = MCMCConfig::new()
            .chains(chains)
            .warmup(warmup)
            .samples(samples)
            .thin(thin);

        let validation_result = config.validate();

        // Should fail if any parameter is 0
        if chains == 0 || warmup == 0 || samples == 0 || thin == 0 {
            prop_assert!(validation_result.is_err(),
                "Config validation should fail for chains={}, warmup={}, samples={}, thin={}",
                chains, warmup, samples, thin);
        } else {
            prop_assert!(validation_result.is_ok(),
                "Config validation should pass for chains={}, warmup={}, samples={}, thin={}",
                chains, warmup, samples, thin);
        }
    }
}

proptest! {
    /// Test that MetropolisHastings constructor validates step size.
    #[test]
    fn test_mh_constructor_validation(step_size: f64) {
        let result = MetropolisHastings::new(step_size);

        if step_size.is_finite() && step_size > 0.0 {
            prop_assert!(result.is_ok(), "Should accept valid step size {}", step_size);
        } else {
            prop_assert!(result.is_err(), "Should reject invalid step size {}", step_size);
        }
    }
}
