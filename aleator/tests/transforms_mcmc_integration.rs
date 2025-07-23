//! Integration tests for parameter transforms with MCMC.

use aleator::context::MCMCContext;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator::inference::{InferenceError, MCMCConfig};
use aleator_core::backend::{NativeBackend, TensorOps};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};
use approx::assert_relative_eq;

/// Test that Beta parameters stay in bounds during MCMC.
#[test]
fn test_beta_transform_bounds() -> Result<(), InferenceError> {
    let mcmc = MetropolisHastings::new(0.5)?;
    let config = MCMCConfig::new().chains(2).warmup(1000).samples(2000).seed(Some(42));

    let result = mcmc.sample(
        |ctx: &mut MCMCContext<NativeBackend<f64>>| {
            // Sample from Beta near boundaries
            let p = ctx.sample("p", &beta(ctx.backend(), 0.5, 0.5))?;

            // This would fail without transforms if p gets too close to 0 or 1
            ctx.observe(
                "obs",
                &bernoulli(ctx.backend(), p.as_scalar()),
                ctx.backend().scalar(1.0),
            )?;

            Ok(p.as_scalar())
        },
        config,
    )?;

    // Verify all samples are in (0, 1)
    for &sample in &result.samples {
        assert!(sample > 0.0 && sample < 1.0, "Beta sample {sample} out of bounds");
    }

    // Check convergence
    assert!(
        result.diagnostics.r_hat < 1.1,
        "Poor convergence: R-hat = {}",
        result.diagnostics.r_hat
    );

    Ok(())
}

/// Test that Gamma parameters stay positive during MCMC.
#[test]
fn test_gamma_transform_positivity() -> Result<(), InferenceError> {
    let mcmc = MetropolisHastings::new(0.3)?;
    let config = MCMCConfig::new().chains(2).warmup(1000).samples(2000).seed(Some(43));

    let result = mcmc.sample(
        |ctx: &mut MCMCContext<NativeBackend<f64>>| {
            // Sample from Gamma with low shape parameter (more extreme values)
            let rate = ctx.sample("rate", &gamma(ctx.backend(), 0.5, 1.0))?;

            // Observe some Normal data with precision = rate
            // (This avoids creating a Gamma distribution with the sampled rate parameter)
            let precision = rate.as_scalar();
            let std_dev = (1.0 / precision.sqrt()).max(0.01); // Ensure positive std dev
            ctx.observe("obs", &normal(ctx.backend(), 0.0, std_dev), ctx.backend().scalar(0.5))?;

            Ok(rate.as_scalar())
        },
        config,
    )?;

    // Verify all samples are positive
    for &sample in &result.samples {
        assert!(sample > 0.0, "Gamma sample {sample} is not positive");
    }

    Ok(())
}

/// Test extreme Beta values near boundaries.
#[test]
fn test_beta_extreme_values() -> Result<(), InferenceError> {
    let mcmc = MetropolisHastings::new(0.1)?;
    let config = MCMCConfig::new().chains(1).warmup(500).samples(1000).seed(Some(44));

    // Test with Beta that concentrates near 0
    let result = mcmc.sample(
        |ctx: &mut MCMCContext<NativeBackend<f64>>| {
            let p = ctx.sample("p", &beta(ctx.backend(), 0.1, 10.0))?;
            Ok(p.as_scalar())
        },
        config.clone(),
    )?;

    let mean_near_zero = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert!(mean_near_zero < 0.10, "Mean should be near 0, got {mean_near_zero}");

    // Test with Beta that concentrates near 1
    let result = mcmc.sample(
        |ctx: &mut MCMCContext<NativeBackend<f64>>| {
            let p = ctx.sample("p", &beta(ctx.backend(), 10.0, 0.1))?;
            Ok(p.as_scalar())
        },
        config,
    )?;

    let mean_near_one = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert!(mean_near_one > 0.85, "Mean should be near 1, got {mean_near_one}");

    Ok(())
}

/// Test mixed constrained and unconstrained parameters.
#[test]
fn test_mixed_parameter_types() -> Result<(), InferenceError> {
    let mcmc = MetropolisHastings::new(0.2)?;
    let config = MCMCConfig::new().chains(2).warmup(1000).samples(2000).seed(Some(45));

    // This test currently only samples one parameter at a time,
    // but verifies that different constraint types work

    // Test Beta parameter
    let beta_result = mcmc.sample(
        |ctx: &mut MCMCContext<NativeBackend<f64>>| {
            let p = ctx.sample("p", &beta(ctx.backend(), 2.0, 2.0))?;
            Ok(p.as_scalar())
        },
        config.clone(),
    )?;

    // Test Normal parameter (unconstrained)
    let normal_result = mcmc.sample(
        |ctx: &mut MCMCContext<NativeBackend<f64>>| {
            let mu = ctx.sample("mu", &normal(ctx.backend(), 0.0, 1.0))?;
            Ok(mu.as_scalar())
        },
        config.clone(),
    )?;

    // Test Gamma parameter
    let gamma_result = mcmc.sample(
        |ctx: &mut MCMCContext<NativeBackend<f64>>| {
            let rate = ctx.sample("rate", &gamma(ctx.backend(), 2.0, 1.0))?;
            Ok(rate.as_scalar())
        },
        config,
    )?;

    // Verify each parameter type maintains its constraints
    for &p in &beta_result.samples {
        assert!(p > 0.0 && p < 1.0);
    }

    // Normal can be any real number
    assert!(normal_result.samples.iter().any(|&x| x < 0.0));
    assert!(normal_result.samples.iter().any(|&x| x > 0.0));

    for &r in &gamma_result.samples {
        assert!(r > 0.0);
    }

    Ok(())
}

/// Test that transform preserves the correct posterior distribution.
#[test]
fn test_transform_preserves_posterior() -> Result<(), InferenceError> {
    let mcmc = MetropolisHastings::new(0.15)?;
    let config = MCMCConfig::new().chains(4).warmup(2000).samples(5000).seed(Some(46));

    // Beta-Binomial conjugate model
    // Prior: Beta(2, 2)
    // Data: 3 successes, 7 failures
    // Posterior: Beta(2+3, 2+7) = Beta(5, 9)
    let result = mcmc.sample(
        |ctx: &mut MCMCContext<NativeBackend<f64>>| {
            let p = ctx.sample("p", &beta(ctx.backend(), 2.0, 2.0))?;

            // 3 successes
            for i in 0..3 {
                ctx.observe(
                    format!("success_{i}"),
                    &bernoulli(ctx.backend(), p.as_scalar()),
                    ctx.backend().scalar(1.0),
                )?;
            }

            // 7 failures
            for i in 0..7 {
                ctx.observe(
                    format!("failure_{i}"),
                    &bernoulli(ctx.backend(), p.as_scalar()),
                    ctx.backend().scalar(0.0),
                )?;
            }

            Ok(p.as_scalar())
        },
        config,
    )?;

    // Analytical posterior: Beta(5, 9)
    // Mean = 5 / (5 + 9) = 5/14 ≈ 0.357
    // Variance = (5 * 9) / ((5 + 9)^2 * (5 + 9 + 1)) = 45 / (196 * 15) ≈ 0.0153
    let expected_mean = 5.0 / 14.0;
    let expected_var = (5.0 * 9.0) / (14.0 * 14.0 * 15.0);

    let sample_mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    let sample_var =
        result.samples.iter().map(|&x| (x - sample_mean).powi(2)).sum::<f64>() / (result.samples.len() - 1) as f64;

    assert_relative_eq!(sample_mean, expected_mean, epsilon = 0.02);
    assert_relative_eq!(sample_var, expected_var, epsilon = 0.004);

    Ok(())
}
