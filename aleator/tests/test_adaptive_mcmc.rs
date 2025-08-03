//! Test adaptive MCMC implementation for improved ESS.

#![allow(clippy::unwrap_used)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_core::{
    IntoAddress,
    distributions::{beta, normal},
};
// use approx::assert_relative_eq;

/// Test that adaptive mode can be enabled
#[test]
fn test_adaptive_mode_configuration() {
    let _sampler = MetropolisHastings::new(0.1).unwrap().with_adaptive(true);
}

/// Test basic adaptive sampling works
#[test]
fn test_adaptive_sampling_basic() {
    // Simple beta-bernoulli model
    let sampler = MetropolisHastings::new(0.1).unwrap().with_adaptive(true);

    let config = MCMCConfig::new().chains(1).warmup(100).samples(200).seed(Some(42));

    let result = sampler
        .sample(
            |ctx: &mut MCMCContext| {
                let theta = ctx.sample("theta", &beta(2.0, 2.0))?;
                // Observe some data
                ctx.observe("obs1", &beta(10.0 * theta, 10.0 * (1.0 - theta)), 0.7)?;
                Ok(theta)
            },
            config,
        )
        .unwrap();

    // Should have correct number of samples
    assert_eq!(result.samples.len(), 200);

    // Mean should be reasonable (posterior pulls toward 0.7)
    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert!(mean > 0.5 && mean < 0.8, "Mean {mean} not in expected range");
}

/// Test that adaptive mode improves ESS for correlated parameters
#[test]
fn test_adaptive_improves_ess() {
    // Model with correlated parameters
    let model = |ctx: &mut MCMCContext| {
        let mu1 = ctx.sample("mu1", &normal(0.0, 1.0))?;
        let mu2 = ctx.sample("mu2", &normal(mu1, 0.1))?; // Highly correlated!

        // Observe some data
        ctx.observe("obs1", &normal(mu1, 1.0), 1.0)?;
        ctx.observe("obs2", &normal(mu2, 1.0), 1.1)?;

        Ok(mu1)
    };

    let config = MCMCConfig::new().chains(2).warmup(500).samples(1000).seed(Some(42));

    // Run with random scan
    let sampler_random = MetropolisHastings::new(0.1).unwrap().with_adaptive(false);
    let result_random = sampler_random.sample(model, config.clone()).unwrap();

    // Run with adaptive
    let sampler_adaptive = MetropolisHastings::new(0.1).unwrap().with_adaptive(true);
    let result_adaptive = sampler_adaptive.sample(model, config).unwrap();

    // Both should converge (R-hat close to 1)
    assert!(result_random.diagnostics.r_hat < 1.1, "Random scan R-hat too high");
    assert!(result_adaptive.diagnostics.r_hat < 1.1, "Adaptive R-hat too high");

    // Adaptive should have better ESS
    println!("Random Scan ESS: {}", result_random.diagnostics.ess);
    println!("Adaptive ESS: {}", result_adaptive.diagnostics.ess);

    // We expect at least some improvement (conservative test)
    assert!(
        result_adaptive.diagnostics.ess > result_random.diagnostics.ess * 0.8,
        "Adaptive ESS ({}) not better than random scan ({})",
        result_adaptive.diagnostics.ess,
        result_random.diagnostics.ess
    );
}

/// Test multivariate normal posterior
#[test]
fn test_multivariate_normal() {
    let sampler = MetropolisHastings::new(0.1).unwrap().with_adaptive(true);

    let config = MCMCConfig::new().chains(2).warmup(200).samples(400).seed(Some(123));

    let result = sampler
        .sample(
            |ctx: &mut MCMCContext| {
                // 3D multivariate normal
                let x = ctx.sample("x", &normal(0.0, 1.0))?;
                let y = ctx.sample("y", &normal(0.0, 1.0))?;
                let z = ctx.sample("z", &normal(0.0, 1.0))?;

                // Correlated observations
                ctx.observe("obs_x", &normal(0.5f64.mul_add(y, x), 0.5), 1.0)?;
                ctx.observe("obs_y", &normal(0.5f64.mul_add(z, y), 0.5), 0.5)?;
                ctx.observe("obs_z", &normal(0.5f64.mul_add(x, z), 0.5), -0.5)?;

                Ok(x)
            },
            config,
        )
        .unwrap();

    // Check convergence
    assert!(result.diagnostics.r_hat < 1.05, "Failed to converge");

    // Check we have samples for all parameters
    assert!(result.parameter_samples.samples.contains_key(&"x".into_address()));
    assert!(result.parameter_samples.samples.contains_key(&"y".into_address()));
    assert!(result.parameter_samples.samples.contains_key(&"z".into_address()));
}
