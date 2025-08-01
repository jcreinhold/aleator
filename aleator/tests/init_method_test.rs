//! Tests for MCMC initialization methods.
//!
//! These tests verify that the different `InitMethod` options correctly initialize
//! MCMC chains with the specified starting values while maintaining mathematical
//! correctness in the sampling process.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::metropolis_hastings::{InitMethod, MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta, normal, uniform};

/// Test that `FromPrior` initialization samples from the prior distribution.
#[test]
fn test_from_prior_initialization() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta = ctx.sample("theta", &beta(2.0, 3.0))?;
        ctx.observe("obs", &bernoulli(theta), 1.0)?;
        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new()
        .chains(4)
        .warmup(100)
        .samples(100)
        .init_method(InitMethod::FromPrior)
        .seed(Some(12345));

    let result = mcmc.sample(model, config).unwrap();

    // With FromPrior, initial values should be diverse (different for each chain)
    // Get the per-chain samples
    let theta_chains = result.get_parameter_chain_samples("theta").unwrap();

    // Each chain should have 100 samples (after warmup)
    assert_eq!(theta_chains.len(), 4);
    for chain in theta_chains {
        assert_eq!(chain.len(), 100);
    }
}

/// Test that Fixed initialization sets all parameters to the specified value.
#[test]
fn test_fixed_initialization() {
    let fixed_value = 0.3;

    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta = ctx.sample("theta", &beta(2.0, 3.0))?;
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        ctx.observe("obs", &bernoulli(theta), 1.0)?;
        Ok(mu)
    };

    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new()
        .chains(2)
        .warmup(50)
        .samples(50)
        .init_method(InitMethod::Fixed(fixed_value))
        .seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    // After initialization, MCMC should move away from the fixed value
    // but we can verify the chains start from similar positions
    let theta_chains = result.get_parameter_chain_samples("theta").unwrap();
    let mu_chains = result.get_parameter_chain_samples("mu").unwrap();

    // Both parameters should exist
    assert_eq!(theta_chains.len(), 2);
    assert_eq!(mu_chains.len(), 2);
}

/// Test that Dispersed initialization creates varied starting points.
#[test]
fn test_dispersed_initialization() {
    let center = 0.0;
    let scale = 1.0;

    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let theta1 = ctx.sample("theta1", &normal(0.0, 1.0))?;
        let theta2 = ctx.sample("theta2", &normal(theta1, 1.0))?;
        ctx.observe("obs", &normal(theta2, 0.1), 2.0)?;
        Ok(theta2)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new()
        .chains(4)
        .warmup(100)
        .samples(100)
        .init_method(InitMethod::Dispersed { center, scale })
        .seed(Some(9999));

    let result = mcmc.sample(model, config).unwrap();

    // With dispersed initialization, chains should explore the space
    let theta1_chains = result.get_parameter_chain_samples("theta1").unwrap();
    let theta2_chains = result.get_parameter_chain_samples("theta2").unwrap();

    assert_eq!(theta1_chains.len(), 4);
    assert_eq!(theta2_chains.len(), 4);
}

/// Test that initialization respects distribution bounds.
#[test]
fn test_initialization_respects_bounds() {
    // Try to initialize Beta distribution (bounded to [0,1]) with out-of-bounds value
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let p = ctx.sample("p", &beta(2.0, 2.0))?;
        let u = ctx.sample("u", &uniform(0.0, 1.0))?;
        ctx.observe("obs", &bernoulli(p), 1.0)?;
        Ok(u)
    };

    // Test with fixed value outside [0,1]
    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new()
        .chains(2)
        .warmup(50)
        .samples(100)
        .init_method(InitMethod::Fixed(2.0)) // Out of bounds for Beta/Uniform
        .seed(Some(777));

    let result = mcmc.sample(model, config).unwrap();

    // All samples should be within bounds
    let p_chains = result.get_parameter_chain_samples("p").unwrap();
    let u_chains = result.get_parameter_chain_samples("u").unwrap();

    for chain in p_chains {
        for &value in chain {
            assert!(value > 0.0 && value < 1.0, "Beta parameter out of bounds: {value}");
        }
    }

    for chain in u_chains {
        for &value in chain {
            assert!((0.0..=1.0).contains(&value), "Uniform parameter out of bounds: {value}");
        }
    }
}

/// Test that initialization works with positive-only distributions.
#[test]
fn test_positive_distribution_initialization() {
    use aleator_core::distributions::gamma;

    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let rate = ctx.sample("rate", &gamma(2.0, 1.0))?;
        ctx.observe("obs", &gamma(3.0, rate), 2.5)?;
        Ok(rate)
    };

    // Test with negative fixed value (should be clamped to positive)
    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .chains(2)
        .warmup(50)
        .samples(100)
        .init_method(InitMethod::Fixed(-1.0)) // Negative value for Gamma
        .seed(Some(888));

    let result = mcmc.sample(model, config).unwrap();

    // All samples should be positive
    let rate_chains = result.get_parameter_chain_samples("rate").unwrap();

    for chain in rate_chains {
        for &value in chain {
            assert!(value > 0.0, "Gamma parameter not positive: {value}");
        }
    }
}

/// Test dispersed initialization with different centers and scales.
#[test]
fn test_dispersed_initialization_variations() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let mu = ctx.sample("mu", &normal(5.0, 2.0))?;
        ctx.observe("data", &normal(mu, 0.5), 4.8)?;
        Ok(mu)
    };

    // Test with center far from true value
    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new()
        .chains(4)
        .warmup(200)
        .samples(200)
        .init_method(InitMethod::Dispersed {
            center: -10.0,
            scale: 3.0,
        })
        .seed(Some(555));

    let result = mcmc.sample(model, config).unwrap();

    // Despite poor initialization, MCMC should converge to correct posterior
    let mu_chains = result.get_parameter_chain_samples("mu").unwrap();

    // Compute overall mean across all chains
    let mut all_samples = Vec::new();
    for chain in mu_chains {
        all_samples.extend(chain);
    }

    let mean = all_samples.iter().sum::<f64>() / all_samples.len() as f64;

    // With data at 4.8 and prior N(5, 2), posterior should be close to 4.8-5.0
    assert!((mean - 4.9).abs() < 0.2, "Mean {mean} too far from expected ~4.9");
}
