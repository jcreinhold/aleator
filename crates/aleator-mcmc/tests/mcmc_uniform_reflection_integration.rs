//! Tests for uniform distribution reflection in MCMC proposals.
//!
//! These tests verify that the reflection scheme for uniform distributions
//! preserves detailed balance and produces correct samples.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_core::distributions::uniform;
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};

/// Test that uniform reflection produces samples within bounds.
#[test]
fn test_uniform_reflection_bounds() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Sample from uniform with specific bounds
        let theta = ctx.sample("theta", &uniform(2.0, 5.0))?;
        // Simple likelihood to create some structure
        ctx.observe("obs", &uniform(theta - 0.5, theta + 0.5), 3.5)?;
        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(500)
        .with_samples(1000)
        .with_seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    // All samples should be within [2, 5]
    for &sample in result.samples() {
        assert!((2.0..=5.0).contains(&sample), "Sample {sample} is out of bounds [2, 5]");
    }

    // Check parameter-specific samples too
    let theta_samples = result.get_parameter_samples("theta").unwrap();
    for &value in theta_samples {
        assert!(
            (2.0..=5.0).contains(&value),
            "Theta sample {value} is out of bounds [2, 5]"
        );
    }
}

/// Test that reflection preserves detailed balance.
///
/// We test this by sampling from a uniform prior with no observations.
/// The samples should be uniformly distributed within the bounds.
#[test]
fn test_uniform_reflection_detailed_balance() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Just a uniform prior, no observations
        let u = ctx.sample("u", &uniform(0.0, 1.0))?;
        Ok(u)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .with_chains(4)
        .with_warmup(1000)
        .with_samples(2000)
        .with_seed(Some(12345));

    let result = mcmc.sample(model, config).unwrap();
    let samples = result.get_parameter_samples("u").unwrap();

    // Debug: print some sample statistics
    let min_sample = samples.iter().min_by(|a, b| a.partial_cmp(b).unwrap()).unwrap();
    let max_sample = samples.iter().max_by(|a, b| a.partial_cmp(b).unwrap()).unwrap();
    let mean_sample = samples.iter().sum::<f64>() / samples.len() as f64;
    println!(
        "Sample stats: min={}, max={}, mean={}, n={}",
        min_sample,
        max_sample,
        mean_sample,
        samples.len()
    );

    // Check that samples are uniformly distributed
    // Divide [0, 1] into bins and check counts
    let n_bins = 10;
    let mut bin_counts = vec![0; n_bins];

    for &sample in samples {
        let bin = ((sample * n_bins as f64).floor() as usize).min(n_bins - 1);
        bin_counts[bin] += 1;
    }

    // With 8000 samples (2000 × 4 chains), expect ~800 per bin
    let expected_per_bin = samples.len() as f64 / n_bins as f64;

    // Chi-squared test would be more rigorous, but for simplicity
    // we just check that no bin deviates too much (within 20%)
    for (i, &count) in bin_counts.iter().enumerate() {
        let deviation = (f64::from(count) - expected_per_bin).abs() / expected_per_bin;
        assert!(
            deviation < 0.2,
            "Bin {} has count {} (expected ~{:.0}), deviation {:.2}%",
            i,
            count,
            expected_per_bin,
            deviation * 100.0
        );
    }
}

/// Test uniform with very narrow bounds.
#[test]
fn test_uniform_narrow_bounds() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Very narrow uniform
        let x = ctx.sample("x", &uniform(0.49, 0.51))?;
        Ok(x)
    };

    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(200)
        .with_samples(500)
        .with_seed(Some(999));

    let result = mcmc.sample(model, config).unwrap();

    // All samples should be within the narrow bounds
    for &sample in result.samples() {
        assert!(
            (0.49..=0.51).contains(&sample),
            "Sample {sample} is out of narrow bounds [0.49, 0.51]"
        );
    }

    // Verify we get good mixing even with narrow bounds
    let x_samples = result.get_parameter_samples("x").unwrap();
    let mean = x_samples.iter().sum::<f64>() / x_samples.len() as f64;
    assert!(
        (mean - 0.5).abs() < 0.005,
        "Mean {mean} should be close to 0.5 (within 0.005)"
    );
}

/// Test multiple uniform parameters.
#[test]
fn test_multiple_uniform_parameters() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let a = ctx.sample("a", &uniform(0.0, 1.0))?;
        let b = ctx.sample("b", &uniform(2.0, 3.0))?;
        let c = ctx.sample("c", &uniform(-1.0, 1.0))?;

        // Create some correlation
        let sum = a + b + c;
        ctx.observe("obs", &uniform(sum - 0.1, sum + 0.1), 2.5)?;

        Ok(sum)
    };

    let mcmc = MetropolisHastings::new(0.2).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(500)
        .with_samples(1000)
        .with_seed(Some(7777));

    let result = mcmc.sample(model, config).unwrap();

    // Check bounds for each parameter
    let a_samples = result.get_parameter_samples("a").unwrap();
    let b_samples = result.get_parameter_samples("b").unwrap();
    let c_samples = result.get_parameter_samples("c").unwrap();

    for &a in a_samples {
        assert!((0.0..=1.0).contains(&a), "Parameter a out of bounds: {a}");
    }

    for &b in b_samples {
        assert!((2.0..=3.0).contains(&b), "Parameter b out of bounds: {b}");
    }

    for &c in c_samples {
        assert!((-1.0..=1.0).contains(&c), "Parameter c out of bounds: {c}");
    }
}

/// Test edge case: uniform at boundaries.
#[test]
fn test_uniform_at_boundaries() {
    // Test that proposals near boundaries work correctly
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let u = ctx.sample("u", &uniform(0.0, 1.0))?;
        // Strong likelihood near boundary
        let distance_from_boundary = u.min(1.0 - u);
        ctx.observe("obs", &uniform(0.0, distance_from_boundary + 0.01), 0.005)?;
        Ok(u)
    };

    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(500)
        .with_samples(1000)
        .with_seed(Some(555));

    let result = mcmc.sample(model, config).unwrap();

    // All samples should still be within bounds
    let u_samples = result.get_parameter_samples("u").unwrap();
    for &u in u_samples {
        assert!((0.0..=1.0).contains(&u), "Boundary sample {u} is out of bounds [0, 1]");
    }

    // Most samples should be near boundaries (within 0.1)
    let near_boundary_count = u_samples.iter().filter(|&&u| !(0.1..=0.9).contains(&u)).count();

    let fraction_near_boundary = near_boundary_count as f64 / u_samples.len() as f64;
    assert!(
        fraction_near_boundary > 0.6,
        "Expected most samples near boundaries (>60%), got {:.1}%",
        fraction_near_boundary * 100.0
    );
}
