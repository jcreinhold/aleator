//! Integration test for `HalfCauchy` distribution in MCMC
//!
//! Tests the `HalfCauchy` distribution as a heavy-tailed prior for scale
//! parameters in hierarchical Bayesian models.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::{half_cauchy, normal};
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_model::ContextError;

/// Test `HalfCauchy` as prior for scale parameter estimation
#[test]
fn test_half_cauchy_scale_estimation() {
    // Model: data ~ N(0, σ), σ ~ HalfCauchy(1)
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Prior on standard deviation: HalfCauchy(1)
        let std_dev = ctx.sample("std_dev", &half_cauchy(1.0))?;

        // Observe data with true std dev ≈ 2
        let data = [1.5, -2.8, 3.2, -1.3, 2.7, -3.9, 1.4, -0.8];

        for (i, &obs) in data.iter().enumerate() {
            ctx.observe(("data", i), &normal(0.0, std_dev), obs)?;
        }

        Ok(std_dev)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(500)
        .with_samples(1000)
        .with_seed(Some(42));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    // Check we got the right number of samples
    assert_eq!(result.samples().len(), 2000); // 2 chains × 1000 samples

    // All std_dev samples should be positive
    for &sample in result.samples() {
        assert!(sample > 0.0, "Standard deviation must be positive");
    }

    // The posterior should concentrate around the empirical std dev
    let posterior_mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;

    // Calculate empirical standard deviation of the data
    let data = [1.5, -2.8, 3.2, -1.3, 2.7, -3.9, 1.4, -0.8];
    let data_mean = data.iter().sum::<f64>() / data.len() as f64;
    let empirical_std: f64 = (data.iter().map(|x| (x - data_mean).powi(2)).sum::<f64>() / data.len() as f64).sqrt();

    // Posterior should be influenced by both prior and data
    assert!(
        posterior_mean > 1.0 && posterior_mean < 4.0,
        "Posterior mean {posterior_mean} should be reasonable (empirical std: {empirical_std})"
    );
}

/// Test hierarchical model with `HalfCauchy` hyperprior
#[test]
fn test_half_cauchy_hierarchical_model() {
    // Hierarchical model with HalfCauchy prior on group-level variance
    // σ_group ~ HalfCauchy(2.5)  (group-level std dev)
    // yᵢ ~ N(0, σ_group)  (observations)

    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Prior on group-level standard deviation
        let group_std = ctx.sample("group_std", &half_cauchy(2.5))?;

        // Observe multiple data points from different groups
        let data = [0.5, -1.2, 2.3, -0.7, 1.8, -2.1, 0.9, -1.5];
        for (i, &obs) in data.iter().enumerate() {
            ctx.observe(("data", i), &normal(0.0, group_std), obs)?;
        }

        Ok(group_std)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(300)
        .with_samples(500)
        .with_seed(Some(123));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    // Check basic properties
    assert_eq!(result.samples().len(), 1000); // 2 chains × 500 samples

    // All samples should be positive
    for &sample in result.samples() {
        assert!(sample > 0.0, "Standard deviation must be positive");
    }

    // Check convergence
    assert!(
        result.r_hat() < 1.2,
        "R-hat {} indicates poor convergence",
        result.r_hat()
    );

    // Check that posterior is reasonable
    let posterior_mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
    assert!(
        posterior_mean > 0.5 && posterior_mean < 5.0,
        "Posterior mean {posterior_mean} should be reasonable"
    );
}

/// Test `HalfCauchy` vs normal prior comparison
#[test]
fn test_half_cauchy_robustness() {
    // Model with potential outliers - HalfCauchy should be more robust
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Use HalfCauchy(1) as a robust prior
        let scale = ctx.sample("scale", &half_cauchy(1.0))?;

        // Data with outliers
        let data = [0.1, 0.2, -0.1, 0.3, 10.0, -0.2, 0.1, -0.3]; // 10.0 is an outlier

        for (i, &obs) in data.iter().enumerate() {
            ctx.observe(("data", i), &normal(0.0, scale), obs)?;
        }

        Ok(scale)
    };

    let mcmc = MetropolisHastings::new(0.2).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(200)
        .with_samples(500)
        .with_seed(Some(456));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    // HalfCauchy prior should allow for larger scale values to accommodate the outlier
    let posterior_mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;

    // With the outlier, the scale should be pulled higher
    assert!(
        posterior_mean > 1.0,
        "Posterior mean {posterior_mean} should accommodate outlier"
    );

    // Check for heavy tail behavior - some samples should be quite large
    let max_sample = result.samples().iter().fold(0.0f64, |a, &b| a.max(b));
    assert!(max_sample > 5.0, "Max sample {max_sample} shows heavy-tail behavior");
}

/// Test numerical stability of `HalfCauchy` in MCMC
#[test]
fn test_half_cauchy_mcmc_stability() {
    // Test with small scale parameter
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Very small scale HalfCauchy prior
        let scale = ctx.sample("scale", &half_cauchy(0.1))?;

        // Weak likelihood
        ctx.observe("obs", &normal(0.0, scale), 0.05)?;

        Ok(scale)
    };

    let mcmc = MetropolisHastings::new(0.05).unwrap(); // Small step size for concentrated prior
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(100)
        .with_samples(200)
        .with_seed(Some(789));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    // All samples should be positive and finite
    for &sample in result.samples() {
        assert!(
            sample > 0.0 && sample.is_finite(),
            "Sample {sample} must be positive and finite"
        );
    }

    // Samples should be concentrated near small values
    let mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
    assert!(mean < 1.0, "Mean {mean} should be small with small-scale prior");
}

/// Test `HalfCauchy` in a more complex hierarchical model
#[test]
fn test_half_cauchy_complex_hierarchy() {
    // Test HalfCauchy as hyperprior for total variance
    // τ_total ~ HalfCauchy(2)  (total standard deviation)
    // yᵢ ~ N(0, τ_total)

    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Total standard deviation with HalfCauchy prior
        let total_std = ctx.sample("total_std", &half_cauchy(2.0))?;

        // Simulated hierarchical data
        let data = [
            0.5, -0.8, 1.2, // Group 1
            -0.3, 0.7, -0.9, // Group 2
            1.4, -1.1, 0.6, // Group 3
        ];

        for (i, &obs) in data.iter().enumerate() {
            ctx.observe(("data", i), &normal(0.0, total_std), obs)?;
        }

        Ok(total_std)
    };

    let mcmc = MetropolisHastings::new(0.2).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(300)
        .with_samples(400)
        .with_seed(Some(321));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    // All samples should be positive
    for &sample in result.samples() {
        assert!(sample > 0.0, "Standard deviation must be positive");
    }

    // Check that parameter has reasonable posterior
    let posterior_mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;

    assert!(
        posterior_mean > 0.5 && posterior_mean < 3.0,
        "Posterior mean {posterior_mean} should be reasonable"
    );

    // Check convergence
    assert!(
        result.r_hat() < 1.2,
        "R-hat {} indicates poor convergence",
        result.r_hat()
    );
}
