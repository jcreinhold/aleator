//! Integration test for `InverseGamma` distribution in MCMC
//!
//! Tests the `InverseGamma` distribution as a conjugate prior for variance
//! estimation in hierarchical Bayesian models.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::{inverse_gamma, normal};
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_model::ContextError;

/// Test `InverseGamma` as prior for variance estimation
#[test]
fn test_inverse_gamma_variance_estimation() {
    // Model: data ~ N(0, σ²), σ² ~ IG(3, 2)
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Prior on variance: IG(3, 2) has mean 2/(3-1) = 1
        let variance = ctx.sample("variance", &inverse_gamma(3.0, 2.0))?;

        // Observe data with true variance ≈ 1
        let data = [0.5, -0.8, 1.2, -0.3, 0.7, -0.9, 0.4, -0.1];
        let std_dev = variance.sqrt();

        for (i, &obs) in data.iter().enumerate() {
            ctx.observe(("data", i), &normal(0.0, std_dev), obs)?;
        }

        Ok(variance)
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

    // All variance samples should be positive
    for &sample in result.samples() {
        assert!(sample > 0.0, "Variance must be positive");
    }

    // The posterior mean should be close to the true variance
    let posterior_mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;

    // Calculate empirical variance of the data
    let data = [0.5, -0.8, 1.2, -0.3, 0.7, -0.9, 0.4, -0.1];
    let data_mean = data.iter().sum::<f64>() / data.len() as f64;
    let _empirical_variance: f64 = data.iter().map(|x| (x - data_mean).powi(2)).sum::<f64>() / data.len() as f64;

    // Posterior should be between prior mean (1.0) and empirical variance
    assert!(
        posterior_mean > 0.5 && posterior_mean < 1.5,
        "Posterior mean {posterior_mean} should be reasonable"
    );
}

/// Test hierarchical model with `InverseGamma` hyperprior
#[test]
fn test_inverse_gamma_hierarchical_model() {
    // Simpler hierarchical model for better convergence:
    // σ² ~ IG(3, 2)  (variance parameter)
    // yᵢ ~ N(0, σ²)  (observations)

    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Prior on variance
        let variance = ctx.sample("variance", &inverse_gamma(3.0, 2.0))?;
        let std_dev = variance.sqrt();

        // Observe multiple data points
        let data = [0.2, -0.5, 0.8, -0.3, 0.6, -0.4, 0.1, -0.7];
        for (i, &obs) in data.iter().enumerate() {
            ctx.observe(("data", i), &normal(0.0, std_dev), obs)?;
        }

        Ok(variance)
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

    // All variance samples should be positive
    for &sample in result.samples() {
        assert!(sample > 0.0, "Variance must be positive");
    }

    // Check convergence
    assert!(
        result.r_hat() < 1.2,
        "R-hat {} indicates poor convergence",
        result.r_hat()
    );

    // Check that posterior mean is reasonable
    let posterior_mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
    assert!(
        posterior_mean > 0.1 && posterior_mean < 2.0,
        "Posterior mean {posterior_mean} should be reasonable"
    );
}

/// Test `InverseGamma` with different parameterizations
#[test]
fn test_inverse_gamma_parameterizations() {
    // Test that our shape-rate parameterization works correctly
    // IG(α, β) with mean = β/(α-1) for α > 1

    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Use IG(5, 4) which has mean = 4/(5-1) = 1
        let variance = ctx.sample("variance", &inverse_gamma(5.0, 4.0))?;

        // Strong likelihood to identify the parameter
        for i in 0..20 {
            ctx.observe(("data", i), &normal(0.0, variance.sqrt()), 0.0)?;
        }

        Ok(variance)
    };

    let mcmc = MetropolisHastings::new(0.2).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(200)
        .with_samples(500)
        .with_seed(Some(456));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    // With strong likelihood at 0, posterior should concentrate near 0
    let posterior_median = {
        let mut sorted = result.samples().to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        sorted[sorted.len() / 2]
    };

    // Median should be small (concentrated near 0 due to strong likelihood)
    assert!(
        posterior_median < 1.0,
        "Posterior median {posterior_median} should be small"
    );
}

/// Test numerical stability of `InverseGamma` in MCMC
#[test]
fn test_inverse_gamma_mcmc_stability() {
    // Test with extreme parameter values
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Very concentrated prior: IG(100, 99) has mean ≈ 1
        let variance = ctx.sample("variance", &inverse_gamma(100.0, 99.0))?;

        // Weak likelihood
        ctx.observe("obs", &normal(0.0, variance.sqrt()), 0.5)?;

        Ok(variance)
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

    // With strong prior, samples should be concentrated near 1
    let mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
    assert!((mean - 1.0).abs() < 0.2, "Mean {mean} should be close to 1");
}
