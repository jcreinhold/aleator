//! Integration tests for new distributions added to MCMC
//!
//! This test suite verifies that all newly implemented distributions
//! work correctly with the MCMC inference engine.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_core::{
    ContextError,
    distributions::{
        beta, binomial, cauchy, chi_square, discrete_uniform, f_distribution, gamma, geometric, laplace, logistic,
        lognormal, negative_binomial, normal, student_t, weibull,
    },
};
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};

/// Test Lognormal distribution in MCMC
#[test]
fn test_lognormal_mcmc_inference() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Lognormal prior for a positive parameter
        let scale = ctx.sample("scale", &lognormal(0.0, 1.0))?;

        // Observe some data with this scale
        for i in 0..5 {
            ctx.observe(("obs", i), &normal(0.0, scale.exp()), 0.5)?;
        }
        Ok(scale)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(100)
        .with_samples(250)
        .with_seed(Some(42));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    // Verify we got samples
    assert_eq!(result.samples().len(), 500); // 2 chains × 250 samples

    // All samples should be positive (lognormal property)
    for &sample in result.samples() {
        assert!(sample > 0.0, "Lognormal samples must be positive");
    }
}

/// Test Student's t distribution in MCMC
#[test]
fn test_student_t_mcmc_inference() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Student's t prior for robust inference
        let location = ctx.sample("location", &student_t(3.0))?;

        // Observe data with outliers
        ctx.observe("obs1", &normal(location, 1.0), 0.1)?;
        ctx.observe("obs2", &normal(location, 1.0), 0.2)?;
        ctx.observe("obs3", &normal(location, 1.0), 10.0)?; // Outlier

        Ok(location)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(100)
        .with_samples(250)
        .with_seed(Some(43));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    assert_eq!(result.samples().len(), 500); // 2 chains × 250 samples

    // Student's t should be robust to the outlier
    let mean: f64 = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
    assert!(mean.abs() < 3.0, "Should be robust to outlier: mean={mean}");
}

/// Test Laplace distribution in MCMC
#[test]
fn test_laplace_mcmc_inference() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Laplace prior for sparsity
        let coef = ctx.sample("coef", &laplace(0.0, 1.0))?;

        // Likelihood
        ctx.observe("obs", &normal(coef, 0.5), 0.3)?;

        Ok(coef)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(100)
        .with_samples(250)
        .with_seed(Some(44));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    assert_eq!(result.samples().len(), 500); // 2 chains × 250 samples
}

/// Test Discrete Uniform distribution in MCMC
#[test]
fn test_discrete_uniform_mcmc_inference() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Discrete uniform prior for model selection
        let model_idx = ctx.sample("model", &discrete_uniform(0, 4))?;

        // Different likelihood based on model
        let mean = if model_idx < 2.0 { 0.0 } else { 1.0 };
        ctx.observe("obs", &normal(mean, 0.5), 0.8)?;

        Ok(model_idx)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(100)
        .with_samples(250)
        .with_seed(Some(45));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    assert_eq!(result.samples().len(), 500); // 2 chains × 250 samples

    // All samples should be integers in [0, 4]
    for &sample in result.samples() {
        assert!((0.0..=4.0).contains(&sample));
        assert!((sample - sample.round()).abs() < 1e-10, "Should be integer");
    }
}

/// Test Binomial distribution in MCMC
#[test]
fn test_binomial_mcmc_inference() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Prior on success probability
        let p = ctx.sample("p", &beta(2.0, 2.0))?;

        // Binomial likelihood
        ctx.observe("successes", &binomial(10, p), 7.0)?;

        Ok(p)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(100)
        .with_samples(250)
        .with_seed(Some(46));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    assert_eq!(result.samples().len(), 500); // 2 chains × 250 samples

    // Posterior should be concentrated around 0.7
    let mean: f64 = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
    assert!((mean - 0.7).abs() < 0.15, "Posterior mean should be near 0.7");
}

/// Test Negative Binomial distribution in MCMC
#[test]
fn test_negative_binomial_mcmc_inference() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Prior on overdispersion parameter
        let r = ctx.sample("r", &gamma(2.0, 1.0))?;

        // Negative binomial for overdispersed counts
        ctx.observe("counts", &negative_binomial(r, 0.5), 10.0)?;

        Ok(r)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(100)
        .with_samples(250)
        .with_seed(Some(47));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    assert_eq!(result.samples().len(), 500); // 2 chains × 250 samples

    // All r values should be positive
    for &sample in result.samples() {
        assert!(sample > 0.0, "Negative binomial r must be positive");
    }
}

/// Test multiple new distributions in a hierarchical model
#[test]
fn test_hierarchical_with_new_distributions() {
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Hierarchical model with various new distributions

        // Population scale (lognormal prior)
        let pop_scale = ctx.sample("pop_scale", &lognormal(0.0, 0.5))?;

        // Population location (Student's t for robustness)
        let pop_mean = ctx.sample("pop_mean", &student_t(5.0))?;

        // Individual effects with Laplace prior (sparsity)
        let mut last_effect = 0.0;
        for i in 0..3 {
            let effect = ctx.sample(("effect", i), &laplace(pop_mean, pop_scale))?;
            last_effect = effect;

            // Observe data for each individual
            ctx.observe(("obs", i), &normal(effect, 0.5), f64::from(i) * 0.1)?;
        }

        Ok(last_effect) // Return something from the model
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(200)
        .with_samples(500)
        .with_seed(Some(48));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    // Verify we got the expected number of samples
    assert_eq!(result.samples().len(), 1000); // 2 chains × 500 samples

    // The hierarchical structure is captured in the trace internally
    // The returned samples are from the last effect
}

/// Test distributions that use custom proposals
#[test]
fn test_custom_proposal_distributions() {
    // These distributions use the custom proposal strategy
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Chi-square (converted to Gamma internally)
        let chi2_val = ctx.sample("chi2", &chi_square(4))?;

        // F-distribution (uses custom proposals)
        let _f_val = ctx.sample("f_dist", &f_distribution(5.0, 10.0))?;

        // Cauchy (pathological but supported)
        let _cauchy_val = ctx.sample("cauchy", &cauchy(0.0, 1.0))?;

        // Weibull
        let _weibull_val = ctx.sample("weibull", &weibull(2.0, 1.0))?;

        // Logistic
        let _logistic_val = ctx.sample("logistic", &logistic(0.0, 1.0))?;

        // Geometric
        let _geometric_val = ctx.sample("geometric", &geometric(0.3))?;

        // Simple likelihood to keep model identifiable
        ctx.observe("obs", &normal(0.0, 1.0), 0.0)?;

        Ok(chi2_val) // Return something from the model
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(100)
        .with_samples(50) // Fewer samples since these are harder to sample
        .with_seed(Some(49));

    let result = mcmc.sample(model, config).expect("MCMC should succeed");

    // Just verify we got samples
    assert_eq!(result.samples().len(), 100); // 2 chains × 50 samples
}
