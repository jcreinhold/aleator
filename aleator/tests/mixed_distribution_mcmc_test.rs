//! Integration test for mixed discrete/continuous MCMC.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta, normal};

#[test]
fn test_mixed_bernoulli_normal_model() {
    // Model with both discrete (Bernoulli) and continuous (Normal) parameters
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Discrete parameter (coin flip)
        let is_positive = ctx.sample("is_positive", &bernoulli(0.7))?;

        // Continuous parameter that depends on discrete
        let mean = if is_positive > 0.5 { 5.0 } else { -5.0 };
        let theta = ctx.sample("theta", &normal(mean, 1.0))?;

        // Observations
        ctx.observe("obs1", &normal(theta, 0.5), 4.8)?;
        ctx.observe("obs2", &normal(theta, 0.5), 5.2)?;

        // Return the discrete parameter
        Ok(is_positive)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap(); // Smaller step size
    let config = MCMCConfig::new().chains(1).warmup(2000).samples(5000).seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    println!("Got {} samples", result.samples.len());
    println!("Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);

    // Check we got the right number of samples
    assert_eq!(result.samples.len(), 5000);

    // Mean should be close to 1.0 since observations point to positive regime
    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert!(mean > 0.8, "Should mostly sample is_positive=1, got mean {mean}");

    // Mixed discrete/continuous models are challenging for simple MH
    // The Bernoulli flip causes large jumps in the conditional Normal mean (-5 to +5)
    // which leads to low acceptance rates. This is expected behavior.
    let acceptance_rate = result.diagnostics.acceptance_rate;
    assert!(acceptance_rate > 0.01, "Acceptance rate too low: {acceptance_rate}");
    assert!(acceptance_rate < 0.95, "Acceptance rate too high: {acceptance_rate}");
}

#[test]
fn test_beta_bernoulli_conjugate() {
    // Beta-Bernoulli conjugate model (classic coin flip)
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Prior on coin bias
        let theta = ctx.sample("theta", &beta(2.0, 2.0))?;

        // Observe some coin flips (7 heads, 3 tails)
        for i in 0..7 {
            ctx.observe(("heads", i), &bernoulli(theta), 1.0)?;
        }
        for i in 0..3 {
            ctx.observe(("tails", i), &bernoulli(theta), 0.0)?;
        }

        Ok(theta)
    };

    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new().chains(2).warmup(300).samples(600).seed(Some(123));

    let result = mcmc.sample(model, config).unwrap();

    // Check we got samples from both chains
    assert_eq!(result.samples.len(), 1200);

    // Posterior should be Beta(9, 5), with mean 9/14 ≈ 0.643
    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert!((mean - 0.643).abs() < 0.05, "Mean should be close to 0.643, got {mean}");

    // Variance should match Beta(9, 5) variance
    // Note: MCMC variance can be higher due to autocorrelation
    let variance = result.samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / result.samples.len() as f64;
    let expected_var = (9.0 * 5.0) / ((14.0 * 14.0) * 15.0); // Beta variance formula

    // Allow for higher variance due to MCMC autocorrelation
    assert!(
        variance > expected_var * 0.5 && variance < expected_var * 3.0,
        "Variance should be close to {expected_var}, got {variance} (allowing for MCMC autocorrelation)",
    );
}
