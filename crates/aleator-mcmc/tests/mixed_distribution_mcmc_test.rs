//! Integration test for mixed discrete/continuous MCMC.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_core::distributions::{bernoulli, normal};
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};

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
    let config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(2000)
        .with_samples(5000)
        .with_seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    println!("Got {} samples", result.samples().len());
    println!("Acceptance rate: {:.1}%", result.acceptance_rate() * 100.0);

    // Check we got the right number of samples
    assert_eq!(result.samples().len(), 5000);

    // Mean should be close to 1.0 since observations point to positive regime
    let mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
    assert!(mean > 0.8, "Should mostly sample is_positive=1, got mean {mean}");

    // Mixed discrete/continuous models are challenging for simple MH
    // The Bernoulli flip causes large jumps in the conditional Normal mean (-5 to +5)
    // which leads to low acceptance rates. This is expected behavior.
    let acceptance_rate = result.acceptance_rate();
    assert!(acceptance_rate > 0.01, "Acceptance rate too low: {acceptance_rate}");
    assert!(acceptance_rate < 0.95, "Acceptance rate too high: {acceptance_rate}");
}
