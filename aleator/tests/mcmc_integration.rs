//! Integration tests for MCMC inference algorithms.
//!
//! These tests verify that the MCMC implementation works correctly
//! with real probabilistic programs and produces valid results.

use aleator::inference::{ChainDiagnostics, Inference, InferenceConfig, MCMCConfig, MetropolisHastings};
use aleator::trace::Trace;
use aleator_core::distributions::factory::{beta, normal};
use rand::rng;

#[test]
fn test_metropolis_hastings_basic() {
    // Test basic MH functionality with a simple normal model
    let rng = rng();
    let mut sampler = MetropolisHastings::new(0.1).unwrap();

    let config = InferenceConfig::new(100);

    // Simple normal model: sample from prior
    let result = sampler.infer(
        rng,
        |executor| {
            let x = executor.sample("x", &normal(0.0, 1.0))?;
            Ok(x)
        },
        config,
    );

    assert!(result.is_ok());
    let result = result.unwrap();

    // Should have some samples
    assert!(!result.samples.is_empty());

    // Acceptance rate should be reasonable
    let acceptance_rate = result.stats.acceptance_rate();
    eprintln!("Acceptance rate: {acceptance_rate}");
    assert!(acceptance_rate > 0.1 && acceptance_rate < 0.9);

    // All samples should be finite
    for (sample, _trace) in &result.samples {
        assert!(sample.iter().all(|x| x.is_finite()));
    }
}

#[test]
fn test_metropolis_hastings_with_observation() {
    // Test MH with a model that includes observations
    let rng = rng();
    let mut sampler = MetropolisHastings::new(0.2).unwrap();

    let config = InferenceConfig::new(50);

    // Bayesian inference: infer mean of normal given observation
    let result = sampler.infer(
        rng,
        |executor| {
            // Prior on the mean
            let mean = executor.sample("mean", &normal(0.0, 10.0))?;

            // Observe some data (simulated)
            executor.observe("obs1", &normal(mean, 1.0), 1.5)?;
            executor.observe("obs2", &normal(mean, 1.0), 2.0)?;

            Ok(mean)
        },
        config,
    );

    assert!(result.is_ok());
    let result = result.unwrap();

    // Should have some samples
    assert!(!result.samples.is_empty());

    // Posterior mean should be pulled toward the observed data
    #[allow(clippy::indexing_slicing, clippy::cast_precision_loss)]
    let posterior_mean: f64 =
        result.samples.iter().map(|(sample, _)| sample[0]).sum::<f64>() / result.samples.len() as f64;

    // Should be somewhere between prior mean (0) and observed mean (1.75)
    assert!(posterior_mean > 0.5 && posterior_mean < 2.5);
}

#[test]
fn test_chain_diagnostics_computation() {
    // Test that we can compute diagnostics from multiple chains

    // Simulate some chain data
    let chain1 = vec![1.0, 1.1, 0.9, 1.2, 0.8, 1.0, 1.1, 0.9, 1.2, 0.8];
    let chain2 = vec![0.9, 1.0, 1.1, 0.8, 1.3, 0.9, 1.0, 1.1, 0.8, 1.3];
    let chain3 = vec![1.1, 0.9, 1.0, 1.3, 0.7, 1.1, 0.9, 1.0, 1.3, 0.7];

    let chains = vec![chain1, chain2, chain3];

    let diagnostics = ChainDiagnostics::compute(&chains, Some(5.0));
    assert!(diagnostics.is_ok());

    let diagnostics = diagnostics.unwrap();

    // Basic validity checks
    assert!(diagnostics.r_hat > 0.0);
    assert!(diagnostics.r_hat.is_finite());
    assert!(diagnostics.ess > 0.0);
    assert!(diagnostics.ess.is_finite());
    assert!(diagnostics.ess_per_second > 0.0);

    // Should have some reasonable values for converged chains
    assert!(diagnostics.r_hat < 2.0); // Not perfect convergence, but reasonable
    assert!(diagnostics.ess > 5.0); // Should have some effective samples

    // Check warnings functionality
    let warnings = diagnostics.warnings();
    // For well-behaved chains, shouldn't have too many warnings
    assert!(warnings.len() <= 3);
}

#[test]
fn test_mcmc_config_validation() {
    // Test MCMC configuration validation

    let config = MCMCConfig::new().chains(4).warmup(100).samples(200).thin(2);

    assert!(config.validate().is_ok());

    // Test invalid configurations
    let invalid_config = MCMCConfig::new().chains(0);
    assert!(invalid_config.validate().is_err());

    let invalid_config = MCMCConfig::new().warmup(0);
    assert!(invalid_config.validate().is_err());

    let invalid_config = MCMCConfig::new().samples(0);
    assert!(invalid_config.validate().is_err());
}

#[test]
fn test_beta_model_inference() {
    // Test inference on a Beta-Binomial model (classic Bayesian example)
    let rng = rng();
    let mut sampler = MetropolisHastings::new(0.1).unwrap();

    let config = InferenceConfig::new(100);

    // Beta-Binomial model: infer probability from binomial observations
    let result = sampler.infer(
        rng,
        |executor| {
            // Prior: Beta(1, 1) - uniform on [0, 1]
            let p = executor.sample("p", &beta(1.0, 1.0))?;

            // Observations: 7 successes out of 10 trials
            // This is simplified - in practice we'd model each trial
            // For now, just use the success probability directly
            executor.observe("successes", &normal(p, 0.1), 0.7)?;

            Ok(p)
        },
        config,
    );

    assert!(result.is_ok());
    let result = result.unwrap();

    // Should have samples
    assert!(!result.samples.is_empty());

    // All probability samples should be in [0, 1]
    for (sample, _trace) in &result.samples {
        #[allow(clippy::indexing_slicing)]
        {
            assert!(sample[0] >= 0.0 && sample[0] <= 1.0);
        }
    }

    // Posterior should be concentrated around 0.7
    #[allow(clippy::indexing_slicing, clippy::cast_precision_loss)]
    let posterior_mean: f64 =
        result.samples.iter().map(|(sample, _)| sample[0]).sum::<f64>() / result.samples.len() as f64;

    assert!(posterior_mean > 0.5 && posterior_mean < 0.9);
}

#[test]
fn test_trace_numerical_stability() {
    // Test that trace validation catches numerical issues

    let mut trace = Trace::new();

    // Add a valid sample
    let site =
        aleator::trace::SampleSite::new(aleator::program::Address::new("x"), 1.0, -1.0, "normal", vec![0.0, 1.0]);
    trace.add_site(site).unwrap();

    // Should pass validation
    assert!(trace.validate_log_prob().is_ok());

    // Modify to have NaN log probability
    if let Some(site) = trace.get_mut(&aleator::program::Address::new("x")) {
        site.log_prob = f64::NAN;
    }
    trace.recompute_log_prob();

    // Should fail validation
    assert!(trace.validate_log_prob().is_err());
}

#[test]
fn test_kernel_proposal_mechanism() {
    // Test that the MH kernel properly proposes new states
    use aleator::inference::MCMCKernel;

    let kernel = aleator::inference::MetropolisHastingsKernel::new(0.1).unwrap();
    let mut rng = rng();

    // Create a simple trace
    let mut trace = Trace::new();
    let site =
        aleator::trace::SampleSite::new(aleator::program::Address::new("x"), 1.0, -1.0, "normal", vec![0.0, 1.0]);
    trace.add_site(site).unwrap();

    // Propose new state
    let proposed = kernel.propose(&trace, &mut rng);
    assert!(proposed.is_ok());

    let proposed = proposed.unwrap();

    // Should have same structure
    assert_eq!(proposed.len(), trace.len());
    assert!(proposed.contains(&aleator::program::Address::new("x")));

    // Values should be different (with high probability)
    let original_val = trace.get(&aleator::program::Address::new("x")).unwrap().value;
    let proposed_val = proposed.get(&aleator::program::Address::new("x")).unwrap().value;
    assert!((original_val - proposed_val).abs() > f64::EPSILON);

    // Acceptance probability should be computable
    let log_alpha = kernel.log_accept_prob(&trace, &proposed);
    assert!(log_alpha.is_ok());

    let log_alpha = log_alpha.unwrap();
    assert!(log_alpha.is_finite());
    assert!(log_alpha <= 0.0); // Log probability should be ≤ 0
}
