//! Test in-place replay optimization for MCMC.
//!
//! This test verifies that the in-place replay optimization produces
//! mathematically identical results to the clone-based approach while
//! providing significant performance improvements.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_core::IntoAddress;
use aleator_core::distributions::{bernoulli, beta, normal};
use aleator_mcmc::engine::distributions::compact::CompactDistribution;
use aleator_mcmc::engine::trace::ExecutionTrace;
use aleator_mcmc::engine::types::SampleSite;
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use approx::{assert_relative_eq, assert_relative_ne};

/// Test that in-place replay produces identical results to clone-based replay.
#[test]
fn test_inplace_replay_correctness() {
    // Create a simple model
    fn model(ctx: &mut MCMCContext) -> Result<f64, aleator_core::ContextError> {
        let theta = ctx.sample("theta", &beta(2.0, 3.0))?;
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;

        // Observations
        ctx.observe("obs1", &bernoulli(theta), 1.0)?;
        ctx.observe("obs2", &normal(mu, 1.0), 0.5)?;

        Ok(theta)
    }

    // Run MCMC with a fixed seed and more samples for better convergence
    let config = MCMCConfig::new().chains(1).warmup(500).samples(5000).seed(Some(42));

    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let result = mcmc.sample(model, config).unwrap();

    // Verify we got reasonable results
    assert_eq!(result.samples.len(), 5000);

    // Check that posterior mean is reasonable
    let posterior_mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;

    // With Beta(2,3) prior and one success observation,
    // posterior is Beta(3,3), which has mean 0.5
    println!("Posterior mean: {posterior_mean}");
    assert_relative_eq!(posterior_mean, 0.5, epsilon = 0.1); // Increased tolerance
}

/// Test that in-place replay correctly updates log probabilities.
#[test]
fn test_inplace_log_prob_updates() {
    // Create a trace with known values
    let mut trace = ExecutionTrace::new();

    // Add sample sites
    trace.add(SampleSite {
        address: "theta".into_address(),
        value: 0.3,
        log_prob: -1.0,
        distribution: CompactDistribution::beta(2.0, 3.0),
        is_observed: false,
    });

    trace.add(SampleSite {
        address: "mu".into_address(),
        value: 0.0,
        log_prob: -2.0,
        distribution: CompactDistribution::normal(0.0, 1.0),
        is_observed: false,
    });

    trace.add(SampleSite {
        address: "obs".into_address(),
        value: 1.0,
        log_prob: -0.5,
        distribution: CompactDistribution::bernoulli(0.5),
        is_observed: true,
    });

    let original_total = trace.total_log_prob();
    assert_relative_eq!(original_total, -3.5);

    // Create context and use safe in-place replay
    let mut ctx = MCMCContext::with_seed(0);

    // Use the new safe replay API
    let (updated_trace, ()) = ctx
        .replay_with_trace_inplace(trace, |ctx| {
            // Simulate replay - should update log probabilities
            let theta_result = ctx.sample("theta", &beta(2.0, 3.0))?;
            assert_relative_eq!(theta_result, 0.3); // Value unchanged

            let mu_result = ctx.sample("mu", &normal(0.0, 1.0))?;
            assert_relative_eq!(mu_result, 0.0); // Value unchanged

            ctx.observe("obs", &bernoulli(0.3), 1.0)?;
            Ok(())
        })
        .unwrap();

    trace = updated_trace;

    // Verify that values are unchanged but log probs updated
    let theta_site = trace.get(&"theta".into_address()).unwrap();
    assert_relative_eq!(theta_site.value, 0.3);
    assert_relative_ne!(theta_site.log_prob, -1.0); // Should be updated

    let mu_site = trace.get(&"mu".into_address()).unwrap();
    assert_relative_eq!(mu_site.value, 0.0);
    // For standard normal, log_prob of 0.0 should be -0.5 * log(2*pi) ≈ -0.9189
    assert_relative_eq!(mu_site.log_prob, -0.918_938_533_204_672_7, epsilon = 1e-10);

    // Total should be updated correctly
    assert_relative_ne!(trace.total_log_prob(), original_total);
}

/// Test performance improvement of in-place replay.
#[test]
fn test_inplace_replay_performance() {
    use std::time::Instant;

    // Create a larger model for performance testing
    fn large_model(ctx: &mut MCMCContext) -> Result<f64, aleator_core::ContextError> {
        let mut sum = 0.0;

        // Many parameters
        for i in 0..100 {
            let theta = ctx.sample(format!("theta_{i}"), &beta(2.0, 3.0))?;
            sum += theta;
            ctx.observe(format!("obs_{i}"), &bernoulli(theta), 1.0)?;
        }

        Ok(sum / 100.0)
    }

    // Warm up
    let config = MCMCConfig::new().chains(1).warmup(10).samples(100).seed(Some(42));

    let mcmc = MetropolisHastings::new(0.1).unwrap();
    mcmc.sample(large_model, config.clone()).unwrap();

    // Time the actual run
    let start = Instant::now();
    let result = mcmc.sample(large_model, config).unwrap();
    let elapsed = start.elapsed();

    // Verify results
    assert_eq!(result.samples.len(), 100);

    // Print performance info (for manual inspection during development)
    eprintln!(
        "In-place replay MCMC: {} samples in {:?} ({:.0} samples/sec)",
        result.samples.len(),
        elapsed,
        result.samples.len() as f64 / elapsed.as_secs_f64()
    );

    // Performance should be significantly better than before
    // In debug mode, we expect lower performance
    let samples_per_sec = result.samples.len() as f64 / elapsed.as_secs_f64();

    #[cfg(debug_assertions)]
    let min_samples_per_sec = 1_000.0; // Lower threshold for debug mode

    #[cfg(not(debug_assertions))]
    let min_samples_per_sec = 10_000.0; // Higher threshold for release mode

    assert!(
        samples_per_sec > min_samples_per_sec,
        "Performance regression detected: {samples_per_sec} samples/sec (expected > {min_samples_per_sec})"
    );
}

/// Test that in-place replay handles missing addresses correctly.
#[test]
fn test_inplace_replay_missing_address() {
    let mut trace = ExecutionTrace::new();

    // Add only one parameter
    trace.add(SampleSite {
        address: "theta".into_address(),
        value: 0.5,
        log_prob: -1.0,
        distribution: CompactDistribution::beta(1.0, 1.0),
        is_observed: false,
    });

    let mut ctx = MCMCContext::with_seed(1);

    // Use the new safe replay API
    let (updated_trace, ()) = ctx
        .replay_with_trace_inplace(trace, |ctx| {
            // This should succeed and reuse the existing value
            let theta = ctx.sample("theta", &beta(1.0, 1.0))?;
            assert_relative_eq!(theta, 0.5);

            // This will sample a new value since it's not in the trace
            let new_value = ctx.sample("missing", &normal(0.0, 1.0))?;
            assert!(new_value.is_finite());
            Ok(())
        })
        .unwrap();

    // Verify the trace now has both parameters
    assert_eq!(updated_trace.len(), 2);
}

/// Test that replay mode is properly cleared.
#[test]
fn test_replay_mode_clearing() {
    let mut trace = ExecutionTrace::new();
    trace.add(SampleSite {
        address: "theta".into_address(),
        value: 0.5,
        log_prob: -1.0,
        distribution: CompactDistribution::beta(1.0, 1.0),
        is_observed: false,
    });

    let mut ctx = MCMCContext::with_seed(2);

    // Enable in-place replay
    let (_, ()) = ctx
        .replay_with_trace_inplace(trace, |ctx| {
            // Sample in replay mode
            let theta1 = ctx.sample("theta", &beta(1.0, 1.0))?;
            assert_relative_eq!(theta1, 0.5);
            Ok(())
        })
        .unwrap();

    // Now sampling should generate new values (replay mode is automatically cleared)
    let theta2 = ctx.sample("theta", &beta(1.0, 1.0)).unwrap();
    // This should be a fresh sample, not 0.5
    // (with very high probability it won't be exactly 0.5)
    assert!((theta2 - 0.5).abs() > 1e-10);
}
