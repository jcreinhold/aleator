//! Test the performance improvements from COW traces

use aleator::context::{Context, MCMCContext};
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator::{bernoulli, beta};
use aleator_core::backend::{NativeBackend, TensorOps};

#[test]
fn test_mcmc_with_optimized_context() {
    // Simple Beta-Bernoulli model
    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new().chains(2).warmup(100).samples(200);

    let backend = NativeBackend::<f64>::new();

    let result = mcmc
        .sample_optimized(
            |ctx: &mut MCMCContext<NativeBackend<f64>>| {
                let theta = ctx.sample("theta", &beta(&backend, 1.0, 1.0))?;

                // Observe some data
                ctx.observe("obs_1", &bernoulli(&backend, theta.as_scalar()), backend.scalar(1.0))?;
                ctx.observe("obs_2", &bernoulli(&backend, theta.as_scalar()), backend.scalar(0.0))?;
                ctx.observe("obs_3", &bernoulli(&backend, theta.as_scalar()), backend.scalar(1.0))?;

                Ok(theta.as_scalar())
            },
            &config,
        )
        .unwrap();

    // Should have correct number of samples
    assert_eq!(result.samples.len(), 400); // 2 chains * 200 samples

    // Should have reasonable acceptance rate
    assert!(
        result.diagnostics.acceptance_rate > 0.1,
        "Acceptance rate too low: {}",
        result.diagnostics.acceptance_rate
    );
    assert!(
        result.diagnostics.acceptance_rate <= 1.0,
        "Acceptance rate invalid: {}",
        result.diagnostics.acceptance_rate
    );
}

#[test]
fn test_cow_trace_sharing_behavior() {
    let backend = NativeBackend::<f64>::new();
    let mut ctx = MCMCContext::new(backend.clone());

    // Create a model with multiple parameters
    for i in 0..10 {
        let _ = ctx.sample(&format!("param_{i}"), &beta(&backend, 2.0, 2.0)).unwrap();
    }

    // Get sharing stats before cloning (sites are shared from the start now)
    let (shared_before, owned_before) = ctx.trace().sharing_stats();
    assert_eq!(shared_before, 10);
    assert_eq!(owned_before, 0);

    // Create a propose copy
    let copy = ctx.propose_copy();

    // The copy has a new empty trace, but its replay_trace contains the shared sites
    // We can't access replay_trace directly, but we can verify the copy works
    let copy_trace = copy.trace();
    assert_eq!(copy_trace.len(), 0); // New trace starts empty
}

#[test]
fn test_regular_vs_optimized_results_match() {
    // Ensure the optimized version produces statistically similar results
    let mcmc = MetropolisHastings::new(0.2).unwrap();
    let config = MCMCConfig::new().chains(1).warmup(500).samples(1000).seed(Some(12345));

    let backend = NativeBackend::<f64>::new();

    // Run with regular context
    let regular_result = mcmc
        .sample(
            |ctx: &mut Context<NativeBackend<f64>>| {
                let x = ctx.sample("x", &beta(&backend, 2.0, 5.0))?;
                Ok(x.as_scalar())
            },
            config.clone(),
        )
        .unwrap();

    // Run with optimized context
    let optimized_result = mcmc
        .sample_optimized(
            |ctx: &mut MCMCContext<NativeBackend<f64>>| {
                let x = ctx.sample("x", &beta(&backend, 2.0, 5.0))?;
                Ok(x.as_scalar())
            },
            &config,
        )
        .unwrap();

    // Compute means
    let regular_mean: f64 = regular_result.samples.iter().sum::<f64>() / regular_result.samples.len() as f64;
    let optimized_mean: f64 = optimized_result.samples.iter().sum::<f64>() / optimized_result.samples.len() as f64;

    // Should be close (within sampling variation)
    assert!(
        (regular_mean - optimized_mean).abs() < 0.05,
        "Means differ too much: regular={regular_mean}, optimized={optimized_mean}",
    );
}
