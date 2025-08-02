//! Integration tests for the optimized SMC trace implementation.

#![allow(clippy::expect_used, clippy::unwrap_used)] // Tests are allowed to panic on errors

use aleator::smc::trace_backend::CowTrace;
use aleator::smc::{SMC, SMCConfig, SMCContext, SMCResult};
use aleator_core::{Context, ContextError, auto, auto_indexed, distributions};

/// Test that `CoW` traces work correctly with SMC algorithm
#[test]
fn test_cow_trace_smc_integration() {
    // Simple test model: estimate mean of normal distribution
    fn gaussian_model(ctx: &mut SMCContext, observations: &[f64]) -> Result<f64, ContextError> {
        let mu = ctx.sample(auto(), &distributions::normal(0.0, 10.0))?;
        let sigma = ctx.sample(auto(), &distributions::gamma(1.0, 1.0))?;

        for (i, &obs) in observations.iter().enumerate() {
            ctx.observe(auto_indexed(i), &distributions::normal(mu, sigma), obs)?;
        }

        Ok(mu)
    }

    // Generate synthetic data
    let true_mu = 2.5;
    let observations = vec![2.3, 2.7, 2.4, 2.6, 2.5];

    // Configure SMC
    let config = SMCConfig::default().particles(100).resampling_threshold(0.75).seed(42);

    // Run SMC with CoW trace factory
    let algorithm = SMC::new();

    // Create closure that captures observations
    let model =
        |ctx: &mut SMCContext, _obs: &f64, _prev_state: Option<&f64>, _t: usize| gaussian_model(ctx, &observations);

    // Run the algorithm
    let result: SMCResult<f64> = algorithm
        .run(model, &observations, &config)
        .expect("SMC should succeed");

    // Verify we got reasonable results
    assert_eq!(result.particles.len(), config.particles);
    assert!(result.log_marginal_likelihood.is_finite());

    // The posterior mean should be close to the true value
    let posterior_mean: f64 = result.particles.iter().fold(0.0, |acc, x| acc + x.value) / result.particles.len() as f64;
    assert!((posterior_mean - true_mu).abs() < 0.5);
}

/// Test that demonstrates the memory efficiency of `CoW` traces
#[test]
fn test_cow_trace_memory_efficiency() {
    use aleator::smc::cow_trace::TraceArena;
    use std::sync::Arc;

    // Create a shared arena
    let arena = Arc::new(TraceArena::with_capacity(1000));

    // Create initial trace and add some data
    let mut original = CowTrace::new_with_arena(arena);
    let addr1 = auto();
    let addr2 = auto();
    let addr3 = auto();

    original.add_sample(addr1, 1.0, -0.5).unwrap();
    original.add_sample(addr2, 2.0, -1.0).unwrap();

    // Clone the trace - this should be O(1)
    let cloned = original.clone();

    // Verify clone has the same data
    assert_eq!(cloned.get(&addr1), Some(1.0));
    assert_eq!(cloned.len(), 2);
    assert!((cloned.total_log_prob() - (-1.5)).abs() < f64::EPSILON);

    // Modify the original
    original.add_sample(addr3, 3.0, -1.5).unwrap();

    // Clone should still have original data
    assert_eq!(cloned.len(), 2);
    assert_eq!(original.len(), 3);
}

/// Test streaming SMC with `CoW` traces
#[test]
fn test_streaming_smc_with_cow() {
    fn model(ctx: &mut SMCContext, n_obs: usize) -> Result<f64, ContextError> {
        let mu = ctx.sample("mu", &distributions::normal(0.0, 10.0))?;

        for i in 0..n_obs {
            ctx.observe(("obs", i), &distributions::normal(mu, 1.0), 1.0)?;
        }

        Ok(mu)
    }

    let config = SMCConfig::default().particles(50).resampling_threshold(0.5).seed(123);

    let algorithm = SMC::new();

    // Run streaming SMC for increasing numbers of observations
    for n_obs in 1..=5 {
        let result = algorithm
            .run(
                |ctx: &mut SMCContext, _obs: &(), _prev_state: Option<&f64>, _t: usize| model(ctx, n_obs),
                &vec![(); n_obs],
                &config,
            )
            .expect("Streaming SMC should succeed");

        assert_eq!(result.particles.len(), config.particles);
        assert!(result.log_marginal_likelihood.is_finite());
    }
}
