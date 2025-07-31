//! Tests for `observe_many` optimization.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::IntoAddress;
use aleator::metropolis_hastings::MCMCContext;
use aleator_core::distributions::normal;

/// Test that `observe_many` produces the same results as individual observations.
#[test]
fn test_observe_many_correctness() {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let distribution = normal(3.0, 1.0);

    // Individual observations
    let mut ctx1 = MCMCContext::with_seed(42);
    for (i, &value) in data.iter().enumerate() {
        ctx1.observe(format!("obs_{i}"), &distribution, value).unwrap();
    }
    let individual_log_prob = ctx1.log_prob();

    // Many observations
    let mut ctx2 = MCMCContext::with_seed(42);
    ctx2.observe_many("obs", &distribution, &data).unwrap();
    let many_log_prob = ctx2.log_prob();

    // Should produce identical results
    assert!(
        (individual_log_prob - many_log_prob).abs() < 1e-10,
        "Individual: {individual_log_prob}, Many: {many_log_prob}"
    );
}

/// Test `observe_many` with in-place replay.
#[test]
fn test_observe_many_replay() {
    let data = vec![1.5, 2.5, 3.5, 4.5, 5.5];

    // Initial run
    let mut ctx = MCMCContext::with_seed(123);
    let mu = ctx.sample("mu", &normal(0.0, 10.0)).unwrap();
    ctx.observe_many("obs", &normal(mu, 1.0), &data).unwrap();

    let initial_log_prob = ctx.log_prob();
    let mut trace = ctx.clone_trace();

    // Replay with different mu
    trace.update_value(&"mu".into_address(), 3.0, 0.0).unwrap(); // dummy log_prob

    let mut replay_ctx = MCMCContext::new();
    replay_ctx.set_replay_trace_inplace(&mut trace);

    // Re-run the model
    let mu = replay_ctx.sample("mu", &normal(0.0, 10.0)).unwrap();
    assert!((mu - 3.0).abs() < 1e-10);
    replay_ctx.observe_many("obs", &normal(mu, 1.0), &data).unwrap();

    replay_ctx.clear_replay_mode();

    // Check that log prob was updated
    let new_log_prob = trace.total_log_prob();
    assert!(
        (initial_log_prob - new_log_prob).abs() > 0.1,
        "Log prob should have changed"
    );
}

/// Test `observe_many` with large dataset.
#[test]
fn test_observe_many_performance() {
    use std::time::Instant;

    // Generate large dataset
    let n = 10_000;
    let data: Vec<f64> = (0..n).map(|i| f64::from(i) / 100.0).collect();
    let distribution = normal(50.0, 10.0);

    // Time individual observations
    let mut ctx1 = MCMCContext::new();
    let start = Instant::now();
    for (i, &value) in data.iter().enumerate() {
        ctx1.observe(format!("obs_{i}"), &distribution, value).unwrap();
    }
    let individual_time = start.elapsed();

    // Time many observations
    let mut ctx2 = MCMCContext::new();
    let start = Instant::now();
    ctx2.observe_many("obs", &distribution, &data).unwrap();
    let many_time = start.elapsed();

    // Verify correctness
    assert!((ctx1.log_prob() - ctx2.log_prob()).abs() < 1e-6, "Results should match");

    // Many should be faster (though in tests this might not always be true due to overhead)
    println!(
        "Individual: {:?}, Many: {:?}, Speedup: {:.2}x",
        individual_time,
        many_time,
        individual_time.as_secs_f64() / many_time.as_secs_f64()
    );
}

/// Test empty `observe_many`.
#[test]
fn test_empty_observe_many() {
    let mut ctx = MCMCContext::new();
    let empty_data: Vec<f64> = vec![];

    // Should handle empty data gracefully
    ctx.observe_many("obs", &normal(0.0, 1.0), &empty_data).unwrap();

    // Log prob should be 0 (no observations)
    assert!((ctx.log_prob() - 0.0).abs() < 1e-10);
}

/// Test `observe_many` with hierarchical model.
#[test]
fn test_observe_many_hierarchical() {
    // Group data
    let group1 = vec![1.0, 1.5, 2.0];
    let group2 = vec![4.0, 4.5, 5.0];
    let group3 = vec![7.0, 7.5, 8.0];

    let mut ctx = MCMCContext::with_seed(456);

    // Hyperprior
    let global_mu = ctx.sample("global_mu", &normal(0.0, 10.0)).unwrap();
    let global_sigma = ctx
        .sample("global_sigma", &aleator_core::distributions::gamma(2.0, 2.0))
        .unwrap();

    // Group parameters
    let mu1 = ctx.sample("mu1", &normal(global_mu, global_sigma)).unwrap();
    let mu2 = ctx.sample("mu2", &normal(global_mu, global_sigma)).unwrap();
    let mu3 = ctx.sample("mu3", &normal(global_mu, global_sigma)).unwrap();

    // Many observations per group
    ctx.observe_many("group1", &normal(mu1, 1.0), &group1).unwrap();
    ctx.observe_many("group2", &normal(mu2, 1.0), &group2).unwrap();
    ctx.observe_many("group3", &normal(mu3, 1.0), &group3).unwrap();

    // Should have valid log probability
    let log_prob = ctx.log_prob();
    assert!(log_prob.is_finite());
    assert!(log_prob < 0.0); // Should be negative for typical data
}
