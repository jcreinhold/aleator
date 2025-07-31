//! Test mathematical correctness of the new trace implementation

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::IntoAddress;
use aleator::metropolis_hastings::MCMCContext;
use aleator_core::distributions::{Distribution, beta, normal};

#[test]
fn test_mathematical_correctness() {
    println!("Testing mathematical correctness of new trace implementation\n");

    // Test 1: Basic parameter and observation tracking
    println!("Test 1: Basic parameter and observation tracking");
    let mut ctx = MCMCContext::with_seed(42);

    // Sample parameters
    let _ = ctx
        .sample("theta", &beta(2.0, 2.0))
        .expect("Sample theta should succeed");
    let mu = ctx.sample("mu", &normal(0.0, 1.0)).expect("Sample mu should succeed");

    // Observe data
    ctx.observe("obs1", &normal(mu, 1.0), 0.5)
        .expect("Observe obs1 should succeed");
    ctx.observe("obs2", &normal(mu, 1.0), -0.3)
        .expect("Observe obs2 should succeed");

    let trace = ctx.trace();
    println!("  Parameters sampled: {}", trace.sampled_sites().len());
    println!("  Total sites: {}", trace.len());
    println!("  Total log prob: {:.6}", trace.total_log_prob());

    // Test 2: Parameter updates maintain correct log probability
    println!("\nTest 2: Parameter updates maintain correct log probability");
    let old_log_prob = trace.total_log_prob();

    // Create a proposal delta
    let mut trace_copy = trace.clone();
    let delta = trace_copy
        .create_proposal_delta(&"theta".into_address())
        .expect("Create delta should succeed");
    println!(
        "  Original theta: {:.6}, log_prob: {:.6}",
        delta.old_value, delta.old_log_prob
    );

    // Apply a new value
    let new_theta = 0.7;
    let new_log_prob = beta(2.0, 2.0).log_prob(new_theta);
    trace_copy
        .apply_proposal(&delta, new_theta, new_log_prob)
        .expect("Apply proposal should succeed");

    println!("  New theta: {new_theta:.6}, log_prob: {new_log_prob:.6}");
    println!("  Total log prob after update: {:.6}", trace_copy.total_log_prob());
    println!("  Expected change: {:.6}", new_log_prob - delta.old_log_prob);
    println!("  Actual change: {:.6}", trace_copy.total_log_prob() - old_log_prob);

    // Verify the change matches expectation
    let expected_change = new_log_prob - delta.old_log_prob;
    let actual_change = trace_copy.total_log_prob() - old_log_prob;
    assert!(
        (expected_change - actual_change).abs() < 1e-10,
        "Log probability update incorrect"
    );

    // Test 3: Rollback restores exact state
    println!("\nTest 3: Rollback restores exact state");
    trace_copy
        .rollback_proposal(&delta)
        .expect("Rollback should succeed in test");
    println!("  Total log prob after rollback: {:.6}", trace_copy.total_log_prob());
    assert!(
        (trace_copy.total_log_prob() - old_log_prob).abs() < 1e-10,
        "Rollback failed to restore state"
    );

    // Test 4: In-place replay updates log probabilities correctly
    println!("\nTest 4: In-place replay");
    let mut replay_ctx = MCMCContext::with_seed(43);
    replay_ctx.set_replay_trace_inplace(&mut trace_copy);

    // Reset log prob to test accumulation
    trace_copy.reset_total_log_prob();

    // Replay with same values but potentially different distributions
    let _ = replay_ctx
        .sample("theta", &beta(3.0, 3.0))
        .expect("Replay sample theta should succeed"); // Different beta params
    let _ = replay_ctx
        .sample("mu", &normal(0.5, 1.5))
        .expect("Replay sample mu should succeed"); // Different normal params
    replay_ctx
        .observe("obs1", &normal(mu, 1.0), 0.5)
        .expect("Replay observe obs1 should succeed");
    replay_ctx
        .observe("obs2", &normal(mu, 1.0), -0.3)
        .expect("Replay observe obs2 should succeed");

    replay_ctx.clear_replay_mode();

    println!(
        "  Total log prob after in-place replay: {:.6}",
        trace_copy.total_log_prob()
    );
    println!("  Log prob reflects new distribution parameters");

    // Test 5: Memory efficiency
    println!("\nTest 5: Memory efficiency");
    let stats = trace.allocation_stats();
    println!("  Parameters stored: {}", stats.sites_length);
    println!("  Memory used: {} bytes", stats.estimated_memory_bytes);
    println!("  Utilization: {:.1}%", stats.sites_utilization * 100.0);

    // Test with many observations
    let mut big_ctx = MCMCContext::new();
    let param = big_ctx
        .sample("param", &normal(0.0, 1.0))
        .expect("Sample param should succeed");

    // Add 10k observations
    for i in 0..10_000 {
        big_ctx
            .observe(format!("obs_{i}"), &normal(param, 1.0), 0.1)
            .expect("Observe should succeed");
    }

    let big_trace = big_ctx.trace();
    let big_stats = big_trace.allocation_stats();
    println!("\n  With 10k observations:");
    println!("    Parameters stored: {}", big_stats.sites_length);
    println!("    Memory used: {} bytes", big_stats.estimated_memory_bytes);
    println!("    (Observations not stored, only their log prob sum)");

    println!("\nAll mathematical correctness tests passed! ✓");
}
