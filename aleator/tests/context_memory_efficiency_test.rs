//! Tests memory efficiency of the Context implementation.
//!
//! This test validates that the bijective encoding optimization prevents
//! the sparsity issue where 10,000 indexed observations would previously
//! allocate capacity for 11 million sites.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::metropolis_hastings::MCMCContext;
use aleator_core::distributions::{bernoulli, normal};

#[test]
fn test_large_indexed_observations_memory_efficiency() {
    let mut ctx = MCMCContext::new();

    // Add 10 parameters (Simple addresses)
    for i in 0..10 {
        ctx.sample(format!("param_{i}"), &normal(0.0, 1.0)).unwrap();
    }

    // Add 10,000 observations (Indexed addresses)
    for i in 0..10_000 {
        ctx.observe(("data", i), &bernoulli(0.7), 1.0).unwrap();
    }

    // Get allocation statistics
    let stats = ctx.allocation_stats();

    println!("\nAllocation Statistics:");
    println!("  Sites capacity: {}", stats.sites_capacity);
    println!("  Sites utilization: {:.2}%", stats.sites_utilization * 100.0);
    println!(
        "  Estimated memory: {:.2} MB",
        stats.estimated_memory_bytes as f64 / 1_048_576.0
    );

    // Success criteria: capacity should be reasonable (not 11M like before)
    assert!(
        stats.sites_capacity < 100_000,
        "Capacity {} is too high - sparsity issue not fixed!",
        stats.sites_capacity
    );

    // Utilization should be good
    assert!(
        stats.sites_utilization > 0.1,
        "Utilization {:.2}% is too low!",
        stats.sites_utilization * 100.0
    );
}
