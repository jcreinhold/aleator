//! Compare memory usage before and after optimization

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]

use aleator::IntoAddress;
use aleator::metropolis_hastings::MCMCContext;
use aleator_core::distributions::normal;
use std::time::Instant;

fn main() {
    println!("Memory and Performance Comparison\n");
    println!("Testing with 10 parameters and 10,000 observations\n");

    // Create context and add parameters
    let mut ctx = MCMCContext::with_seed(42);

    println!("Adding 10 parameters...");
    for i in 0..10 {
        let _ = ctx
            .sample(format!("param_{i}"), &normal(0.0, 1.0))
            .expect("Sampling should succeed");
    }

    let stats_before_obs = ctx.trace().allocation_stats();
    println!("Memory after parameters:");
    println!("  Sites stored: {}", stats_before_obs.sites_length);
    println!("  Memory used: {} bytes", stats_before_obs.estimated_memory_bytes);

    // Add many observations
    println!("\nAdding 10,000 observations...");
    let start = Instant::now();
    for i in 0..10_000 {
        ctx.observe(format!("obs_{i}"), &normal(0.0, 1.0), 0.5)
            .expect("Observation should succeed");
    }
    let observe_time = start.elapsed();

    let trace = ctx.trace();
    let stats_after_obs = trace.allocation_stats();
    println!("\nMemory after observations:");
    println!("  Sites stored: {} (only parameters!)", stats_after_obs.sites_length);
    println!("  Memory used: {} bytes", stats_after_obs.estimated_memory_bytes);
    println!(
        "  Memory increase: {} bytes",
        stats_after_obs.estimated_memory_bytes - stats_before_obs.estimated_memory_bytes
    );

    println!("\nPerformance:");
    println!(
        "  Time to add 10k observations: {:.2}ms",
        observe_time.as_secs_f64() * 1000.0
    );
    println!(
        "  Average per observation: {:.2}μs",
        observe_time.as_micros() as f64 / 10_000.0
    );

    // Test trace cloning speed
    let start = Instant::now();
    let _clone = ctx.clone_trace();
    let clone_time = start.elapsed();
    println!("\nTrace cloning time: {:.2}μs", clone_time.as_micros());

    // Calculate memory savings
    println!("\nMemory Savings Analysis:");
    println!("  Old approach would store: 10,010 sites");
    println!("  Old memory estimate: ~640KB (10,010 × 64 bytes)");
    println!("  New approach stores: {} sites", stats_after_obs.sites_length);
    println!("  New memory usage: {} bytes", stats_after_obs.estimated_memory_bytes);
    println!(
        "  Savings: {:.1}%",
        (1.0 - stats_after_obs.estimated_memory_bytes as f64 / (10_010.0 * 64.0)) * 100.0
    );

    // Test parameter access speed
    println!("\nParameter access performance:");
    let start = Instant::now();
    let iterations = 1_000_000;
    for _ in 0..iterations {
        let _ = trace.get(&"param_5".into_address());
    }
    let access_time = start.elapsed();
    println!(
        "  {} parameter lookups: {:.2}ms",
        iterations,
        access_time.as_secs_f64() * 1000.0
    );
    println!(
        "  Average lookup time: {:.1}ns",
        access_time.as_nanos() as f64 / f64::from(iterations)
    );
}
