//! Performance test for the new address system.

use aleator::context::MCMCContext;
use aleator_core::distributions::normal;
use std::time::Instant;

#[test]
fn test_indexed_address_performance() {
    // Test that indexed addresses don't allocate in loops
    let mut ctx = MCMCContext::new();

    // Warmup - intern the base string
    ctx.sample(("theta", 0), &normal(0.0, 1.0)).unwrap();

    // Measure time for many indexed samples
    let start = Instant::now();
    let iterations = 10_000;

    for i in 0..iterations {
        // This should NOT allocate after the first iteration
        ctx.sample(("theta", i % 100), &normal(0.0, 1.0)).unwrap();
    }

    let elapsed = start.elapsed();
    let ns_per_sample = elapsed.as_nanos() / iterations as u128;

    println!("Indexed address performance: {}ns per sample", ns_per_sample);

    // Should be fast - under 100ns per sample
    assert!(ns_per_sample < 100, "Indexed addresses too slow: {}ns", ns_per_sample);
}

#[test]
fn test_static_address_performance() {
    use aleator::address::THETA;

    let mut ctx = MCMCContext::new();

    // Measure const address performance
    let start = Instant::now();
    let iterations = 10_000;

    for _ in 0..iterations {
        // Const address should be extremely fast
        ctx.sample(THETA, &normal(0.0, 1.0)).unwrap();
    }

    let elapsed = start.elapsed();
    let ns_per_sample = elapsed.as_nanos() / iterations as u128;

    println!("Const address performance: {}ns per sample", ns_per_sample);

    // Should be very fast - under 50ns per sample
    assert!(ns_per_sample < 50, "Const addresses too slow: {}ns", ns_per_sample);
}

#[test]
fn test_string_interning_effectiveness() {
    use aleator::address::intern_stats;

    let mut ctx = MCMCContext::new();

    // Sample with many different indexed addresses
    for i in 0..100 {
        ctx.sample(("param", i), &normal(0.0, 1.0)).unwrap();
    }

    // Check interning stats
    let stats = intern_stats();
    println!("Intern stats after 100 indexed addresses:");
    println!("  Total interned: {}", stats.total_interned);
    println!("  Memory usage: {} bytes", stats.memory_bytes);

    // Should have interned only the base string "param"
    // Plus any other strings from test initialization
    assert!(
        stats.total_interned < 10,
        "Too many strings interned: {}",
        stats.total_interned
    );
}
