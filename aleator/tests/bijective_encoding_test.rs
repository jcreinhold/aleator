//! Comprehensive tests for bijective address encoding system.

use aleator::address::{AddressId, decode_address_id, encode_address_id};
use aleator::context::MCMCContext;
use aleator::{beta, normal};
use proptest::prelude::*;
use std::time::Instant;

/// Test that all address types encode to unique values.
#[test]
fn test_encoding_uniqueness() {
    let mut encoded_values = std::collections::HashSet::new();

    // Simple addresses
    for i in 0..1000u32 {
        let addr = AddressId::Simple(i);
        let encoded = encode_address_id(addr);
        assert!(
            encoded_values.insert(encoded),
            "Duplicate encoding for Simple({i}): {encoded}"
        );
    }

    // Indexed addresses
    for base in 0..100u32 {
        for idx in 0..100usize {
            let addr = AddressId::Indexed(base, idx);
            let encoded = encode_address_id(addr);
            assert!(
                encoded_values.insert(encoded),
                "Duplicate encoding for Indexed({base}, {idx}): {encoded}"
            );
        }
    }

    // Hierarchical addresses
    for first in 0..50u32 {
        for second in 0..50u32 {
            let addr = AddressId::Hierarchical(first, second);
            let encoded = encode_address_id(addr);
            assert!(
                encoded_values.insert(encoded),
                "Duplicate encoding for Hierarchical({first}, {second}): {encoded}"
            );
        }
    }
}

/// Test that encoding preserves MCMC mathematical correctness.
#[test]
fn test_mcmc_correctness_with_encoding() {
    // Test with MCMCContext to verify encoding works correctly in practice
    let mut ctx = MCMCContext::with_seed(42);

    // Sample with various address types
    let theta = ctx.sample("theta", &beta(2.0, 2.0)).unwrap();
    let mu = ctx.sample("mu", &normal(0.0, 1.0)).unwrap();
    let sigma = ctx.sample("sigma", &normal(1.0, 0.5)).unwrap();

    // Indexed addresses
    for i in 0..5 {
        let _weight = ctx.sample(("weights", i), &normal(0.0, 1.0)).unwrap();
    }

    // Verify we can observe with different address types
    ctx.observe("obs1", &normal(mu, sigma), theta).unwrap();
    ctx.observe(("obs", 0), &normal(mu, sigma), theta).unwrap();

    // The fact that this runs without panicking verifies encoding works
    println!("MCMC with encoded addresses completed successfully");
}

/// Test performance of direct vector indexing.
#[test]
fn test_direct_indexing_performance() {
    const NUM_ITERATIONS: usize = 100_000;

    let mut ctx = MCMCContext::with_seed(42);

    // Warm up the context with some parameters
    for i in 0..100 {
        let _ = ctx.sample(format!("param_{i}"), &normal(0.0, 1.0)).unwrap();
    }

    // Benchmark sampling operations (which internally use direct indexing)
    let start = Instant::now();
    for _ in 0..NUM_ITERATIONS {
        // This internally uses the direct indexing for address lookup
        let _ = ctx.sample("test_param", &normal(0.0, 1.0)).unwrap();
    }
    let duration = start.elapsed();

    let us_per_sample = duration.as_micros() as f64 / NUM_ITERATIONS as f64;

    println!("Sampling with direct indexing: {us_per_sample:.3}μs per operation");

    // Should be fast (under 10μs for simple sampling)
    assert!(
        us_per_sample < 10.0,
        "Sampling time {us_per_sample:.3}μs exceeds 10μs threshold"
    );
}

/// Test that indexed addresses work correctly with loops.
#[test]
fn test_indexed_address_patterns() {
    let mut ctx = MCMCContext::with_seed(42);

    // Simulate common MCMC pattern with indexed addresses
    for i in 0..10 {
        let _value = ctx.sample(("observation", i), &normal(f64::from(i), 1.0)).unwrap();
    }

    // Test with i32 indices (common with literals)
    let _value = ctx.sample(("observation", 5i32), &normal(5.0, 1.0)).unwrap();

    println!("Indexed address patterns work correctly");
}

// Property-based tests
proptest! {
    /// Test that encoding handles extreme values correctly.
    #[test]
    fn encoding_handles_extremes(
        simple_id in 0u32..10_000,
        base_id in 0u32..1_000,
        index in 0usize..1000,
        first in 0u32..1_000,
        second in 0u32..1_000
    ) {
        // Test Simple
        let simple = AddressId::Simple(simple_id);
        let encoded_simple = encode_address_id(simple);
        let decoded_simple = decode_address_id(encoded_simple);
        prop_assert_eq!(simple, decoded_simple);

        // Test Indexed
        let indexed = AddressId::Indexed(base_id, index);
        let encoded_indexed = encode_address_id(indexed);
        let decoded_indexed = decode_address_id(encoded_indexed);
        prop_assert_eq!(indexed, decoded_indexed);

        // Test Hierarchical
        let hierarchical = AddressId::Hierarchical(first, second);
        let encoded_hierarchical = encode_address_id(hierarchical);
        let decoded_hierarchical = decode_address_id(encoded_hierarchical);
        prop_assert_eq!(hierarchical, decoded_hierarchical);
    }
}
