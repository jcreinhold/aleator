//! Benchmarks for the minimal aleator-address API.
//!
//! Measures the performance characteristics that users will actually experience
//! when using the three public API functions.

use aleator_address::{Address, here};
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Benchmark the `here()` function in various scenarios.
fn bench_here(c: &mut Criterion) {
    let mut group = c.benchmark_group("here");

    // Single call performance
    group.bench_function("single_call", |b| {
        b.iter(|| {
            let addr = here();
            black_box(addr)
        });
    });

    // Loop performance - simulating real usage
    group.bench_function("loop_100_iterations", |b| {
        b.iter(|| {
            let mut addresses = Vec::with_capacity(100);
            for _ in 0..100 {
                addresses.push(here());
            }
            black_box(addresses)
        });
    });

    // Nested loop performance
    group.bench_function("nested_loops_10x10", |b| {
        b.iter(|| {
            let mut addresses = Vec::with_capacity(100);
            for _ in 0..10 {
                for _ in 0..10 {
                    addresses.push(here());
                }
            }
            black_box(addresses)
        });
    });

    group.finish();
}

/// Benchmark string to Address conversions.
fn bench_string_conversion(c: &mut Criterion) {
    let mut group = c.benchmark_group("string_conversion");

    // &str literal conversion
    group.bench_function("str_literal", |b| {
        b.iter(|| {
            let addr: Address = "parameter_name".into();
            black_box(addr)
        });
    });

    // Multiple unique strings
    group.bench_function("10_unique_strings", |b| {
        let strings = [
            "param1", "param2", "param3", "param4", "param5", "param6", "param7", "param8", "param9", "param10",
        ];
        b.iter(|| {
            let mut addresses = Vec::with_capacity(10);
            for s in &strings {
                let addr: Address = (*s).into();
                addresses.push(addr);
            }
            black_box(addresses)
        });
    });

    // Same string repeated (interning performance)
    group.bench_function("same_string_100_times", |b| {
        b.iter(|| {
            let mut addresses = Vec::with_capacity(100);
            for _ in 0..100 {
                let addr: Address = "repeated".into();
                addresses.push(addr);
            }
            black_box(addresses)
        });
    });

    group.finish();
}

/// Benchmark indexed address creation.
fn bench_indexed_addresses(c: &mut Criterion) {
    let mut group = c.benchmark_group("indexed_addresses");

    // Single indexed address
    group.bench_function("single_indexed", |b| {
        b.iter(|| {
            let addr: Address = ("base", 42).into();
            black_box(addr)
        });
    });

    // Sequential indices
    group.bench_function("sequential_100", |b| {
        b.iter(|| {
            let mut addresses = Vec::with_capacity(100);
            for i in 0..100 {
                let addr: Address = ("param", i).into();
                addresses.push(addr);
            }
            black_box(addresses)
        });
    });

    // i32 index conversion
    group.bench_function("i32_index", |b| {
        b.iter(|| {
            let addr: Address = ("base", 42i32).into();
            black_box(addr)
        });
    });

    group.finish();
}

/// Benchmark realistic usage patterns.
fn bench_realistic_patterns(c: &mut Criterion) {
    let mut group = c.benchmark_group("realistic_patterns");

    // Simulate a Markov chain with mixed address types
    group.bench_function("mcmc_iteration", |b| {
        b.iter(|| {
            // Global parameters
            let mu: Address = "mu".into();
            let sigma: Address = "sigma".into();

            // Time series with here()
            let mut observations = Vec::with_capacity(50);
            for _ in 0..50 {
                observations.push(here());
            }

            // Indexed parameters
            let mut states: Vec<Address> = Vec::with_capacity(50);
            for i in 0..50 {
                states.push(("state", i).into());
            }

            black_box((mu, sigma, observations, states))
        });
    });

    // Hierarchical model pattern
    group.bench_function("hierarchical_model", |b| {
        b.iter(|| {
            let mut addresses = Vec::new();

            // Global hyperparameters
            addresses.push("alpha".into());
            addresses.push("beta".into());

            // Group-level parameters
            for g in 0..5 {
                addresses.push(("group_mean", g).into());
                addresses.push(("group_var", g).into());
            }

            // Individual observations
            for _ in 0..100 {
                addresses.push(here());
            }

            black_box(addresses)
        });
    });

    group.finish();
}

/// Benchmark address display/formatting.
fn bench_display(c: &mut Criterion) {
    let mut group = c.benchmark_group("display");

    // Format here() address
    group.bench_function("format_here", |b| {
        let addr = here();
        b.iter(|| {
            let s = format!("{addr}");
            black_box(s)
        });
    });

    // Format string address
    group.bench_function("format_string", |b| {
        let addr: Address = "parameter".into();
        b.iter(|| {
            let s = format!("{addr}");
            black_box(s)
        });
    });

    // Format indexed address
    group.bench_function("format_indexed", |b| {
        let addr: Address = ("base", 42).into();
        b.iter(|| {
            let s = format!("{addr}");
            black_box(s)
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_here,
    bench_string_conversion,
    bench_indexed_addresses,
    bench_realistic_patterns,
    bench_display
);
criterion_main!(benches);
