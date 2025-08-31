//! Benchmarks for the address interning system.
//!
//! These benchmarks measure the performance of different address types
//! and interning strategies to ensure optimal performance.

#![allow(clippy::arithmetic_side_effects)] // Benchmark loops with known bounds
#![allow(clippy::indexing_slicing)] // Benchmark data is controlled
#![allow(clippy::collection_is_never_read)] // Collections are used for benchmarking purposes

use aleator_address::address::{clear_intern_pool, intern_string};
use aleator_address::{Address, IntoAddress, auto, auto_indexed};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::collections::HashMap;
use std::hint::black_box;

fn bench_address_creation(c: &mut Criterion) {
    let mut group = c.benchmark_group("address_creation");

    // Benchmark string literal address
    group.bench_function("string_literal", |b| {
        b.iter(|| {
            let addr: Address = black_box("test_param").into_address();
            black_box(addr);
        });
    });

    // Benchmark owned String address
    group.bench_function("owned_string", |b| {
        b.iter(|| {
            let s = String::from("test_param");
            let addr: Address = black_box(s).into_address();
            black_box(addr);
        });
    });

    // Benchmark formatted String address
    group.bench_function("formatted_string", |b| {
        let mut i = 0;
        b.iter(|| {
            let addr: Address = black_box(format!("param_{i}")).into_address();
            i += 1;
            black_box(addr);
        });
    });

    // Benchmark tuple address
    group.bench_function("tuple_address", |b| {
        let mut i = 0;
        b.iter(|| {
            let addr: Address = black_box(("param", i)).into_address();
            i += 1;
            black_box(addr);
        });
    });

    // Benchmark auto() address
    group.bench_function("auto_address", |b| {
        b.iter(|| {
            let addr = black_box(auto());
            black_box(addr);
        });
    });

    // Benchmark auto_indexed() address
    group.bench_function("auto_indexed_address", |b| {
        let mut i = 0;
        b.iter(|| {
            let addr = black_box(auto_indexed(i));
            i += 1;
            black_box(addr);
        });
    });

    // Benchmark pre-interned address
    group.bench_function("pre_interned", |b| {
        let addr = "pre_interned_param".into_address();
        b.iter(|| {
            let result: Address = black_box(addr).into_address();
            black_box(result);
        });
    });

    // Benchmark const address
    group.bench_function("const_address", |b| {
        const ADDR: Address = Address::const_new(42);
        b.iter(|| {
            black_box(ADDR);
        });
    });

    group.finish();
}

fn bench_string_interning(c: &mut Criterion) {
    let mut group = c.benchmark_group("string_interning");

    // Benchmark first-time interning
    group.bench_function("first_intern", |b| {
        b.iter_with_setup(
            || {
                clear_intern_pool();
                format!("unique_string_{}", fastrand::u32(..))
            },
            |s| {
                let id = black_box(intern_string(&s));
                black_box(id);
            },
        );
    });

    // Benchmark repeated interning
    group.bench_function("repeated_intern", |b| {
        let test_str = "repeated_intern_test";
        // Pre-intern to ensure it's in the pool
        let _ = intern_string(test_str);

        b.iter(|| {
            let id = black_box(intern_string(black_box(test_str)));
            black_box(id);
        });
    });

    // Benchmark interning with varying string lengths
    for len in [10, 50, 100, 500] {
        group.bench_with_input(BenchmarkId::new("intern_by_length", len), &len, |b, &len| {
            let s = "x".repeat(len);
            b.iter(|| {
                let id = black_box(intern_string(black_box(&s)));
                black_box(id);
            });
        });
    }

    group.finish();
}

fn bench_address_in_hashmap(c: &mut Criterion) {
    let mut group = c.benchmark_group("hashmap_operations");

    // Setup different address types
    let string_addr = "string_key".into_address();
    let tuple_addr = ("tuple", 42).into_address();
    let auto_addr = auto();
    let auto_idx_addr = auto_indexed(100);

    // Create a HashMap with various addresses
    let mut map = HashMap::new();
    for i in 0..1000 {
        map.insert(format!("key_{i}").into_address(), f64::from(i));
    }
    map.insert(string_addr, 1001.0);
    map.insert(tuple_addr, 1002.0);
    map.insert(auto_addr, 1003.0);
    map.insert(auto_idx_addr, 1004.0);

    // Benchmark lookups for different address types
    group.bench_function("lookup_string", |b| {
        b.iter(|| {
            let value = black_box(map.get(&string_addr));
            black_box(value);
        });
    });

    group.bench_function("lookup_tuple", |b| {
        b.iter(|| {
            let value = black_box(map.get(&tuple_addr));
            black_box(value);
        });
    });

    group.bench_function("lookup_auto", |b| {
        b.iter(|| {
            let value = black_box(map.get(&auto_addr));
            black_box(value);
        });
    });

    group.bench_function("lookup_auto_indexed", |b| {
        b.iter(|| {
            let value = black_box(map.get(&auto_idx_addr));
            black_box(value);
        });
    });

    // Benchmark insertion
    group.bench_function("insert_new", |b| {
        let mut i = 2000;
        b.iter(|| {
            let addr = format!("new_key_{i}").into_address();
            map.insert(black_box(addr), black_box(f64::from(i)));
            i += 1;
        });
    });

    group.finish();
}

fn bench_address_patterns(c: &mut Criterion) {
    let mut group = c.benchmark_group("usage_patterns");

    // Benchmark time series pattern
    group.bench_function("time_series_auto_indexed", |b| {
        let mut addresses = Vec::new();
        b.iter(|| {
            addresses.clear();
            for t in 0..100 {
                addresses.push(black_box(auto_indexed(t)));
            }
        });
    });

    group.bench_function("time_series_tuple", |b| {
        let mut addresses = Vec::new();
        b.iter(|| {
            addresses.clear();
            for t in 0..100 {
                addresses.push(black_box(("time", t).into_address()));
            }
        });
    });

    group.bench_function("time_series_format", |b| {
        let mut addresses = Vec::new();
        b.iter(|| {
            addresses.clear();
            for t in 0..100 {
                addresses.push(black_box(format!("time_{t}").into_address()));
            }
        });
    });

    // Benchmark hierarchical pattern
    group.bench_function("hierarchical_nested", |b| {
        let mut addresses = Vec::new();
        b.iter(|| {
            addresses.clear();
            for group in 0..10 {
                for item in 0..10 {
                    let addr = ("group", group * 10 + item).into_address();
                    addresses.push(black_box(addr));
                }
            }
        });
    });

    group.finish();
}

fn bench_memory_usage(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_patterns");

    // Benchmark memory impact of different addressing strategies
    group.bench_function("many_unique_strings", |b| {
        b.iter_with_setup(clear_intern_pool, |()| {
            let mut addresses = Vec::new();
            for i in 0..1000 {
                addresses.push(format!("param_{i}").into_address());
            }
            black_box(addresses);
        });
    });

    group.bench_function("many_indexed_same_base", |b| {
        b.iter_with_setup(clear_intern_pool, |()| {
            let mut addresses = Vec::new();
            for i in 0..1000 {
                addresses.push(("param", i).into_address());
            }
            black_box(addresses);
        });
    });

    group.bench_function("many_auto_indexed", |b| {
        b.iter(|| {
            let mut addresses = Vec::new();
            for i in 0..1000 {
                addresses.push(auto_indexed(i));
            }
            black_box(addresses);
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_address_creation,
    bench_string_interning,
    bench_address_in_hashmap,
    bench_address_patterns,
    bench_memory_usage
);

criterion_main!(benches);
