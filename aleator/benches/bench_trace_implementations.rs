//! Comprehensive benchmarks for different SMC trace implementations.
//!
//! This benchmark suite compares the performance characteristics of:
//! - `CompactSMCTrace`: Memory-efficient trace with inline storage
//! - `CowTrace`: Copy-on-Write trace for efficient resampling
//! - `ImmutableTraceData`: Immutable trace with arena storage
//!
//! We measure both CPU wall-clock time and memory usage patterns.

#![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

use aleator::auto_indexed;
use aleator::prelude::*;
use aleator::smc::SMCContext;
use aleator::smc::trace::{CompactSMCTrace, CowTrace, ImmutableTraceBuilder, TraceArena};
use aleator::{Context, IntoAddress};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::sync::Arc;
use std::time::Duration;

/// Benchmark trace creation and initialization
fn bench_trace_creation(c: &mut Criterion) {
    let mut group = c.benchmark_group("trace_creation");
    group.measurement_time(Duration::from_secs(10));

    // Benchmark empty trace creation
    group.bench_function("compact_empty", |b| {
        b.iter(|| black_box(CompactSMCTrace::new()));
    });

    group.bench_function("cow_empty", |b| {
        let arena = Arc::new(TraceArena::new());
        b.iter(|| black_box(CowTrace::new_with_arena(Arc::clone(&arena))));
    });

    group.bench_function("immutable_builder_empty", |b| {
        b.iter(|| black_box(ImmutableTraceBuilder::new()));
    });

    group.finish();
}

/// Benchmark adding sites to traces
fn bench_trace_insertion(c: &mut Criterion) {
    let mut group = c.benchmark_group("trace_insertion");
    group.measurement_time(Duration::from_secs(10));

    let sizes = [10, 50, 100, 500, 1000];

    for &size in &sizes {
        // CompactSMCTrace insertion
        group.bench_with_input(BenchmarkId::new("compact", size), &size, |b, &n| {
            b.iter(|| {
                let mut trace = CompactSMCTrace::new();
                for i in 0..n {
                    trace
                        .add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0)
                        .unwrap();
                }
                black_box(trace)
            });
        });

        // CowTrace insertion
        group.bench_with_input(BenchmarkId::new("cow", size), &size, |b, &n| {
            let arena = Arc::new(TraceArena::new());
            b.iter(|| {
                let mut trace = CowTrace::new_with_arena(Arc::clone(&arena));
                for i in 0..n {
                    trace
                        .add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0)
                        .unwrap();
                }
                black_box(trace)
            });
        });

        // ImmutableTraceBuilder insertion
        group.bench_with_input(BenchmarkId::new("immutable_builder", size), &size, |b, &n| {
            b.iter(|| {
                let mut builder = ImmutableTraceBuilder::with_capacity(n);
                for i in 0..n {
                    builder.add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0);
                }
                black_box(builder.build())
            });
        });
    }

    group.finish();
}

/// Benchmark trace lookup operations
fn bench_trace_lookup(c: &mut Criterion) {
    let mut group = c.benchmark_group("trace_lookup");
    group.measurement_time(Duration::from_secs(10));

    let sizes = [10, 100, 1000];

    for &size in &sizes {
        // Create populated traces
        let mut compact = CompactSMCTrace::new();
        let arena = Arc::new(TraceArena::new());
        let mut cow = CowTrace::new_with_arena(Arc::clone(&arena));
        let mut builder = ImmutableTraceBuilder::with_capacity(size);

        for i in 0..size {
            let addr = auto_indexed(i).into_address();
            let value = i as f64;
            let log_prob = -(i as f64).powi(2) / 2.0;

            compact.add_sample(addr, value, log_prob).unwrap();
            cow.add_sample(addr, value, log_prob).unwrap();
            builder.add_sample(addr, value, log_prob);
        }

        let immutable = builder.build();
        let immutable_ref = arena.insert(immutable);
        let immutable_cow = CowTrace::from_base(Arc::clone(&arena), immutable_ref);

        // Benchmark lookups
        group.bench_with_input(BenchmarkId::new("compact_hit", size), &size, |b, &n| {
            let addr = auto_indexed(n / 2).into_address();
            b.iter(|| black_box(compact.get(&addr)));
        });

        group.bench_with_input(BenchmarkId::new("cow_hit", size), &size, |b, &n| {
            let addr = auto_indexed(n / 2).into_address();
            b.iter(|| black_box(cow.get(&addr)));
        });

        group.bench_with_input(BenchmarkId::new("immutable_hit", size), &size, |b, &n| {
            let addr = auto_indexed(n / 2).into_address();
            b.iter(|| black_box(immutable_cow.get(&addr)));
        });

        // Benchmark misses
        group.bench_with_input(BenchmarkId::new("compact_miss", size), &size, |b, _| {
            let addr = "missing".into_address();
            b.iter(|| black_box(compact.get(&addr)));
        });

        group.bench_with_input(BenchmarkId::new("cow_miss", size), &size, |b, _| {
            let addr = "missing".into_address();
            b.iter(|| black_box(cow.get(&addr)));
        });

        group.bench_with_input(BenchmarkId::new("immutable_miss", size), &size, |b, _| {
            let addr = "missing".into_address();
            b.iter(|| black_box(immutable_cow.get(&addr)));
        });
    }

    group.finish();
}

/// Benchmark trace cloning (critical for SMC resampling)
fn bench_trace_cloning(c: &mut Criterion) {
    let mut group = c.benchmark_group("trace_cloning");
    group.measurement_time(Duration::from_secs(15));

    let sizes = [10, 100, 1000];

    for &size in &sizes {
        // Create populated traces
        let mut compact = CompactSMCTrace::new();
        let arena = Arc::new(TraceArena::new());
        let mut cow = CowTrace::new_with_arena(Arc::clone(&arena));
        let mut builder = ImmutableTraceBuilder::with_capacity(size);

        for i in 0..size {
            let addr = auto_indexed(i).into_address();
            let value = i as f64;
            let log_prob = -(i as f64).powi(2) / 2.0;

            compact.add_sample(addr, value, log_prob).unwrap();
            cow.add_sample(addr, value, log_prob).unwrap();
            builder.add_sample(addr, value, log_prob);
        }

        // Consolidate the CoW trace to test arena-based cloning
        let cow_consolidated = cow.consolidate();

        // Benchmark cloning
        group.bench_with_input(BenchmarkId::new("compact", size), &size, |b, _| {
            b.iter(|| black_box(compact.clone()));
        });

        group.bench_with_input(BenchmarkId::new("cow_delta", size), &size, |b, _| {
            b.iter(|| black_box(cow.clone()));
        });

        group.bench_with_input(BenchmarkId::new("cow_consolidated", size), &size, |b, _| {
            b.iter(|| black_box(cow_consolidated.clone()));
        });
    }

    group.finish();
}

/// Benchmark memory usage patterns
fn bench_memory_efficiency(c: &mut Criterion) {
    let mut group = c.benchmark_group("trace_memory");
    group.measurement_time(Duration::from_secs(10));

    // Measure memory usage for different trace sizes
    let sizes = [10, 100, 1000];

    for &size in &sizes {
        group.bench_with_input(BenchmarkId::new("compact_size", size), &size, |b, &n| {
            b.iter(|| {
                let mut trace = CompactSMCTrace::new();
                for i in 0..n {
                    trace
                        .add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0)
                        .unwrap();
                }
                black_box(std::mem::size_of_val(&trace))
            });
        });

        group.bench_with_input(BenchmarkId::new("cow_size", size), &size, |b, &n| {
            let arena = Arc::new(TraceArena::new());
            b.iter(|| {
                let mut trace = CowTrace::new_with_arena(Arc::clone(&arena));
                for i in 0..n {
                    trace
                        .add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0)
                        .unwrap();
                }
                black_box(std::mem::size_of_val(&trace))
            });
        });
    }

    group.finish();
}

/// Benchmark realistic SMC workload with different trace types
fn bench_smc_workload(c: &mut Criterion) {
    let mut group = c.benchmark_group("smc_workload");
    group.measurement_time(Duration::from_secs(20));

    // Simulate SMC particle resampling workload
    group.bench_function("compact_resampling", |b| {
        b.iter_batched(
            || {
                // Setup: create 100 particles
                let mut particles = Vec::with_capacity(100);
                for p in 0..100 {
                    let mut ctx = SMCContext::new();
                    for i in 0..50 {
                        ctx.sample(auto_indexed(i), &normal(f64::from(p), 1.0)).unwrap();
                    }
                    particles.push(ctx.clone_trace());
                }
                particles
            },
            |particles| {
                // Simulate resampling: clone particles based on weights
                let mut new_particles = Vec::with_capacity(100);
                for i in 0..100 {
                    // Simulate weighted resampling by cloning different particles
                    let idx = (i * 7) % 100; // Deterministic but non-uniform
                    new_particles.push(particles[idx].clone());
                }
                black_box(new_particles)
            },
            criterion::BatchSize::SmallInput,
        );
    });

    // Note: We can't easily benchmark CoW traces in the same way since they're not
    // currently exposed through SMCContext, but the cloning benchmarks above
    // demonstrate their performance characteristics.

    group.finish();
}

criterion_group!(
    benches,
    bench_trace_creation,
    bench_trace_insertion,
    bench_trace_lookup,
    bench_trace_cloning,
    bench_memory_efficiency,
    bench_smc_workload
);
criterion_main!(benches);
