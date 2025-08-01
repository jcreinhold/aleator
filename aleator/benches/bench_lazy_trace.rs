//! Benchmarks for lazy trace performance.

#![allow(clippy::unwrap_used)]

use aleator::prelude::*;
use aleator::smc::{SMCContext, SMCTrace, TraceGenerator};
use aleator::{Context, ContextError, IntoAddress};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Simple model that uses static addresses.
fn static_model(ctx: &mut SMCContext, n: usize) -> Result<f64, ContextError> {
    let mut sum = 0.0;
    for i in 0..n {
        sum += ctx.sample(format!("x_{i}"), &normal(0.0, 1.0))?;
    }
    Ok(sum)
}

/// Model that uses time-indexed addresses that grow dynamically.
fn dynamic_model(ctx: &mut SMCContext, _n: usize, time: usize) -> Result<f64, ContextError> {
    let mut sum = 0.0;
    // Sample from previous time steps (if replaying)
    for t in 0..time {
        sum += ctx.sample(format!("x_t{t}"), &normal(0.0, 1.0))?;
    }
    // Sample new value for current time
    sum += ctx.sample(format!("x_t{time}"), &normal(sum, 0.1))?;
    Ok(sum)
}

fn bench_trace_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("trace_operations");

    // Benchmark trace creation
    group.bench_function("create_empty_trace", |b| {
        b.iter(|| black_box(SMCTrace::new()));
    });

    // Benchmark adding sites
    group.bench_function("add_100_sites", |b| {
        b.iter(|| {
            let mut trace = SMCTrace::new();
            for i in 0..100 {
                trace
                    .add_sample(
                        format!("x_{i}").into_address(),
                        f64::from(i),
                        -f64::from(i).powi(2) / 2.0,
                    )
                    .unwrap();
            }
            black_box(trace)
        });
    });

    // Benchmark trace lookup
    let mut trace = SMCTrace::new();
    for i in 0..100 {
        trace
            .add_sample(
                format!("x_{i}").into_address(),
                f64::from(i),
                -f64::from(i).powi(2) / 2.0,
            )
            .unwrap();
    }

    group.bench_function("lookup_existing_address", |b| {
        let addr = "x_50".into_address();
        b.iter(|| black_box(trace.get(&addr)));
    });

    group.bench_function("lookup_missing_address", |b| {
        let addr = "missing".into_address();
        b.iter(|| black_box(trace.get(&addr)));
    });

    group.finish();
}

fn bench_lazy_generation(c: &mut Criterion) {
    let mut group = c.benchmark_group("lazy_generation");

    // Create a generator that provides values for time-indexed addresses
    #[derive(Debug, Clone)]
    struct BenchmarkGenerator;

    impl TraceGenerator for BenchmarkGenerator {
        fn generate(&self, address: &aleator::Address) -> Option<(f64, f64)> {
            // Simulate computation for generation
            if address.as_str().starts_with("dynamic_") {
                Some((1.0, -0.5))
            } else {
                None
            }
        }

        fn clone_box(&self) -> Box<dyn TraceGenerator> {
            Box::new(self.clone())
        }
    }

    let mut trace = SMCTrace::new();
    trace.set_generator(Box::new(BenchmarkGenerator));

    // Add some materialized values
    for i in 0..50 {
        trace
            .add_sample(
                format!("static_{i}").into_address(),
                f64::from(i),
                -f64::from(i).powi(2) / 2.0,
            )
            .unwrap();
    }

    group.bench_function("lookup_materialized", |b| {
        let addr = "static_25".into_address();
        b.iter(|| black_box(trace.get(&addr)));
    });

    group.bench_function("lookup_generated_cached", |b| {
        // First access to warm the cache
        let addr = "dynamic_test".into_address();
        let _ = trace.get(&addr);

        b.iter(|| black_box(trace.get(&addr)));
    });

    group.bench_function("lookup_generated_fresh", |b| {
        let mut i = 0;
        b.iter(|| {
            let addr = format!("dynamic_{i}").into_address();
            i += 1;
            black_box(trace.get(&addr))
        });
    });

    group.finish();
}

fn bench_model_execution(c: &mut Criterion) {
    let mut group = c.benchmark_group("model_execution");

    for n in [10, 50, 100] {
        group.bench_with_input(BenchmarkId::new("static_model", n), &n, |b, &n| {
            b.iter(|| {
                let mut ctx = SMCContext::new();
                black_box(static_model(&mut ctx, n))
            });
        });
    }

    // Benchmark dynamic model with replay
    group.bench_function("dynamic_model_with_replay", |b| {
        b.iter_batched(
            || {
                // Setup: create initial trace for each iteration
                let mut ctx = SMCContext::new();
                let _ = dynamic_model(&mut ctx, 10, 0).unwrap();
                let trace_t0 = ctx.clone_trace();

                let mut ctx2 = SMCContext::new();
                ctx2.set_replay_trace(trace_t0);
                let _ = dynamic_model(&mut ctx2, 10, 1).unwrap();
                ctx2.clone_trace()
            },
            |initial_trace| {
                let mut ctx = SMCContext::new();
                ctx.set_replay_trace(initial_trace);
                // This will replay t=0,1 and sample fresh for t=2
                black_box(dynamic_model(&mut ctx, 10, 2))
            },
            criterion::BatchSize::SmallInput,
        );
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_trace_operations,
    bench_lazy_generation,
    bench_model_execution
);
criterion_main!(benches);
