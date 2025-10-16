//! Benchmarks for `observe_many` optimization.

#![allow(clippy::unwrap_used)]

use aleator_core::IntoAddress;
use aleator_core::distributions::normal;
use aleator_mcmc::MCMCContext;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Benchmark individual vs many observations.
fn bench_observation_methods(c: &mut Criterion) {
    let mut group = c.benchmark_group("observation_methods");

    for size in [10, 100, 1000, 10000] {
        // Generate test data
        let data: Vec<f64> = (0..size).map(|i| f64::from(i) / 100.0).collect();
        let distribution = normal(50.0, 10.0);

        group.bench_with_input(BenchmarkId::new("individual", size), &size, |b, _| {
            b.iter(|| {
                let mut ctx = MCMCContext::new();
                for (i, &value) in data.iter().enumerate() {
                    ctx.observe(format!("obs_{i}"), &distribution, black_box(value))
                        .unwrap();
                }
                black_box(ctx.log_prob())
            });
        });

        group.bench_with_input(BenchmarkId::new("many", size), &size, |b, _| {
            b.iter(|| {
                let mut ctx = MCMCContext::new();
                ctx.observe_many("obs", &distribution, black_box(&data)).unwrap();
                black_box(ctx.log_prob())
            });
        });
    }

    group.finish();
}

/// Benchmark `observe_many` in replay mode.
fn bench_many_replay(c: &mut Criterion) {
    let mut group = c.benchmark_group("many_replay");

    for size in [100, 1000, 10000] {
        let data: Vec<f64> = (0..size).map(|i| f64::from(i) / 100.0).collect();

        // Setup initial trace
        let mut ctx = MCMCContext::with_seed(42);
        let mu = ctx.sample("mu", &normal(0.0, 10.0)).unwrap();
        ctx.observe_many("obs", &normal(mu, 1.0), &data).unwrap();
        let trace = ctx.clone_trace();

        group.bench_with_input(BenchmarkId::new("in_place_replay", size), &size, |b, _| {
            b.iter(|| {
                // Update parameter
                let mut modified_trace = trace.clone();
                modified_trace.update_value(&"mu".into_address(), 3.0, 0.0).unwrap();

                let mut replay_ctx = MCMCContext::new();
                let (updated_trace, ()) = replay_ctx
                    .replay_with_trace_inplace(modified_trace, |ctx| {
                        // Replay with many observations
                        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
                        ctx.observe_many("obs", &normal(mu, 1.0), &data)?;
                        Ok(())
                    })
                    .unwrap();

                black_box(updated_trace.total_log_prob())
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_observation_methods, bench_many_replay);
criterion_main!(benches);
