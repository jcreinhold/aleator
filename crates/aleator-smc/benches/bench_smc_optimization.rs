//! Benchmarks to measure SMC optimization improvements.

#![allow(clippy::unwrap_used)]

use aleator_address::auto_indexed;
use aleator_distributions::normal;
use aleator_model::Context;
use aleator_smc::{SMC, SMCConfig, SMCContext};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Benchmark trace operations with different addressing strategies
fn bench_addressing(c: &mut Criterion) {
    let mut group = c.benchmark_group("smc_addressing");

    // Test different address types
    let sizes = [10, 100, 1000];

    for &size in &sizes {
        // Format! addressing (old approach)
        group.bench_with_input(BenchmarkId::new("format", size), &size, |b, &n| {
            b.iter(|| {
                let mut ctx = SMCContext::new();
                for i in 0..n {
                    let addr = format!("x_{i}");
                    ctx.sample(addr, &normal(0.0, 1.0)).unwrap();
                }
            });
        });

        // auto_indexed addressing (most optimized)
        group.bench_with_input(BenchmarkId::new("auto_indexed", size), &size, |b, &n| {
            b.iter(|| {
                let mut ctx = SMCContext::new();
                for i in 0..n {
                    ctx.sample(auto_indexed(i), &normal(0.0, 1.0)).unwrap();
                }
            });
        });
    }

    group.finish();
}

/// Benchmark trace cloning performance
fn bench_trace_cloning(c: &mut Criterion) {
    let mut group = c.benchmark_group("smc_trace_cloning");

    let sizes = [10, 50, 100, 500];

    for &size in &sizes {
        group.bench_with_input(BenchmarkId::new("clone", size), &size, |b, &n| {
            let mut ctx = SMCContext::new();

            // Populate trace
            for i in 0..n {
                ctx.sample(auto_indexed(i), &normal(0.0, 1.0)).unwrap();
                ctx.observe(auto_indexed(i), &normal(0.0, 0.5), 0.0).unwrap();
            }

            let trace = ctx.clone_trace();

            b.iter(|| black_box(trace.clone()));
        });
    }

    group.finish();
}

/// Benchmark full SMC algorithm performance
fn bench_smc_algorithm(c: &mut Criterion) {
    let mut group = c.benchmark_group("smc_algorithm");
    group.measurement_time(std::time::Duration::from_secs(10));

    let particle_counts = [100, 500, 1000];
    let time_steps = 50;

    for &n_particles in &particle_counts {
        group.bench_with_input(BenchmarkId::new("state_space", n_particles), &n_particles, |b, &n| {
            let config = SMCConfig::default().particles(n).resampling_threshold(0.5);

            // Generate synthetic observations
            let observations: Vec<f64> = (0..time_steps).map(|_| 0.0).collect();

            b.iter(|| {
                let smc = SMC::new();

                let result = smc
                    .run(
                        |ctx, _obs, prev_state: Option<&f64>, t| {
                            let state = if let Some(&prev) = prev_state {
                                // Transition: x_t = 0.9 * x_{t-1} + noise
                                ctx.sample(auto_indexed(t), &normal(0.9 * prev, 0.1))?
                            } else {
                                // Initial state
                                ctx.sample(auto_indexed(0), &normal(0.0, 1.0))?
                            };

                            // Observation: y_t = x_t + noise
                            ctx.observe(auto_indexed(t), &normal(state, 0.5), 0.0)?;

                            Ok(state)
                        },
                        &observations,
                        &config,
                    )
                    .unwrap();

                black_box(result.mean())
            });
        });
    }

    group.finish();
}

/// Benchmark memory usage patterns
fn bench_memory_efficiency(c: &mut Criterion) {
    let mut group = c.benchmark_group("smc_memory");

    group.bench_function("trace_size_100_sites", |b| {
        b.iter(|| {
            let mut ctx = SMCContext::new();

            // Add 100 sites
            for i in 0..100 {
                ctx.sample(auto_indexed(i), &normal(i as f64, 1.0)).unwrap();
            }

            let trace = ctx.clone_trace();
            black_box(std::mem::size_of_val(&trace))
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_addressing,
    bench_trace_cloning,
    bench_smc_algorithm,
    bench_memory_efficiency
);
criterion_main!(benches);
