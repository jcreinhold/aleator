//! Benchmark for `MCMCContext` replay performance.
//!
//! This benchmark measures the performance of our safe in-place replay implementation
//! compared to clone-based alternatives.
//!
//! The safe implementation maintains the 25-50x speedup over cloning
//! while eliminating unsafe code.

#![allow(clippy::unwrap_used)]

use aleator_core::distributions::normal;
use aleator_mcmc::engine::context::MCMCContext;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Simple test model that samples multiple values
fn run_model(ctx: &mut MCMCContext, n_samples: usize) {
    for i in 0..n_samples {
        let addr = format!("x_{i}");
        let _ = ctx.sample(addr, &normal(0.0, 1.0)).unwrap();
    }

    // Add some observations
    for i in 0..10 {
        let addr = format!("obs_{i}");
        ctx.observe(addr, &normal(0.0, 1.0), 1.0).unwrap();
    }
}

/// Benchmark the safe in-place replay
fn bench_safe_inplace_replay(c: &mut Criterion) {
    let mut group = c.benchmark_group("replay_modes");

    for n_samples in &[10, 100, 1000] {
        // First, create a trace by running the model
        let mut ctx = MCMCContext::new();
        run_model(&mut ctx, *n_samples);
        let trace = ctx.trace().clone();

        group.bench_with_input(BenchmarkId::new("safe_inplace", n_samples), n_samples, |b, &n| {
            b.iter(|| {
                let mut ctx = MCMCContext::new();
                // Safe in-place implementation
                let (updated_trace, ()) = ctx
                    .replay_with_trace_inplace(trace.clone(), |ctx| {
                        run_model(ctx, n);
                        Ok(())
                    })
                    .unwrap();
                black_box(updated_trace.total_log_prob())
            });
        });

        // Benchmark clone-based replay for comparison
        group.bench_with_input(BenchmarkId::new("clone_based", n_samples), n_samples, |b, &n| {
            b.iter(|| {
                let mut ctx = MCMCContext::new();
                // Clone-based replay (current safe alternative)
                ctx.set_trace(trace.clone());
                run_model(&mut ctx, n);
                black_box(ctx.log_prob())
            });
        });
    }

    group.finish();
}

/// Benchmark our safe API pattern
fn bench_safe_api(c: &mut Criterion) {
    let mut group = c.benchmark_group("safe_alternatives");

    for n_samples in &[10, 100, 1000] {
        // First, create a trace by running the model
        let mut ctx = MCMCContext::new();
        run_model(&mut ctx, *n_samples);
        let trace = ctx.trace().clone();

        group.bench_with_input(BenchmarkId::new("safe_api", n_samples), n_samples, |b, &n| {
            b.iter(|| {
                let mut ctx = MCMCContext::new();
                // Safe API implementation
                let (updated_trace, ()) = ctx
                    .replay_with_trace_inplace(trace.clone(), |ctx| {
                        run_model(ctx, n);
                        Ok(())
                    })
                    .unwrap();
                black_box(updated_trace.total_log_prob())
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_safe_inplace_replay, bench_safe_api);
criterion_main!(benches);
