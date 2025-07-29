//! Aleator Performance Benchmarks
//!
//! Focused benchmarks for critical code paths, specifically targeting:
//! 1. MCMC delta optimization performance
//! 2. Address system operations (MCMC dependency)
//! 3. Core distribution sampling (baseline)

use aleator::address::IntoAddress;
use aleator::context::MCMCContext;
use aleator::{beta, normal};
use aleator_core::distributions::Distribution;
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Address system benchmarks
// ============================================================================

/// Core address operations used in MCMC trace management.
fn bench_address_performance(c: &mut Criterion) {
    let mut group = c.benchmark_group("address_system");

    // Static addresses (most common in MCMC)
    group.bench_function("static_address", |b| {
        b.iter(|| black_box("theta".into_address()));
    });

    // Indexed addresses (for vectorized parameters)
    group.bench_function("indexed_address", |b| {
        b.iter(|| {
            let i = black_box(5);
            black_box(("obs", i).into_address())
        });
    });

    group.finish();
}

// ============================================================================
// Distribution sampling benchmarks
// ============================================================================

/// Core distribution sampling used in MCMC models.
fn bench_distribution_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("distribution_sampling");

    // Normal distribution (most common)
    group.bench_function("normal", |b| {
        let mut rng = fastrand::Rng::new();
        let dist = normal(0.0, 1.0);
        b.iter(|| black_box(dist.sample(&mut rng)));
    });

    // Beta distribution (used in beta-bernoulli model)
    group.bench_function("beta", |b| {
        let mut rng = fastrand::Rng::new();
        let dist = beta(2.0, 2.0);
        b.iter(|| black_box(dist.sample(&mut rng)));
    });

    group.finish();
}

// ============================================================================
// MCMC delta optimization benchmarks
// ============================================================================

/// Core MCMC performance benchmarks targeting delta optimization.
fn bench_mcmc_delta_performance(c: &mut Criterion) {
    let mut group = c.benchmark_group("mcmc_delta");
    group.sample_size(20);
    group.measurement_time(Duration::from_secs(60));

    // Beta-Bernoulli model: Tests delta-based proposal evaluation
    group.bench_function("beta_bernoulli", |b| {
        let observations = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0];

        b.iter(|| {
            let mut ctx = MCMCContext::with_seed(42);

            for _ in 0..black_box(1000) {
                let theta = ctx.sample("theta", &beta(2.0, 2.0))?;

                for (i, &obs) in observations.iter().enumerate() {
                    let addr = ("obs", i).into_address();
                    let mean = if obs > 0.5 { theta } else { 1.0 - theta };
                    let _ = ctx.sample(addr, &normal(mean, 0.1))?;
                }
            }

            Ok::<_, aleator::context::ContextError>(())
        });
    });

    group.finish();
}

// ============================================================================
// Large-scale observation benchmarks
// ============================================================================

/// Benchmarks for models with many observations (real-world statistical use cases).
///
/// This tests the optimized bijective encoding with 10K observations,
/// validating that the fixed constants eliminate the sparsity problem.
fn bench_large_observation_models(c: &mut Criterion) {
    let mut group = c.benchmark_group("large_observations");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    // Generate 10K synthetic observations
    let mut rng = fastrand::Rng::with_seed(42);
    let data: Vec<f64> = (0..10_000).map(|_| if rng.f64() < 0.7 { 1.0 } else { 0.0 }).collect();

    // Test MCMC performance with many observations
    group.bench_function("10k_observations_mcmc", |b| {
        // Setup model once
        let mut setup_ctx = MCMCContext::with_seed(42);

        // Parameters - use indexed addresses for efficiency
        for i in 0..10 {
            setup_ctx.sample(("param", i), &normal(0.0, 1.0)).unwrap();
        }

        // Many observations
        for (i, &value) in data.iter().enumerate() {
            setup_ctx.observe(("data", i), &normal(0.0, 1.0), value).unwrap();
        }

        let initial_trace = setup_ctx.clone_trace();

        b.iter(|| {
            let mut ctx = MCMCContext::with_seed(42);
            ctx.set_replay_trace(initial_trace.clone());

            // Simulate MCMC proposal and evaluation
            for iteration in 0..100 {
                // Propose new value for a parameter
                let param_idx = iteration % 10;

                // Sample new value using indexed address (no allocation)
                ctx.sample(("param", param_idx), &normal(0.0, 1.0)).unwrap();

                // In real MCMC, we'd evaluate MH ratio here
                // For benchmarking, we just measure the proposal mechanics
            }
        });
    });

    group.finish();
}

// ============================================================================
// Benchmark configuration
// ============================================================================

criterion_group!(
    core_benchmarks,
    bench_address_performance,
    bench_distribution_sampling,
    bench_mcmc_delta_performance,
    bench_large_observation_models
);

criterion_main!(core_benchmarks);
