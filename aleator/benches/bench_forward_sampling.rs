//! Forward sampling benchmarks - non-MCMC inference methods.
//!
//! This benchmark suite tests forward sampling and other non-MCMC inference
//! approaches that complement Metropolis-Hastings sampling:

#![allow(clippy::unwrap_used, clippy::expect_used)]
//!
//! 1. **Prior Sampling**: Forward sampling from prior distributions
//! 2. **Conditional Sampling**: Sampling conditioned on partial observations
//! 3. **Importance Sampling**: Weighted sampling for posterior approximation
//! 4. **Throughput Analysis**: High-volume sampling performance

use aleator::core::ContextError;
use aleator::forward_sampling::MCMCContext;
use aleator_core::distributions::{Distribution, bernoulli, beta, gamma, normal};
use aleator_core::sampling::new_rng_seeded;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Forward Sampling Models
// ============================================================================

/// Simple prior sampling model - no observations.
///
/// Tests pure forward sampling performance without MCMC overhead.
fn prior_sampling_model(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    let theta = ctx.sample("theta", &beta(2.0, 3.0))?;
    let mu = ctx.sample("mu", &normal(theta, 1.0))?;
    let sigma = ctx.sample("sigma", &gamma(2.0, 1.0))?;

    // No observations - just sample from prior
    Ok(sigma.mul_add(theta, mu))
}

/// Multi-parameter prior sampling with dependencies.
///
/// Tests forward sampling with parameter hierarchies.
fn hierarchical_prior_model(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    // Global hyperparameters
    let mu_global = ctx.sample("mu_global", &normal(0.0, 5.0))?;
    let tau_global = ctx.sample("tau_global", &gamma(2.0, 1.0))?;

    let mut group_means = Vec::new();

    // Group-level parameters (8 groups)
    for g in 0..8 {
        let mu_g = ctx.sample(("mu_group", g), &normal(mu_global, tau_global))?;
        group_means.push(mu_g);

        // Individual-level parameters (5 per group)
        for i in 0..5 {
            let addr = format!("individual_{g}_{i}");
            let _individual = ctx.sample(addr, &normal(mu_g, 1.0))?;
        }
    }

    Ok(group_means.iter().sum::<f64>() / group_means.len() as f64)
}

/// Conditional sampling model - some parameters fixed.
///
/// Tests performance when some parameters are injected rather than sampled.
fn conditional_sampling_model(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    // These would be set via parameter injection in real usage
    let theta = ctx.sample("theta", &beta(2.0, 2.0))?;
    let sigma = ctx.sample("sigma", &gamma(1.0, 1.0))?;

    // Generate multiple dependent samples
    let mut sum = 0.0;
    for i in 0..10 {
        let value = ctx.sample(("value", i), &normal(theta, sigma))?;
        sum += value;
    }

    Ok(sum / 10.0)
}

// ============================================================================
// Benchmark Functions
// ============================================================================

/// Benchmark pure prior sampling performance.
///
/// This establishes the baseline for forward sampling without any
/// MCMC overhead or proposal mechanisms.
fn bench_prior_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("forward_prior_sampling");
    group.measurement_time(Duration::from_secs(15));
    group.sample_size(30);

    // Simple prior sampling
    group.bench_function("simple_prior", |b| {
        b.iter(|| {
            let mut samples = Vec::new();

            for _ in 0..black_box(1000) {
                let mut ctx = MCMCContext::with_seed(42);
                let sample = prior_sampling_model(&mut ctx).unwrap();
                samples.push(sample);
            }

            black_box(samples.len())
        });
    });

    // Hierarchical prior sampling
    group.bench_function("hierarchical_prior", |b| {
        b.iter(|| {
            let mut samples = Vec::new();

            for _ in 0..black_box(200) {
                let mut ctx = MCMCContext::with_seed(42);
                let sample = hierarchical_prior_model(&mut ctx).unwrap();
                samples.push(sample);
            }

            black_box(samples.len())
        });
    });

    group.finish();
}

/// Benchmark conditional sampling with parameter injection.
///
/// Tests performance when some parameters are fixed (conditioned on)
/// rather than sampled, which is common in practical applications.
fn bench_conditional_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("forward_conditional_sampling");
    group.measurement_time(Duration::from_secs(15));
    group.sample_size(30);

    // Conditional sampling with different conditioning patterns
    for fixed_params in [1, 3, 5] {
        group.bench_with_input(
            BenchmarkId::new("fixed_params", fixed_params),
            &fixed_params,
            |b, &n_fixed| {
                b.iter(|| {
                    let mut samples = Vec::new();

                    for _ in 0..black_box(500) {
                        let mut ctx = MCMCContext::with_seed(42);

                        // Inject fixed parameters
                        use aleator::IntoAddress;
                        use aleator::metropolis_hastings::ParameterStore;
                        let mut params = ParameterStore::new();
                        for i in 0..n_fixed {
                            let addr = format!("fixed_{i}").into_address();
                            params.insert(&addr, f64::from(i) * 0.5);
                        }
                        ctx.set_parameters(params);

                        let sample = conditional_sampling_model(&mut ctx).unwrap();
                        samples.push(sample);
                    }

                    black_box(samples.len())
                });
            },
        );
    }

    group.finish();
}

/// Benchmark high-throughput forward sampling.
///
/// Tests maximum sampling throughput for applications that need
/// many samples quickly (e.g., Monte Carlo integration).
fn bench_sampling_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("forward_sampling_throughput");
    group.measurement_time(Duration::from_secs(20));
    group.sample_size(20);

    // Measure samples per second for different model complexities
    let sample_counts = [1000, 5000, 10000];

    for &n_samples in &sample_counts {
        group.throughput(criterion::Throughput::Elements(n_samples as u64));

        group.bench_with_input(
            BenchmarkId::new("simple_model_throughput", n_samples),
            &n_samples,
            |b, &n| {
                b.iter(|| {
                    let mut total = 0.0;

                    for i in 0..n {
                        let mut ctx = MCMCContext::with_seed(i as u64);
                        let sample = prior_sampling_model(&mut ctx).unwrap();
                        total += sample;
                    }

                    black_box(total / f64::from(n))
                });
            },
        );
    }

    group.finish();
}

/// Benchmark importance sampling approximation.
///
/// Tests weighted sampling approaches that can approximate posterior
/// distributions without MCMC.
fn bench_importance_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("forward_importance_sampling");
    group.measurement_time(Duration::from_secs(15));
    group.sample_size(20);

    // Simple importance sampling for beta-bernoulli model
    group.bench_function("beta_bernoulli_importance", |b| {
        // Observed data: 7 successes out of 10 trials
        let successes = 7;
        let trials = 10;

        b.iter(|| {
            let mut rng = new_rng_seeded(42);
            let mut weighted_samples = Vec::new();

            // Generate importance samples
            for _ in 0..black_box(1000) {
                // Sample from proposal distribution (uniform)
                let theta = rng.f64();

                // Compute importance weight
                let prior_density = beta(2.0, 2.0).log_prob(theta);
                let likelihood = (0..trials)
                    .map(|i| {
                        let obs = if i < successes { 1.0 } else { 0.0 };
                        bernoulli(theta).log_prob(obs)
                    })
                    .sum::<f64>();

                let proposal_density = 0.0; // log(1) for uniform
                let weight = (prior_density + likelihood - proposal_density).exp();

                weighted_samples.push((theta, weight));
            }

            black_box(weighted_samples.len())
        });
    });

    group.finish();
}

/// Benchmark forward sampling scaling characteristics.
///
/// Tests how forward sampling performance scales with model complexity.
fn bench_forward_sampling_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("forward_sampling_scaling");
    group.measurement_time(Duration::from_secs(20));
    group.sample_size(20);

    // Test scaling with parameter count
    for n_params in [5, 10, 25, 50] {
        group.bench_with_input(BenchmarkId::new("param_scaling", n_params), &n_params, |b, &n| {
            b.iter(|| {
                let mut ctx = MCMCContext::with_seed(42);
                let mut param_sum = 0.0;

                // Sample many independent parameters
                for i in 0..n {
                    let param = ctx.sample(("param", i), &normal(0.0, 1.0)).unwrap();
                    param_sum += param;
                }

                black_box(param_sum / f64::from(n))
            });
        });
    }

    group.finish();
}

criterion_group!(
    forward_sampling_benches,
    bench_prior_sampling,
    bench_conditional_sampling,
    bench_sampling_throughput,
    bench_importance_sampling,
    bench_forward_sampling_scaling
);

criterion_main!(forward_sampling_benches);
