//! MCMC inference performance benchmarks
//!
//! This benchmark suite focuses on the critical performance characteristics
//! of the MCMC implementation:
//!
//! 1. **Baseline Performance**: Simple single-parameter models
//! 2. **Parameter Scaling**: How performance degrades with more parameters (tests trace efficiency)
//! 3. **Observation Scaling**: Impact of observation count on performance
//! 4. **Trace Overhead**: Direct measurement of trace operations

use aleator::context::{ContextError, MCMCContext};
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Simple Single-Parameter Models
// ============================================================================

/// Beta-Bernoulli conjugate model (coin flip)
fn beta_bernoulli_model(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    let theta = ctx.sample("theta", &beta(2.0, 2.0))?;

    // 10 coin flips
    for i in 0..10 {
        let obs = if i < 7 { 1.0 } else { 0.0 };
        ctx.observe(("flip", i), &bernoulli(theta), obs)?;
    }

    Ok(theta)
}

// ============================================================================
// Multi-Parameter Models
// ============================================================================

/// Multi-parameter model: 5-parameter linear regression
fn multiparameter_model(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    // 5 parameters: intercept + 3 predictors + error variance
    let beta0 = ctx.sample("beta0", &normal(0.0, 5.0))?;
    let beta1 = ctx.sample("beta1", &normal(0.0, 2.0))?;
    let beta2 = ctx.sample("beta2", &normal(0.0, 2.0))?;
    let beta3 = ctx.sample("beta3", &normal(0.0, 2.0))?;
    let sigma = ctx.sample("sigma", &gamma(2.0, 1.0))?;

    // 10 observations
    let x = [
        [1.0, 0.5, -0.3],
        [1.0, -0.2, 0.8],
        [1.0, 0.7, 0.2],
        [1.0, -0.5, -0.6],
        [1.0, 0.3, 0.4],
    ];
    let y = [2.1, -0.5, 3.2, -1.8, 1.5];

    for (i, (xi, yi)) in x.iter().zip(y.iter()).enumerate() {
        let mu_i = beta3.mul_add(xi[2], beta2.mul_add(xi[1], beta1.mul_add(xi[0], beta0)));
        ctx.observe(("y", i), &normal(mu_i, sigma), *yi)?;
    }

    Ok(beta0)
}

// ============================================================================
// Scaling Models
// ============================================================================

/// Model with many parameters (50)
fn high_dimensional_model(n_params: usize) -> impl Fn(&mut MCMCContext) -> Result<f64, ContextError> {
    move |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        let mut params = Vec::new();

        // Sample many parameters
        for i in 0..n_params {
            let theta_i = ctx.sample(("theta", i), &normal(0.0, 1.0))?;
            params.push(theta_i);
        }

        // One observation per parameter
        for (i, &theta) in params.iter().enumerate() {
            ctx.observe(("obs", i), &normal(theta, 0.5), 0.1 * (i as f64))?;
        }

        Ok(params[0])
    }
}

/// Model with many observations (1000)
fn many_observations_model(n_obs: usize) -> impl Fn(&mut MCMCContext) -> Result<f64, ContextError> {
    move |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Just two parameters
        let mu = ctx.sample("mu", &normal(0.0, 2.0))?;
        let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

        // Many observations
        for i in 0..n_obs {
            let obs = 0.01f64.mul_add((i % 20) as f64, 0.5);
            ctx.observe(("x", i), &normal(mu, sigma), obs)?;
        }

        Ok(mu)
    }
}

// ============================================================================
// Benchmarking Functions
// ============================================================================

fn bench_baseline_performance(c: &mut Criterion) {
    let mut group = c.benchmark_group("mcmc_baseline");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(10);

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    // Fast config for baseline measurement
    let config = MCMCConfig::new().chains(1).warmup(100).samples(500).seed(Some(42));

    group.bench_function("single_param", |b| {
        b.iter(|| {
            let result = mcmc.sample(beta_bernoulli_model, config.clone()).unwrap();
            black_box(result.samples.len())
        });
    });

    group.bench_function("multi_param", |b| {
        b.iter(|| {
            let result = mcmc.sample(multiparameter_model, config.clone()).unwrap();
            black_box(result.samples.len())
        });
    });

    group.finish();
}

fn bench_parameter_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("mcmc_param_scaling");
    group.measurement_time(Duration::from_secs(15));
    group.sample_size(10);

    let mcmc = MetropolisHastings::new(0.4).unwrap();

    // Test critical parameter counts that exercise different code paths
    for n_params in [5, 10, 20, 32, 50] {
        // 32 is inline capacity boundary
        let config = MCMCConfig::new().chains(1).warmup(100).samples(300).seed(Some(42));

        group.bench_with_input(BenchmarkId::new("params", n_params), &n_params, |b, &n| {
            b.iter(|| {
                let result = mcmc.sample(high_dimensional_model(n), config.clone()).unwrap();
                black_box(result.samples.len())
            });
        });
    }

    group.finish();
}

fn bench_observation_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("mcmc_obs_scaling");
    group.measurement_time(Duration::from_secs(15));
    group.sample_size(10);

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    // Test observation counts that stress the "separate worlds" design
    for n_obs in [50, 200, 1000] {
        let config = MCMCConfig::new().chains(1).warmup(100).samples(300).seed(Some(42));

        group.bench_with_input(BenchmarkId::new("obs", n_obs), &n_obs, |b, &n| {
            b.iter(|| {
                let result = mcmc.sample(many_observations_model(n), config.clone()).unwrap();
                black_box(result.samples.len())
            });
        });
    }

    group.finish();
}

criterion_group!(
    mcmc_benches,
    bench_baseline_performance,
    bench_parameter_scaling,
    bench_observation_scaling
);

criterion_main!(mcmc_benches);
