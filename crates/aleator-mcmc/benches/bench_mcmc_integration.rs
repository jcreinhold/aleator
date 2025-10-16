//! MCMC integration benchmarks - end-to-end model performance.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

//!
//! This benchmark suite tests complete MCMC workflows with realistic models:
//!
//! 1. **Model Variety**: Different probabilistic model types and complexities
//! 2. **Scaling Analysis**: Parameter and observation count scaling
//! 3. **Real-World Scenarios**: Models representative of actual usage patterns
//! 4. **Trace Efficiency**: Validates our separate worlds optimization

use aleator_core::ContextError;
use aleator_core::distributions::{bernoulli, beta, gamma, normal};
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Representative Statistical Models
// ============================================================================

/// Beta-Bernoulli conjugate model (coin flip with prior).
///
/// Tests basic Bayesian inference with discrete observations.
fn beta_bernoulli_model(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    let theta = ctx.sample("theta", &beta(2.0, 2.0))?;

    // 10 coin flips (7 heads, 3 tails)
    let observations = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    for (i, &obs) in observations.iter().enumerate() {
        ctx.observe(("flip", i), &bernoulli(theta), obs)?;
    }

    Ok(theta)
}

/// Linear regression model with multiple predictors.
///
/// Tests multi-parameter inference with continuous observations.
fn linear_regression_model(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    // Regression coefficients
    let beta0 = ctx.sample("beta0", &normal(0.0, 5.0))?;
    let beta1 = ctx.sample("beta1", &normal(0.0, 2.0))?;
    let beta2 = ctx.sample("beta2", &normal(0.0, 2.0))?;
    let beta3 = ctx.sample("beta3", &normal(0.0, 2.0))?;
    let sigma = ctx.sample("sigma", &gamma(2.0, 1.0))?;

    // Synthetic dataset
    let x = [
        [1.0, 0.5, -0.3],
        [1.0, -0.2, 0.8],
        [1.0, 0.7, 0.2],
        [1.0, -0.5, -0.6],
        [1.0, 0.3, 0.4],
    ];
    let y = [2.1, -0.5, 3.2, -1.8, 1.5];

    for (i, (xi, &yi)) in x.iter().zip(y.iter()).enumerate() {
        let mu_i = beta3.mul_add(xi[2], beta2.mul_add(xi[1], beta1.mul_add(xi[0], beta0)));
        ctx.observe(("y", i), &normal(mu_i, sigma), yi)?;
    }

    Ok(beta0) // Return intercept
}

/// Hierarchical model with group-level parameters.
///
/// Tests complex dependency structures and parameter hierarchies.
fn hierarchical_model(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    // Global parameters
    let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
    let tau = ctx.sample("tau", &gamma(2.0, 2.0))?;
    let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

    // Group-level parameters (8 groups)
    for j in 0..8 {
        let theta_j = ctx.sample(("theta", j), &normal(mu, tau))?;

        // Multiple observations per group
        for k in 0..3 {
            let obs_value = f64::from(j).mul_add(0.1, f64::from(k) * 0.01);
            ctx.observe(("obs", j * 3 + k), &normal(theta_j, sigma), obs_value)?;
        }
    }

    Ok(mu)
}

// ============================================================================
// Scalability Test Models
// ============================================================================

/// Generate a model with `n_params` independent parameters.
///
/// Tests how performance scales with parameter count (important for our
/// 32-parameter inline capacity optimization).
fn make_parameter_scaling_model(n_params: usize) -> impl Fn(&mut MCMCContext) -> Result<f64, ContextError> {
    move |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        let mut params = Vec::with_capacity(n_params);

        // Sample parameters
        for i in 0..n_params {
            let theta_i = ctx.sample(("theta", i), &normal(0.0, 1.0))?;
            params.push(theta_i);
        }

        // One observation per parameter
        for (i, &theta) in params.iter().enumerate() {
            ctx.observe(("obs", i), &normal(theta, 0.5), 0.1 * i as f64)?;
        }

        Ok(params[0])
    }
}

/// Generate a model with many observations but few parameters.
///
/// Tests the efficiency of our separate worlds design where observations
/// are not stored during MCMC.
fn make_observation_scaling_model(n_obs: usize) -> impl Fn(&mut MCMCContext) -> Result<f64, ContextError> {
    move |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Only two parameters regardless of observation count
        let mu = ctx.sample("mu", &normal(0.0, 2.0))?;
        let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

        // Many observations
        for i in 0..n_obs {
            let obs_value = 0.01f64.mul_add((i % 20) as f64, 0.5);
            ctx.observe(("x", i), &normal(mu, sigma), obs_value)?;
        }

        Ok(mu)
    }
}

// ============================================================================
// Benchmark Functions
// ============================================================================

/// Benchmark baseline MCMC performance with different model types.
fn bench_model_variety(c: &mut Criterion) {
    let mut group = c.benchmark_group("mcmc_models");
    group.measurement_time(Duration::from_secs(20));
    group.sample_size(20);

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(100)
        .with_samples(300)
        .with_seed(Some(42));

    group.bench_function("beta_bernoulli", |b| {
        b.iter(|| {
            let result = mcmc.sample(beta_bernoulli_model, config.clone()).unwrap();
            black_box(result.samples().len())
        });
    });

    group.bench_function("linear_regression", |b| {
        b.iter(|| {
            let result = mcmc.sample(linear_regression_model, config.clone()).unwrap();
            black_box(result.samples().len())
        });
    });

    group.bench_function("hierarchical", |b| {
        b.iter(|| {
            let result = mcmc.sample(hierarchical_model, config.clone()).unwrap();
            black_box(result.samples().len())
        });
    });

    group.finish();
}

/// Benchmark parameter scaling across the inline capacity boundary.
///
/// Critical test: our `ExecutionTrace` has 32-parameter inline capacity.
/// This tests performance before/after the boundary.
fn bench_parameter_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("mcmc_param_scaling");
    group.measurement_time(Duration::from_secs(25));
    group.sample_size(15);

    let mcmc = MetropolisHastings::new(0.4).unwrap();

    // Test critical parameter counts around inline capacity boundary
    for n_params in [5, 16, 32, 48, 64] {
        let config = MCMCConfig::new()
            .with_chains(1)
            .with_warmup(50)
            .with_samples(200)
            .with_seed(Some(42));

        group.bench_with_input(BenchmarkId::new("params", n_params), &n_params, |b, &n| {
            b.iter(|| {
                let result = mcmc.sample(make_parameter_scaling_model(n), config.clone()).unwrap();
                black_box(result.samples().len())
            });
        });
    }

    group.finish();
}

/// Benchmark observation scaling to validate separate worlds optimization.
///
/// With our design, more observations shouldn't significantly impact MCMC
/// performance since they're not stored during sampling.
fn bench_observation_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("mcmc_obs_scaling");
    group.measurement_time(Duration::from_secs(25));
    group.sample_size(15);

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    // Test observation counts that would be problematic with naive storage
    for n_obs in [100, 500, 2000, 5000] {
        let config = MCMCConfig::new()
            .with_chains(1)
            .with_warmup(50)
            .with_samples(200)
            .with_seed(Some(42));

        group.bench_with_input(BenchmarkId::new("obs", n_obs), &n_obs, |b, &n| {
            b.iter(|| {
                let result = mcmc.sample(make_observation_scaling_model(n), config.clone()).unwrap();
                black_box(result.samples().len())
            });
        });
    }

    group.finish();
}

/// Large-scale integration test with realistic complexity.
///
/// Tests performance with both many parameters and many observations,
/// representing complex real-world models.
fn bench_large_scale_integration(c: &mut Criterion) {
    let mut group = c.benchmark_group("mcmc_large_scale");
    group.measurement_time(Duration::from_secs(30));
    group.sample_size(10);

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(100)
        .with_samples(300)
        .with_seed(Some(42));

    // Model with moderate complexity: 25 parameters, 1000 observations
    group.bench_function("moderate_complexity", |b| {
        b.iter(|| {
            let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
                // 25 parameters (within efficient range)
                let mut params = Vec::new();
                for i in 0..25 {
                    let param = ctx.sample(("param", i), &normal(0.0, 1.0))?;
                    params.push(param);
                }

                // 1000 observations distributed across parameters
                for i in 0..1000 {
                    let param_idx = i % 25;
                    let obs_value = (i as f64 * 0.001).sin();
                    ctx.observe(("obs", i), &normal(params[param_idx], 0.5), obs_value)?;
                }

                Ok(params[0])
            };

            let result = mcmc.sample(model, config.clone()).unwrap();
            black_box(result.samples().len())
        });
    });

    group.finish();
}

criterion_group!(
    mcmc_integration_benches,
    bench_model_variety,
    bench_parameter_scaling,
    bench_observation_scaling,
    bench_large_scale_integration
);

criterion_main!(mcmc_integration_benches);
