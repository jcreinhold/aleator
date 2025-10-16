//! Benchmark comparing different MCMC adaptive implementations.
//!
//! This benchmark suite compares:
//! 1. Standard Metropolis-Hastings (baseline)
//! 2. Adaptive Metropolis-Hastings (RAM)
//! 3. Tuned Adaptive Metropolis-Hastings (Auto-tuned RAM)
//!
//! The benchmarks test various models to understand when each variant performs best.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator_core::ContextError;
use aleator_core::distributions::{Distribution, bernoulli, beta, gamma, normal};
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Test Models
// ============================================================================

/// Simple univariate model - should work well with all variants
fn simple_univariate_model(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    let theta = ctx.sample("theta", &beta(2.0, 2.0))?;

    // 10 observations
    for i in 0..10 {
        ctx.observe(("obs", i), &bernoulli(theta), if i < 7 { 1.0 } else { 0.0 })?;
    }

    Ok(theta)
}

/// Correlated bivariate model - adaptive should excel here
fn correlated_bivariate_model(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    // Strongly correlated parameters
    let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
    let sigma_raw = ctx.sample("sigma_raw", &normal(mu * 0.8, 0.2))?;
    let sigma = sigma_raw.abs() + 0.1; // Ensure positive

    // Observations
    for i in 0..20 {
        ctx.observe(("data", i), &normal(mu, sigma), f64::from(i) * 0.1)?;
    }

    Ok(mu)
}

/// Hierarchical model with many parameters - tuned adaptive should excel
fn hierarchical_many_params(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    // Global parameters
    let global_mu = ctx.sample("global_mu", &normal(0.0, 5.0))?;
    let global_tau = ctx.sample("global_tau", &gamma(2.0, 2.0))?;

    // 15 group-level parameters
    let mut group_means = Vec::new();
    for j in 0..15 {
        let group_mu = ctx.sample(("group_mu", j), &normal(global_mu, global_tau))?;
        group_means.push(group_mu);
    }

    // Observations
    for (j, &group_mu) in group_means.iter().enumerate() {
        for k in 0..5 {
            let obs_value = (k as f64 - 2.5).mul_add(0.1, group_mu);
            ctx.observe(("obs", j * 5 + k), &normal(group_mu, 0.5), obs_value)?;
        }
    }

    Ok(global_mu)
}

/// High-dimensional uncorrelated model
fn high_dimensional_uncorrelated(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    let mut params = Vec::new();

    // 20 independent parameters
    for i in 0..20 {
        let param = ctx.sample(("param", i), &normal(0.0, 1.0))?;
        params.push(param);
    }

    // Independent observations
    for (i, &param) in params.iter().enumerate() {
        ctx.observe(("obs", i), &normal(param, 0.5), 0.1 * i as f64)?;
    }

    Ok(params[0])
}

/// Complex multimodal posterior - challenging for all methods
fn multimodal_mixture(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    // Mixture components
    let mu1 = ctx.sample("mu1", &normal(-2.0, 0.5))?;
    let mu2 = ctx.sample("mu2", &normal(2.0, 0.5))?;
    let w = ctx.sample("w", &beta(2.0, 2.0))?;

    // Observations from mixture
    let data = [
        -2.1, -1.9, -2.3, -1.8, -2.0, // Cluster 1
        1.9, 2.1, 2.2, 1.8, 2.0, // Cluster 2
        0.1, -0.1, // Between clusters
    ];

    for (i, &x) in data.iter().enumerate() {
        // Log of mixture density
        let log_p1 = normal(mu1, 0.3).log_prob(x);
        let log_p2 = normal(mu2, 0.3).log_prob(x);

        // Mixture log probability (log-sum-exp for numerical stability)
        let max_log_p = log_p1.max(log_p2);
        let _log_mix_p =
            max_log_p + ((w.ln() + (log_p1 - max_log_p)).exp() + ((1.0 - w).ln() + (log_p2 - max_log_p)).exp()).ln();

        // For benchmarking, we'll use a simpler approximation
        let approx_mu = w.mul_add(mu1, (1.0 - w) * mu2);
        let approx_sigma = (mu2 - mu1).abs().mul_add(0.1, 0.5);
        ctx.observe(("obs", i), &normal(approx_mu, approx_sigma), x)?;
    }

    Ok(w)
}

// ============================================================================
// Benchmark Functions
// ============================================================================

/// Compare all three MCMC variants on different models
fn bench_adaptive_comparison(c: &mut Criterion) {
    let mut group = c.benchmark_group("adaptive_comparison");
    group.measurement_time(Duration::from_secs(30));
    group.sample_size(20);

    // Test configurations
    let base_config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(500)
        .with_samples(1000)
        .with_seed(Some(42));

    struct TestCase {
        name: &'static str,
        model: fn(&mut MCMCContext) -> Result<f64, ContextError>,
    }

    let test_cases = vec![
        TestCase {
            name: "simple_univariate",
            model: simple_univariate_model,
        },
        TestCase {
            name: "correlated_bivariate",
            model: correlated_bivariate_model,
        },
        TestCase {
            name: "hierarchical_many_params",
            model: hierarchical_many_params,
        },
        TestCase {
            name: "high_dimensional",
            model: high_dimensional_uncorrelated,
        },
        TestCase {
            name: "multimodal",
            model: multimodal_mixture,
        },
    ];

    for test_case in test_cases {
        // Standard Metropolis-Hastings
        let standard_mcmc = MetropolisHastings::new(0.5).unwrap();
        group.bench_with_input(BenchmarkId::new("standard", test_case.name), &test_case, |b, tc| {
            b.iter(|| {
                let result = standard_mcmc.sample(tc.model, base_config.clone()).unwrap();
                black_box(result.samples().len())
            });
        });

        // Adaptive Metropolis-Hastings (RAM)
        let adaptive_mcmc = MetropolisHastings::new(0.5).unwrap().with_adaptive(true);
        group.bench_with_input(BenchmarkId::new("adaptive", test_case.name), &test_case, |b, tc| {
            b.iter(|| {
                let result = adaptive_mcmc.sample(tc.model, base_config.clone()).unwrap();
                black_box(result.samples().len())
            });
        });

        // Tuned Adaptive (Auto-tuned RAM)
        let tuned_mcmc = MetropolisHastings::adaptive().unwrap();
        group.bench_with_input(
            BenchmarkId::new("tuned_adaptive", test_case.name),
            &test_case,
            |b, tc| {
                b.iter(|| {
                    let result = tuned_mcmc.sample(tc.model, base_config.clone()).unwrap();
                    black_box(result.samples().len())
                });
            },
        );
    }

    group.finish();
}

/// Benchmark scaling behavior of adaptive variants
fn bench_adaptive_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("adaptive_scaling");
    group.measurement_time(Duration::from_secs(20));
    group.sample_size(15);

    let config = MCMCConfig::new()
        .with_chains(1)
        .with_warmup(200)
        .with_samples(500)
        .with_seed(Some(42));

    // Test different parameter counts
    for n_params in [5, 10, 20, 30, 40] {
        let model = move |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
            let mut params = Vec::new();

            // Create correlated parameters to make adaptive beneficial
            let base = ctx.sample("base", &normal(0.0, 1.0))?;
            for i in 0..n_params {
                let correlation = 0.7f64.powi(i); // Decreasing correlation
                // Ensure minimum variance to avoid numerical issues
                let variance = correlation.mul_add(-correlation, 1.0);
                let std_dev = variance.sqrt().max(0.1);
                let param = ctx.sample(("param", i), &normal(base * correlation, std_dev))?;
                params.push(param);
            }

            // Observations
            for (i, &param) in params.iter().enumerate() {
                ctx.observe(("obs", i), &normal(param, 0.5), 0.0)?;
            }

            Ok(params[0])
        };

        // Standard MCMC
        let standard_mcmc = MetropolisHastings::new(0.5).unwrap();
        group.bench_with_input(BenchmarkId::new("standard", n_params), &n_params, |b, _| {
            b.iter(|| {
                let result = standard_mcmc.sample(model, config.clone()).unwrap();
                black_box(result.samples().len())
            });
        });

        // Adaptive MCMC
        let adaptive_mcmc = MetropolisHastings::new(0.5).unwrap().with_adaptive(true);
        group.bench_with_input(BenchmarkId::new("adaptive", n_params), &n_params, |b, _| {
            b.iter(|| {
                let result = adaptive_mcmc.sample(model, config.clone()).unwrap();
                black_box(result.samples().len())
            });
        });

        // Tuned Adaptive
        let tuned_mcmc = MetropolisHastings::adaptive().unwrap();
        group.bench_with_input(BenchmarkId::new("tuned_adaptive", n_params), &n_params, |b, _| {
            b.iter(|| {
                let result = tuned_mcmc.sample(model, config.clone()).unwrap();
                black_box(result.samples().len())
            });
        });
    }

    group.finish();
}

/// Benchmark warmup efficiency - how quickly each method adapts
fn bench_warmup_efficiency(c: &mut Criterion) {
    let mut group = c.benchmark_group("warmup_efficiency");
    group.measurement_time(Duration::from_secs(25));
    group.sample_size(20);

    // Test different warmup lengths
    for warmup in [100, 250, 500, 1000] {
        let config = MCMCConfig::new()
            .with_chains(1)
            .with_warmup(warmup)
            .with_samples(500)
            .with_seed(Some(42));

        // Use correlated model where adaptation matters
        let model = correlated_bivariate_model;

        // Standard (no adaptation during warmup)
        let standard_mcmc = MetropolisHastings::new(0.5).unwrap();
        group.bench_with_input(BenchmarkId::new("standard", warmup), &warmup, |b, _| {
            b.iter(|| {
                let result = standard_mcmc.sample(model, config.clone()).unwrap();
                black_box(result.ess())
            });
        });

        // Adaptive
        let adaptive_mcmc = MetropolisHastings::new(0.5).unwrap().with_adaptive(true);
        group.bench_with_input(BenchmarkId::new("adaptive", warmup), &warmup, |b, _| {
            b.iter(|| {
                let result = adaptive_mcmc.sample(model, config.clone()).unwrap();
                black_box(result.ess())
            });
        });

        // Tuned Adaptive (may extend warmup if needed)
        let tuned_mcmc = MetropolisHastings::adaptive().unwrap();
        group.bench_with_input(BenchmarkId::new("tuned_adaptive", warmup), &warmup, |b, _| {
            b.iter(|| {
                let result = tuned_mcmc.sample(model, config.clone()).unwrap();
                black_box(result.ess())
            });
        });
    }

    group.finish();
}

criterion_group!(
    adaptive_benches,
    bench_adaptive_comparison,
    bench_adaptive_scaling,
    bench_warmup_efficiency
);

criterion_main!(adaptive_benches);
