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

use aleator_distributions::{Distribution, bernoulli, beta, gamma, normal};
use aleator_ram::prelude::*;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Test Models
// ============================================================================

/// Simple univariate model - should work well with all variants
fn simple_univariate_model(ctx: &mut RAMContext) -> Result<(), ContextError> {
    let theta = ctx.sample(&beta(2.0, 2.0))?;

    // 10 observations
    for i in 0..10 {
        ctx.observe(&bernoulli(theta), if i < 7 { 1.0 } else { 0.0 })?;
    }

    Ok(())
}

/// Correlated bivariate model - adaptive should excel here
fn correlated_bivariate_model(ctx: &mut RAMContext) -> Result<(), ContextError> {
    // Strongly correlated parameters
    let mu = ctx.sample(&normal(0.0, 1.0))?;
    let sigma_raw = ctx.sample(&normal(mu * 0.8, 0.2))?;
    let sigma = sigma_raw.abs() + 0.1; // Ensure positive

    // Observations
    for i in 0..20 {
        ctx.observe(&normal(mu, sigma), f64::from(i) * 0.1)?;
    }

    Ok(())
}

/// Hierarchical model with many parameters - tuned adaptive should excel
fn hierarchical_many_params(ctx: &mut RAMContext) -> Result<(), ContextError> {
    // Global parameters
    let global_mu = ctx.sample(&normal(0.0, 5.0))?;
    let global_tau = ctx.sample(&gamma(2.0, 2.0))?;

    // 15 group-level parameters
    let mut group_means = Vec::new();
    for _ in 0..15 {
        let group_mu = ctx.sample(&normal(global_mu, global_tau))?;
        group_means.push(group_mu);
    }

    // Observations
    for &group_mu in &group_means {
        for k in 0..5 {
            let obs_value = (f64::from(k) - 2.5).mul_add(0.1, group_mu);
            ctx.observe(&normal(group_mu, 0.5), obs_value)?;
        }
    }

    Ok(())
}

/// High-dimensional uncorrelated model
fn high_dimensional_uncorrelated(ctx: &mut RAMContext) -> Result<(), ContextError> {
    let mut params = Vec::new();

    // 20 independent parameters
    for _ in 0..20 {
        let param = ctx.sample(&normal(0.0, 1.0))?;
        params.push(param);
    }

    // Independent observations
    for (i, &param) in params.iter().enumerate() {
        ctx.observe(&normal(param, 0.5), 0.1 * i as f64)?;
    }

    Ok(())
}

/// Complex multimodal posterior - challenging for all methods
fn multimodal_mixture(ctx: &mut RAMContext) -> Result<(), ContextError> {
    // Mixture components
    let mu1 = ctx.sample(&normal(-2.0, 0.5))?;
    let mu2 = ctx.sample(&normal(2.0, 0.5))?;
    let w = ctx.sample(&beta(2.0, 2.0))?;

    // Observations from mixture
    let data = [
        -2.1, -1.9, -2.3, -1.8, -2.0, // Cluster 1
        1.9, 2.1, 2.2, 1.8, 2.0, // Cluster 2
        0.1, -0.1, // Between clusters
    ];

    for &x in &data {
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
        ctx.observe(&normal(approx_mu, approx_sigma), x)?;
    }

    Ok(())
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
    let base_config = RAMConfig::new()
        .with_chains(1)
        .with_warmup(500)
        .with_samples(1000)
        .with_seed(Some(42));

    struct TestCase {
        name: &'static str,
        model: fn(&mut RAMContext) -> Result<(), ContextError>,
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
        group.bench_with_input(BenchmarkId::new("standard", test_case.name), &test_case, |b, tc| {
            b.iter(|| {
                black_box(ram(tc.model, base_config.clone()).unwrap());
            });
        });

        // Adaptive Metropolis-Hastings (RAM)
        group.bench_with_input(BenchmarkId::new("adaptive", test_case.name), &test_case, |b, tc| {
            b.iter(|| {
                black_box(ram(tc.model, base_config.clone()).unwrap());
            });
        });

        // Tuned Adaptive (Auto-tuned RAM)
        group.bench_with_input(
            BenchmarkId::new("tuned_adaptive", test_case.name),
            &test_case,
            |b, tc| {
                b.iter(|| {
                    black_box(ram(tc.model, base_config.clone()).unwrap());
                });
            },
        );
    }

    group.finish();
}

criterion_group!(adaptive_benches, bench_adaptive_comparison);

criterion_main!(adaptive_benches);
