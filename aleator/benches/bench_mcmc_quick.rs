//! Quick benchmarks for fast validation of MCMC performance.
//!
//! This is a streamlined version of `mcmc_micro_benchmarks.rs` with shorter
//! measurement times for rapid testing and development feedback.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::context::MCMCContext;
use aleator::inference::mcmc::compact_distribution::CompactDistribution;
use aleator_core::distributions::{Distribution, bernoulli, beta, categorical, gamma, normal, uniform};
use aleator_core::sampling::new_rng_seeded;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

/// Quick benchmark of `CompactDistribution::from_distribution` hot path.
fn bench_from_distribution_quick(c: &mut Criterion) {
    let mut group = c.benchmark_group("quick_from_distribution");
    group.measurement_time(Duration::from_secs(5));
    group.sample_size(20);

    // Pre-create distributions
    let distributions: Vec<(&str, Box<dyn Distribution>)> = vec![
        ("normal", Box::new(normal(0.0, 1.0))),
        ("beta", Box::new(beta(2.0, 3.0))),
        ("gamma", Box::new(gamma(2.0, 1.0))),
        ("uniform", Box::new(uniform(0.0, 1.0))),
        ("bernoulli", Box::new(bernoulli(0.5))),
        ("categorical", Box::new(categorical(&[0.2, 0.3, 0.5]))),
    ];

    // Test each distribution type
    for (name, dist) in &distributions {
        group.bench_function(*name, |b| {
            b.iter(|| {
                let compact = CompactDistribution::from_distribution(dist.as_ref());
                black_box(compact)
            });
        });
    }

    group.finish();
}

/// Quick benchmark of MCMC context operations.
fn bench_context_quick(c: &mut Criterion) {
    let mut group = c.benchmark_group("quick_context");
    group.measurement_time(Duration::from_secs(5));
    group.sample_size(20);

    // Test a few parameter counts
    for n_params in [1, 5, 16] {
        group.bench_with_input(BenchmarkId::new("sample_scaling", n_params), &n_params, |b, &n| {
            b.iter(|| {
                let mut ctx = MCMCContext::new();
                for i in 0..n {
                    let value = ctx.sample(("param", i), &normal(0.0, 1.0)).unwrap();
                    black_box(value);
                }
            });
        });
    }

    group.finish();
}

/// Quick benchmark of proposal generation.
fn bench_proposal_quick(c: &mut Criterion) {
    let mut group = c.benchmark_group("quick_proposal");
    group.measurement_time(Duration::from_secs(5));
    group.sample_size(20);

    let mut rng = new_rng_seeded(42);

    let distributions = vec![
        ("normal", CompactDistribution::normal(0.0, 1.0)),
        ("beta", CompactDistribution::beta(2.0, 3.0)),
        ("gamma", CompactDistribution::gamma(2.0, 1.0)),
    ];

    for (name, compact_dist) in distributions {
        group.bench_function(name, |b| {
            b.iter(|| {
                let proposal = compact_dist.propose(0.5, 0.1, &mut rng);
                black_box(proposal)
            });
        });
    }

    group.finish();
}

/// Quick regression baseline.
fn bench_regression_quick(c: &mut Criterion) {
    let mut group = c.benchmark_group("quick_regression");
    group.measurement_time(Duration::from_secs(5));
    group.sample_size(20);

    // Simple deterministic model
    fn simple_model(ctx: &mut MCMCContext) -> Result<f64, aleator::context::ContextError> {
        let theta = ctx.sample("theta", &normal(0.0, 1.0))?;
        ctx.observe("obs", &normal(theta, 0.5), 0.0)?;
        Ok(theta)
    }

    use aleator::inference::MCMCConfig;
    use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};

    let mcmc = MetropolisHastings::new(0.5).unwrap();
    let config = MCMCConfig::new().chains(1).warmup(10).samples(20).seed(Some(42));

    group.bench_function("simple_mcmc", |b| {
        b.iter(|| {
            let result = mcmc.sample(simple_model, config.clone()).unwrap();
            black_box(result.samples.len())
        });
    });

    group.finish();
}

criterion_group!(
    quick_benchmarks,
    bench_from_distribution_quick,
    bench_context_quick,
    bench_proposal_quick,
    bench_regression_quick
);

criterion_main!(quick_benchmarks);
