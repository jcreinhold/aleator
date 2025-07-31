//! Benchmarks for collapsed sampling of discrete parameters.
//!
//! This consolidated benchmark demonstrates:
//! 1. No regression for continuous-only models
//! 2. Improved performance for discrete parameters (Bernoulli)
//! 3. Better convergence rates for mixed models
//!
//! Following the protocol from benches/README.md for stable measurements.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::context::Context;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{Distribution, DistributionInfo, bernoulli, beta, normal};
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Proposal-Only Bernoulli Distribution
// ============================================================================

/// A wrapper around Bernoulli that forces proposal-based sampling.
/// This allows us to compare exact vs proposal sampling performance.
struct ProposalOnlyBernoulli {
    p: f64,
}

impl ProposalOnlyBernoulli {
    const fn new(p: f64) -> Self {
        Self { p }
    }
}

impl Distribution for ProposalOnlyBernoulli {
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        if rng.f64() < self.p { 1.0 } else { 0.0 }
    }

    #[allow(clippy::float_cmp)]
    fn log_prob(&self, value: f64) -> f64 {
        if value == 0.0 {
            (1.0 - self.p).ln()
        } else if value == 1.0 {
            self.p.ln()
        } else {
            f64::NEG_INFINITY
        }
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("ProposalOnlyBernoulli", [self.p, 0.0, 0.0, 0.0], 1, None)
    }

    fn type_name(&self) -> &'static str {
        "ProposalOnlyBernoulli"
    }
}

// ============================================================================
// Benchmarks
// ============================================================================

/// Benchmark continuous-only model to ensure no performance regression.
fn bench_continuous_baseline(c: &mut Criterion) {
    let mut group = c.benchmark_group("collapsed_sampling");
    group.measurement_time(Duration::from_secs(20));
    group.sample_size(30);

    let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        let sigma = ctx.sample("sigma", &normal(1.0, 0.5))?;

        for i in 0..10 {
            ctx.observe(("obs", i), &normal(mu, sigma.abs()), 0.0)?;
        }

        Ok(mu)
    };

    group.bench_function("continuous_only", |b| {
        b.iter(|| {
            let mcmc = MetropolisHastings::new(0.1).unwrap();
            let config = MCMCConfig::new().chains(1).warmup(100).samples(500).seed(Some(42));

            let result = mcmc.sample(model, config).unwrap();
            black_box(result.samples.len())
        });
    });

    group.finish();
}

/// Compare exact vs proposal-based sampling for Bernoulli distribution.
fn bench_bernoulli_exact_vs_proposal(c: &mut Criterion) {
    let mut group = c.benchmark_group("bernoulli_sampling");
    group.measurement_time(Duration::from_secs(30));
    group.sample_size(50);

    // Model with standard Bernoulli (uses exact sampling)
    let exact_model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
        let p = ctx.sample("p", &beta(2.0, 2.0))?;

        // Generate 20 observations
        for i in 0..20 {
            let obs_value = if i < 14 { 1.0 } else { 0.0 }; // 14 successes, 6 failures
            ctx.observe(("obs", i), &bernoulli(p), obs_value)?;
        }

        Ok(p)
    };

    // Model with proposal-only Bernoulli
    let proposal_model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
        let p = ctx.sample("p", &beta(2.0, 2.0))?;
        let proposal_bernoulli = ProposalOnlyBernoulli::new(p);

        // Same observations
        for i in 0..20 {
            let obs_value = if i < 14 { 1.0 } else { 0.0 };
            ctx.observe(("obs", i), &proposal_bernoulli, obs_value)?;
        }

        Ok(p)
    };

    group.bench_function("exact_sampling", |b| {
        b.iter(|| {
            let mcmc = MetropolisHastings::new(0.1).unwrap();
            let config = MCMCConfig::new().chains(2).warmup(200).samples(1000).seed(Some(42));

            let result = mcmc.sample(exact_model, config).unwrap();
            black_box((result.samples.len(), result.diagnostics.r_hat))
        });
    });

    group.bench_function("proposal_sampling", |b| {
        b.iter(|| {
            let mcmc = MetropolisHastings::new(0.1).unwrap();
            let config = MCMCConfig::new().chains(2).warmup(200).samples(1000).seed(Some(42));

            let result = mcmc.sample(proposal_model, config).unwrap();
            black_box((result.samples.len(), result.diagnostics.r_hat))
        });
    });

    group.finish();
}

/// Benchmark mixed continuous-discrete model.
fn bench_mixed_model(c: &mut Criterion) {
    let mut group = c.benchmark_group("mixed_model");
    group.measurement_time(Duration::from_secs(20));
    group.sample_size(30);

    let model = |ctx: &mut Context| -> Result<f64, aleator::context::ContextError> {
        // Continuous parameters
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        let sigma = ctx.sample("sigma", &normal(1.0, 0.5))?;

        // Discrete parameter
        let success_prob = ctx.sample("success_prob", &beta(2.0, 2.0))?;

        // Mixed observations
        for i in 0..10 {
            // Continuous observations
            ctx.observe(("obs_cont", i), &normal(mu, sigma.abs()), 0.0)?;

            // Discrete observations
            let obs_value = if i < 7 { 1.0 } else { 0.0 };
            ctx.observe(("obs_disc", i), &bernoulli(success_prob), obs_value)?;
        }

        Ok(success_prob)
    };

    group.bench_function("continuous_discrete_mix", |b| {
        b.iter(|| {
            let mcmc = MetropolisHastings::new(0.1).unwrap();
            let config = MCMCConfig::new().chains(2).warmup(200).samples(800).seed(Some(42));

            let result = mcmc.sample(model, config).unwrap();
            black_box((result.samples.len(), result.diagnostics.r_hat, result.diagnostics.ess))
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_continuous_baseline,
    bench_bernoulli_exact_vs_proposal,
    bench_mixed_model
);
criterion_main!(benches);
