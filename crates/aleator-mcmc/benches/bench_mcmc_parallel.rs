//! Benchmark to measure parallel chain speedup systematically.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator_distributions::{gamma, normal};
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_model::ContextError;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

/// Model with higher computational cost to overcome thread overhead
fn hierarchical_model(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    // Hierarchical model with many parameters and observations
    let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
    let tau = ctx.sample("tau", &gamma(2.0, 2.0))?;
    let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

    // More groups to increase computation
    for j in 0..20 {
        let theta_j = ctx.sample(("theta", j), &normal(mu, tau))?;

        // Multiple observations per group
        for k in 0..5 {
            ctx.observe(
                ("obs", j * 5 + k),
                &normal(theta_j, sigma),
                f64::from(j).mul_add(0.1, f64::from(k) * 0.01),
            )?;
        }
    }

    Ok(mu)
}

fn bench_parallel_chains(c: &mut Criterion) {
    let mut group = c.benchmark_group("parallel_chains");
    group.sample_size(10); // Reduce sample size for expensive benchmarks

    let mcmc = MetropolisHastings::new(0.3).unwrap();

    for chains in [1, 2, 4, 8] {
        group.bench_with_input(BenchmarkId::from_parameter(chains), &chains, |b, &chains| {
            b.iter(|| {
                let config = MCMCConfig::new()
                    .with_chains(chains)
                    .with_warmup(100)
                    .with_samples(200)
                    .with_seed(Some(42));

                let result = mcmc.sample(hierarchical_model, config).unwrap();
                std::hint::black_box(result)
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_parallel_chains);
criterion_main!(benches);
