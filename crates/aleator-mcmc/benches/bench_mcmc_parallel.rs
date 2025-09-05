//! Benchmark to measure parallel chain speedup systematically.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator_distributions::distribution::{gamma, normal};
use aleator_mcmc::prelude::*;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

/// Model with higher computational cost to overcome thread overhead
fn hierarchical_model(ctx: &mut MCMCContext) -> Result<(), ContextError> {
    // Hierarchical model with many parameters and observations
    let mu = ctx.sample(&normal(0.0, 10.0))?;
    let tau = ctx.sample(&gamma(2.0, 2.0))?;
    let sigma = ctx.sample(&gamma(2.0, 2.0))?;

    // More groups to increase computation
    for j in 0..20 {
        let theta_j = ctx.sample(&normal(mu, tau))?;

        // Multiple observations per group
        for k in 0..5 {
            ctx.observe(&normal(theta_j, sigma), f64::from(j).mul_add(0.1, f64::from(k) * 0.01))?;
        }
    }

    Ok(())
}

fn bench_parallel_chains(c: &mut Criterion) {
    let mut group = c.benchmark_group("parallel_chains");
    group.sample_size(10); // Reduce sample size for expensive benchmarks

    for chains in [1, 2, 4, 8] {
        group.bench_with_input(BenchmarkId::from_parameter(chains), &chains, |b, &chains| {
            b.iter(|| {
                let config = MCMCConfig::new()
                    .with_chains(chains)
                    .with_warmup(100)
                    .with_samples(200)
                    .with_seed(Some(42));

                let result = mcmc(hierarchical_model, config).unwrap();
                std::hint::black_box(result)
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_parallel_chains);
criterion_main!(benches);
