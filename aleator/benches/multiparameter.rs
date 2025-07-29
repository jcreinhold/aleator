//! Benchmark tests for multi-parameter MCMC performance.

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::normal;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

/// Model with N independent normal parameters
fn make_model(num_params: usize) -> impl Fn(&mut MCMCContext) -> Result<f64, aleator::context::ContextError> {
    move |ctx: &mut MCMCContext| -> Result<f64, aleator::context::ContextError> {
        let mut sum = 0.0;

        for i in 0..num_params {
            let theta = ctx.sample(("param", i), &normal(0.0, 1.0))?;
            ctx.observe(("obs", i), &normal(theta, 0.1), i as f64 * 0.1)?;
            sum += theta;
        }

        Ok(sum / num_params as f64)
    }
}

fn bench_multiparameter(c: &mut Criterion) {
    let mut group = c.benchmark_group("multiparameter");
    group.sample_size(10); // Reduce sample size for expensive benchmarks

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    for num_params in [1, 5, 10, 20, 50] {
        group.bench_with_input(
            BenchmarkId::from_parameter(num_params),
            &num_params,
            |b, &num_params| {
                let model = make_model(num_params);
                b.iter(|| {
                    let config = MCMCConfig::new().chains(1).warmup(100).samples(500).seed(Some(42));

                    let result = mcmc.sample(&model, config).unwrap();
                    std::hint::black_box(result)
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_multiparameter);
criterion_main!(benches);
