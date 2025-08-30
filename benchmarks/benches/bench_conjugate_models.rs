//! Comprehensive benchmarks for conjugate prior models.
//!
//! These models have known analytical posteriors, allowing us to validate
//! both correctness and performance. We test:
//! - Beta-Bernoulli (discrete conjugate)
//! - Normal-Normal (continuous conjugate)
//! - Gamma-Exponential (positive continuous conjugate)

#![allow(clippy::arithmetic_side_effects)] // Benchmark timing arithmetic

use aleator_benchmarks::native_benchmarks::{
    BenchmarkConfig, BenchmarkResults, BenchmarkRunner,
    conjugate::{BetaBernoulliModel, GammaExponentialModel, NormalNormalModel, conjugate_models_mh},
    validate_posterior,
};
use aleator_mcmc::MCMCSampler;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

/// Benchmark all conjugate models with standard settings.
fn bench_conjugate_standard(c: &mut Criterion) {
    let mut group = c.benchmark_group("conjugate_standard");
    group.measurement_time(Duration::from_secs(30));
    group.sample_size(10);

    let config = BenchmarkConfig {
        chains: 4,
        warmup: 500,
        samples: 500,
        seed: Some(42),
        smart_init: true,
        target_accept: 0.8,
        mh_step_size: None,
    };

    let runner = BenchmarkRunner::new(config);

    // Beta-Bernoulli
    {
        let model = BetaBernoulliModel::new(2.0, 2.0);

        group.bench_function("beta_bernoulli_nuts", |b| {
            b.iter(|| runner.run_nuts(&model).expect("NUTS failed"));
        });

        group.bench_function("beta_bernoulli_mh", |b| {
            b.iter(|| runner.run_mh(&model).expect("MH failed"));
        });
    }

    // Normal-Normal
    {
        let model = NormalNormalModel::new();

        group.bench_function("normal_normal_nuts", |b| {
            b.iter(|| runner.run_nuts(&model).expect("NUTS failed"));
        });

        group.bench_function("normal_normal_mh", |b| {
            b.iter(|| runner.run_mh(&model).expect("MH failed"));
        });
    }

    // Gamma-Exponential
    {
        let model = GammaExponentialModel::new();

        group.bench_function("gamma_exponential_nuts", |b| {
            b.iter(|| runner.run_nuts(&model).expect("NUTS failed"));
        });

        group.bench_function("gamma_exponential_mh", |b| {
            b.iter(|| runner.run_mh(&model).expect("MH failed"));
        });
    }

    group.finish();
}

/// Benchmark with validation against analytical posteriors.
fn bench_conjugate_validation(c: &mut Criterion) {
    let mut group = c.benchmark_group("conjugate_validation");
    group.measurement_time(Duration::from_secs(45));
    group.sample_size(5);

    let config = BenchmarkConfig {
        chains: 4,
        warmup: 1000,
        samples: 2000,
        seed: Some(42),
        smart_init: true,
        target_accept: 0.8,
        mh_step_size: None,
    };

    let runner = BenchmarkRunner::new(config);

    // Beta-Bernoulli with validation
    {
        let model = BetaBernoulliModel::new(2.0, 2.0);

        group.bench_function("beta_bernoulli_validated", |b| {
            b.iter(|| {
                let nuts_result = runner.run_nuts(&model).expect("NUTS failed");
                let mh_result = runner.run_mh(&model).expect("MH failed");

                // Extract estimates
                if !nuts_result.diagnostics.param_diagnostics.is_empty() {
                    let nuts_param = &nuts_result.diagnostics.param_diagnostics[0];
                    let mh_param = &mh_result.diagnostics.param_diagnostics[0];

                    // Beta(2,2) prior with 6 successes, 4 failures -> Beta(8, 6)
                    // Mean = 8/(8+6) = 8/14 ≈ 0.571
                    // Var = (8*6)/((8+6)^2*(8+6+1)) = 48/(196*15) ≈ 0.0163
                    // Std ≈ 0.128
                    let true_mean = vec![0.571];
                    let true_std = vec![0.128];

                    let (nuts_mean_err, nuts_std_err) =
                        validate_posterior(&[nuts_param.mean], &[nuts_param.std], &true_mean, &true_std);

                    let (mh_mean_err, mh_std_err) =
                        validate_posterior(&[mh_param.mean], &[mh_param.std], &true_mean, &true_std);

                    black_box((nuts_mean_err, nuts_std_err, mh_mean_err, mh_std_err))
                } else {
                    black_box((0.0, 0.0, 0.0, 0.0))
                }
            });
        });
    }

    // Normal-Normal with validation
    {
        let model = NormalNormalModel::new();

        group.bench_function("normal_normal_validated", |b| {
            b.iter(|| {
                let nuts_result = runner.run_nuts(&model).expect("NUTS failed");
                let mh_result = runner.run_mh(&model).expect("MH failed");

                if !nuts_result.diagnostics.param_diagnostics.is_empty() {
                    let nuts_param = &nuts_result.diagnostics.param_diagnostics[0];
                    let mh_param = &mh_result.diagnostics.param_diagnostics[0];

                    // Normal(0, 10) prior, Normal(μ, 1) likelihood with 10 observations
                    // Posterior precision = 1/100 + 10/1 = 10.01
                    // Posterior mean ≈ weighted average based on precisions
                    // With data mean ≈ 5, posterior mean ≈ 4.95
                    let true_mean = vec![4.95];
                    let true_std = vec![0.316]; // 1/sqrt(10.01)

                    let (nuts_mean_err, nuts_std_err) =
                        validate_posterior(&[nuts_param.mean], &[nuts_param.std], &true_mean, &true_std);

                    let (mh_mean_err, mh_std_err) =
                        validate_posterior(&[mh_param.mean], &[mh_param.std], &true_mean, &true_std);

                    black_box((nuts_mean_err, nuts_std_err, mh_mean_err, mh_std_err))
                } else {
                    black_box((0.0, 0.0, 0.0, 0.0))
                }
            });
        });
    }

    group.finish();
}

/// Benchmark convergence rates for conjugate models.
fn bench_conjugate_convergence(c: &mut Criterion) {
    let mut group = c.benchmark_group("conjugate_convergence");
    group.measurement_time(Duration::from_secs(20));
    group.sample_size(5);

    // Test how quickly we reach target R-hat
    for warmup in [100, 200, 500, 1000] {
        let config = BenchmarkConfig {
            chains: 4,
            warmup,
            samples: 500,
            seed: Some(42),
            smart_init: true,
            target_accept: 0.8,
            mh_step_size: None,
        };

        let runner = BenchmarkRunner::new(config);
        let model = NormalNormalModel::new();

        group.bench_with_input(BenchmarkId::new("nuts_warmup", warmup), &warmup, |b, _| {
            b.iter(|| {
                let result = runner.run_nuts(&model).expect("NUTS failed");
                let converged = result.diagnostics.is_converged(1.01);
                black_box((result, converged))
            });
        });

        group.bench_with_input(BenchmarkId::new("mh_warmup", warmup), &warmup, |b, _| {
            b.iter(|| {
                let result = runner.run_mh(&model).expect("MH failed");
                let converged = result.diagnostics.is_converged(1.01);
                black_box((result, converged))
            });
        });
    }

    group.finish();
}

/// Benchmark ESS per second for conjugate models.
fn bench_conjugate_efficiency(c: &mut Criterion) {
    let mut group = c.benchmark_group("conjugate_efficiency");
    group.measurement_time(Duration::from_secs(30));
    group.sample_size(10);

    let config = BenchmarkConfig {
        chains: 4,
        warmup: 500,
        samples: 1000,
        seed: Some(42),
        smart_init: true,
        target_accept: 0.8,
        mh_step_size: None,
    };

    let runner = BenchmarkRunner::new(config);

    // Compare ESS/second across all conjugate models
    let mh_models = conjugate_models_mh();

    for model in &mh_models {
        let model_name = model.name();

        group.bench_with_input(
            BenchmarkId::new("mh_ess_per_sec", model_name),
            model.as_ref(),
            |b, _| {
                b.iter(|| {
                    let start = std::time::Instant::now();
                    // We need to create the closure directly here since we have a trait object
                    let closure = model.create_closure();
                    let mut config = aleator_mcmc::MCMCConfig::new()
                        .with_chains(runner.config.chains)
                        .with_warmup(runner.config.warmup)
                        .with_samples(runner.config.samples)
                        .with_thin(1)
                        .with_seed(runner.config.seed);
                    config.init_method = aleator_mcmc::InitMethod::FromPrior;
                    config.compute_diagnostics = true;
                    let sampler = aleator_mcmc::MetropolisHastings::new(
                        runner.config.mh_step_size.unwrap_or_else(|| model.step_size()),
                    )
                    .expect("Failed to create sampler");
                    let results = sampler.sample(closure.as_ref(), config).expect("MH failed");
                    let elapsed = start.elapsed().as_secs_f64();

                    // Extract samples and build diagnostics
                    let param_addresses = results.parameter_samples().parameter_addresses();
                    let mut all_chains = Vec::new();
                    if !param_addresses.is_empty() {
                        for addr in &param_addresses {
                            if let Some(chains) = results.parameter_samples().get_chain_samples_by_address(addr) {
                                all_chains = chains.to_vec();
                                break;
                            }
                        }
                    }
                    let diagnostics = aleator_diagnostics::ChainDiagnostics::compute(&all_chains);
                    let result = BenchmarkResults {
                        model_name: model_name.to_string(),
                        sampler: "MH".to_string(),
                        config: runner.config.clone(),
                        samples: all_chains,
                        elapsed_seconds: elapsed,
                        peak_memory_mb: 0.0,
                        diagnostics,
                    };
                    let ess_per_sec = result.diagnostics.mean_ess() / result.elapsed_seconds;
                    black_box((result, ess_per_sec))
                });
            },
        );
    }

    // NUTS versions
    {
        let model = BetaBernoulliModel::new(2.0, 2.0);
        group.bench_function("beta_bernoulli_nuts_ess_per_sec", |b| {
            b.iter(|| {
                let result = runner.run_nuts(&model).expect("NUTS failed");
                let ess_per_sec = result.diagnostics.mean_ess() / result.elapsed_seconds;
                black_box((result, ess_per_sec))
            });
        });
    }

    {
        let model = NormalNormalModel::new();
        group.bench_function("normal_normal_nuts_ess_per_sec", |b| {
            b.iter(|| {
                let result = runner.run_nuts(&model).expect("NUTS failed");
                let ess_per_sec = result.diagnostics.mean_ess() / result.elapsed_seconds;
                black_box((result, ess_per_sec))
            });
        });
    }

    {
        let model = GammaExponentialModel::new();
        group.bench_function("gamma_exponential_nuts_ess_per_sec", |b| {
            b.iter(|| {
                let result = runner.run_nuts(&model).expect("NUTS failed");
                let ess_per_sec = result.diagnostics.mean_ess() / result.elapsed_seconds;
                black_box((result, ess_per_sec))
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_conjugate_standard,
    bench_conjugate_validation,
    bench_conjugate_convergence,
    bench_conjugate_efficiency
);
criterion_main!(benches);
