//! Comprehensive benchmarks for challenging models that stress-test samplers.
//!
//! These models have difficult posterior geometries:
//! - Neal's Funnel (extreme scale variations)
//! - Banana Distribution (curved, narrow valleys)
//! - Multimodal Mixture (disconnected regions)

#![allow(clippy::arithmetic_side_effects)] // Benchmark timing arithmetic

use aleator_benchmarks::native_benchmarks::{
    BenchmarkConfig, BenchmarkResults, BenchmarkRunner,
    challenging::{BananaModel, MultimodalModel, NealsFunnelModel, challenging_models_mh},
};
use aleator_mcmc::MCMCSampler;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

/// Benchmark challenging models with standard settings.
fn bench_challenging_standard(c: &mut Criterion) {
    let mut group = c.benchmark_group("challenging_standard");
    group.measurement_time(Duration::from_secs(60));
    group.sample_size(10);

    let config = BenchmarkConfig {
        chains: 4,
        warmup: 2000,
        samples: 2000,
        seed: Some(42),
        smart_init: false,
        target_accept: 0.9, // Higher for stability
        mh_step_size: None,
    };

    let runner = BenchmarkRunner::new(config);

    // Neal's Funnel
    {
        let model = NealsFunnelModel::new(10);

        group.bench_function("neals_funnel_nuts", |b| {
            b.iter(|| runner.run_nuts(&model).expect("NUTS failed"));
        });

        group.bench_function("neals_funnel_mh", |b| {
            b.iter(|| runner.run_mh(&model).expect("MH failed"));
        });
    }

    // Banana Distribution
    {
        let model = BananaModel::new();

        group.bench_function("banana_nuts", |b| {
            b.iter(|| runner.run_nuts(&model).expect("NUTS failed"));
        });

        group.bench_function("banana_mh", |b| {
            b.iter(|| runner.run_mh(&model).expect("MH failed"));
        });
    }

    // Multimodal Mixture
    {
        let model = MultimodalModel::new();

        group.bench_function("multimodal_nuts", |b| {
            b.iter(|| runner.run_nuts(&model).expect("NUTS failed"));
        });

        group.bench_function("multimodal_mh", |b| {
            b.iter(|| runner.run_mh(&model).expect("MH failed"));
        });
    }

    group.finish();
}

/// Benchmark Neal's Funnel with different dimensions.
fn bench_funnel_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("funnel_scaling");
    group.measurement_time(Duration::from_secs(45));
    group.sample_size(10);

    // Test funnel with different dimensions
    for dimension in [5, 10, 20, 50] {
        let model = NealsFunnelModel::new(dimension);

        let config = BenchmarkConfig {
            chains: 2,
            warmup: 1000,
            samples: 1000,
            seed: Some(42),
            smart_init: false,
            target_accept: 0.9,
            mh_step_size: None,
        };

        let runner = BenchmarkRunner::new(config);

        group.bench_with_input(BenchmarkId::new("nuts", dimension), &dimension, |b, _| {
            b.iter(|| {
                let result = runner.run_nuts(&model).expect("NUTS failed");
                let divergences = result.diagnostics.divergences;
                black_box((result, divergences))
            });
        });

        group.bench_with_input(BenchmarkId::new("mh", dimension), &dimension, |b, _| {
            b.iter(|| runner.run_mh(&model).expect("MH failed"));
        });
    }

    group.finish();
}

/// Benchmark adaptation strategies for challenging geometries.
fn bench_adaptation_strategies(c: &mut Criterion) {
    let mut group = c.benchmark_group("adaptation_strategies");
    group.measurement_time(Duration::from_secs(60));
    group.sample_size(10);

    // Test different adaptation strategies on the funnel
    let model = NealsFunnelModel::new(10);

    // Test with/without smart initialization
    for smart_init in [false, true] {
        let config = BenchmarkConfig {
            chains: 4,
            warmup: 2000,
            samples: 1000,
            seed: Some(42),
            smart_init,
            target_accept: 0.9,
            mh_step_size: None,
        };

        let runner = BenchmarkRunner::new(config);

        group.bench_with_input(
            BenchmarkId::new("funnel_smart_init", smart_init),
            &smart_init,
            |b, _| {
                b.iter(|| {
                    let result = runner.run_nuts(&model).expect("NUTS failed");
                    let divergences = result.diagnostics.divergences;
                    let max_rhat = result.diagnostics.max_rhat();
                    black_box((result, divergences, max_rhat))
                });
            },
        );
    }

    // Test different target acceptance rates on banana
    let model = BananaModel::new();

    for target_accept in [0.6, 0.7, 0.8, 0.9, 0.95] {
        let config = BenchmarkConfig {
            chains: 2,
            warmup: 1000,
            samples: 1000,
            seed: Some(42),
            smart_init: false,
            target_accept,
            mh_step_size: None,
        };

        let runner = BenchmarkRunner::new(config);

        group.bench_with_input(
            BenchmarkId::new("banana_target_accept", format!("{:.2}", target_accept)),
            &target_accept,
            |b, _| {
                b.iter(|| {
                    let result = runner.run_nuts(&model).expect("NUTS failed");
                    let actual_accept = result.diagnostics.acceptance_rate;
                    black_box((result, actual_accept))
                });
            },
        );
    }

    group.finish();
}

/// Benchmark multimodal exploration capabilities.
fn bench_multimodal_exploration(c: &mut Criterion) {
    let mut group = c.benchmark_group("multimodal_exploration");
    group.measurement_time(Duration::from_secs(90));
    group.sample_size(10);

    let model = MultimodalModel::new();

    // Test with different warmup lengths to see mode discovery
    for warmup in [1000, 3000] {
        let config = BenchmarkConfig {
            chains: 4,
            warmup,
            samples: 1000,
            seed: Some(42),
            smart_init: false,
            target_accept: 0.9,
            mh_step_size: None,
        };

        let runner = BenchmarkRunner::new(config);

        group.bench_with_input(BenchmarkId::new("nuts_warmup", warmup), &warmup, |b, _| {
            b.iter(|| {
                let result = runner.run_nuts(&model).expect("NUTS failed");
                // Check if we found multiple modes
                // This would require analyzing the samples
                black_box(result)
            });
        });
    }

    // Compare MH with different step sizes for mode jumping
    for step_size in [0.5, 1.0, 2.0] {
        let config = BenchmarkConfig {
            chains: 4,
            warmup: 1000,
            samples: 1000,
            seed: Some(42),
            smart_init: false,
            target_accept: 0.8,
            mh_step_size: Some(step_size),
        };

        let runner = BenchmarkRunner::new(config);

        group.bench_with_input(
            BenchmarkId::new("mh_step_size", format!("{:.1}", step_size)),
            &step_size,
            |b, _| {
                b.iter(|| runner.run_mh(&model).expect("MH failed"));
            },
        );
    }

    group.finish();
}

/// Benchmark divergence recovery and numerical stability.
fn bench_numerical_stability(c: &mut Criterion) {
    let mut group = c.benchmark_group("numerical_stability");
    group.measurement_time(Duration::from_secs(45));
    group.sample_size(10);

    // Test models that commonly cause numerical issues
    let models = challenging_models_mh();

    for model in &models {
        let model_name = model.name();

        let config = BenchmarkConfig {
            chains: 4,
            warmup: 2000,
            samples: 1000,
            seed: Some(42),
            smart_init: false,
            target_accept: 0.9,
            mh_step_size: None,
        };

        let runner = BenchmarkRunner::new(config);

        group.bench_with_input(BenchmarkId::new("mh_stability", model_name), model.as_ref(), |b, _| {
            b.iter(|| {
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
                    elapsed_seconds: 0.0, // Not measuring time here
                    peak_memory_mb: 0.0,
                    diagnostics,
                };
                let acceptance = result.diagnostics.acceptance_rate;
                black_box((result, acceptance))
            });
        });
    }

    // NUTS versions with divergence tracking
    {
        let model = NealsFunnelModel::new(20);

        let config = BenchmarkConfig {
            chains: 4,
            warmup: 2000,
            samples: 1000,
            seed: Some(42),
            smart_init: true,
            target_accept: 0.95, // Very high for minimal divergences
            mh_step_size: None,
        };

        let runner = BenchmarkRunner::new(config);

        group.bench_function("funnel_20_nuts_divergences", |b| {
            b.iter(|| {
                let result = runner.run_nuts(&model).expect("NUTS failed");
                let divergences = result.diagnostics.divergences;
                black_box((result, divergences))
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_challenging_standard,
    bench_funnel_scaling,
    bench_adaptation_strategies,
    bench_multimodal_exploration,
    bench_numerical_stability
);
criterion_main!(benches);
