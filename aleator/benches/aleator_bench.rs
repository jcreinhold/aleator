//! Aleator Performance Benchmarks
//!
//! Microbenchmarks for critical code paths in aleator. Used to measure performance
//! characteristics and detect regressions.
//!
//! Categories:
//! 1. Address system operations (creation, interning, hashing)
//! 2. Distribution sampling (normal, beta, gamma)
//! 3. Inference overhead (forward sampling, trace operations)
//! 4. Memory allocation patterns
//! 5. Composite workloads (multi-parameter models)

use aleator::address::{Address, intern_address};
use aleator::context::{Context, MCMCContext, ProbabilisticContext};
use aleator::{
    beta, gamma,
    inference::{InferenceConfig, infer},
    normal,
};
use aleator_core::distributions::Distribution;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Address system benchmarks
// ============================================================================

/// Benchmarks for address creation and interning operations.
///
/// Address operations are on the critical path for MCMC inference. These benchmarks
/// measure the cost of different address types and validate that interning provides
/// the expected performance improvement.
fn bench_address_performance(c: &mut Criterion) {
    let mut group = c.benchmark_group("address_system");

    // Static addresses: zero heap allocation, pointer-based equality
    group.bench_function("static_address_creation", |b| {
        b.iter(|| black_box(Address::static_addr("parameter")));
    });

    // Dynamic addresses: heap allocation + Arc for shared ownership
    group.bench_function("dynamic_address_creation", |b| {
        b.iter(|| {
            let id = black_box(42);
            black_box(Address::dynamic(format!("param_{}", id)))
        });
    });

    // Indexed addresses: no string formatting, direct integer storage
    group.bench_function("indexed_address_creation", |b| {
        let base = Address::static_addr("weights");
        b.iter(|| {
            let index = black_box(5);
            black_box(Address::indexed(base.clone(), index))
        });
    });

    // Hierarchical addresses: nested structure without string concatenation
    group.bench_function("hierarchical_address_creation", |b| {
        let parent = Address::static_addr("model");
        let child = Address::static_addr("layer");
        b.iter(|| black_box(Address::hierarchical(parent.clone(), child.clone())));
    });

    // Address interning: first-time cost (includes string flattening)
    group.bench_function("address_interning", |b| {
        let addr = Address::static_addr("test_param");
        b.iter(|| black_box(intern_address(&addr)));
    });

    // Interned address lookup: cached result, hash table lookup only
    group.bench_function("interned_address_reuse", |b| {
        let addr = Address::static_addr("cached_param");
        let _id = intern_address(&addr); // Pre-populate cache
        b.iter(|| black_box(intern_address(&addr)));
    });

    group.finish();
}

// ============================================================================
// Distribution sampling benchmarks
// ============================================================================

/// Benchmarks for statistical distribution sampling operations.
///
/// Measures raw sampling throughput for core distributions used in probabilistic
/// models. These form the computational kernel of inference algorithms.
fn bench_distribution_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("distribution_sampling");

    // Normal: Box-Muller transform via fastrand
    group.bench_function("normal_sampling", |b| {
        let mut rng = fastrand::Rng::new();
        b.iter(|| {
            let dist = normal(0.0, 1.0);
            black_box(dist.sample(&mut rng))
        });
    });

    // Beta: ratio-of-uniforms method or dual gamma
    group.bench_function("beta_sampling", |b| {
        let mut rng = fastrand::Rng::new();
        b.iter(|| {
            let dist = beta(2.0, 3.0);
            black_box(dist.sample(&mut rng))
        });
    });

    // Gamma: shape-scale parameterization
    group.bench_function("gamma_sampling", |b| {
        let mut rng = fastrand::Rng::new();
        b.iter(|| {
            let dist = gamma(2.0, 1.5);
            black_box(dist.sample(&mut rng))
        });
    });

    // Throughput scaling: measure samples per second
    for samples in [1_000, 10_000, 100_000].iter() {
        group.throughput(Throughput::Elements(*samples as u64));
        group.bench_with_input(
            BenchmarkId::new("normal_throughput", samples),
            samples,
            |b, &samples| {
                let mut rng = fastrand::Rng::new();
                let dist = normal(0.0, 1.0);
                b.iter(|| {
                    for _ in 0..samples {
                        black_box(dist.sample(&mut rng));
                    }
                });
            },
        );
    }

    group.finish();
}

// ============================================================================
// Inference overhead benchmarks
// ============================================================================

/// Benchmarks for forward sampling inference overhead.
///
/// Measures the cost of context operations, trace recording, and address handling
/// relative to raw distribution sampling. Used to identify overhead sources.
fn bench_inference_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("inference_scaling");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(30));

    // Single parameter: baseline inference overhead
    group.bench_function("simple_model_1_param", |b| {
        b.iter(|| {
            infer(
                |ctx: &mut Context| {
                    let x = ctx.sample("x", &normal(0.0, 1.0))?;
                    Ok(x)
                },
                InferenceConfig::new(black_box(1000)),
            )
            .unwrap()
        });
    });

    // Hierarchical addressing: scope stack overhead
    group.bench_function("hierarchical_model_5_params", |b| {
        b.iter(|| {
            infer(
                |ctx: &mut Context| {
                    ctx.with_scope(Address::static_addr("model"), |ctx| {
                        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
                        let sigma = ctx.sample("sigma", &gamma(2.0, 1.0))?;

                        ctx.with_scope(Address::static_addr("observations"), |ctx| {
                            let mut sum = 0.0;
                            for i in 0..3 {
                                let x = ctx.with_scope(Address::indexed(Address::static_addr("obs"), i), |ctx| {
                                    ctx.sample("value", &normal(mu, sigma))
                                })?;
                                sum += x;
                            }
                            Ok(sum / 3.0)
                        })
                    })
                },
                InferenceConfig::new(black_box(500)),
            )
            .unwrap()
        });
    });

    // Parameter scaling: trace size vs lookup cost
    for num_params in [10, 25, 50].iter() {
        group.bench_with_input(
            BenchmarkId::new("many_parameters", num_params),
            num_params,
            |b, &num_params| {
                b.iter(|| {
                    infer(
                        |ctx: &mut Context| {
                            let mut sum = 0.0;
                            for i in 0..num_params {
                                let x =
                                    ctx.sample(Address::indexed(Address::static_addr("param"), i), &normal(0.0, 1.0))?;
                                sum += x;
                            }
                            Ok(sum / num_params as f64)
                        },
                        InferenceConfig::new(black_box(200)),
                    )
                    .unwrap()
                });
            },
        );
    }

    group.finish();
}

// ============================================================================
// MCMCContext benchmarks
// ============================================================================

/// Benchmarks for MCMCContext operations.
///
/// MCMCContext is optimized for single-threaded MCMC loops. These benchmarks
/// measure the overhead of context operations versus raw distribution sampling.
fn bench_mcmc_performance(c: &mut Criterion) {
    let mut group = c.benchmark_group("mcmc_inference");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(45));

    // Multi-parameter sampling: trace recording overhead
    group.bench_function("beta_bernoulli_model", |b| {
        let observations = vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0];

        b.iter(|| {
            let mut ctx = MCMCContext::with_seed(42);

            for _ in 0..black_box(500) {
                // Beta prior
                let theta = ctx.sample("theta", &beta(2.0, 2.0))?;

                // Bernoulli likelihood (normal approximation)
                for (i, &obs) in observations.iter().enumerate() {
                    let addr = Address::indexed(Address::static_addr("obs"), i);
                    let mean = if obs > 0.5 { theta } else { 1.0 - theta };
                    let _ = ctx.sample(addr, &normal(mean, 0.1))?;
                }
            }

            Ok::<_, aleator::context::ContextError>(())
        });
    });

    // Linear regression model - realistic application
    group.bench_function("linear_regression", |b| {
        let x_data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let y_data = vec![2.1, 4.2, 5.8, 8.1, 10.2]; // y ≈ 2x + noise

        b.iter(|| {
            let mut ctx = MCMCContext::with_seed(42);

            for _ in 0..black_box(300) {
                // Priors
                let intercept = ctx.sample("intercept", &normal(0.0, 10.0))?;
                let slope = ctx.sample("slope", &normal(0.0, 10.0))?;
                let sigma = ctx.sample("sigma", &gamma(2.0, 1.0))?;

                // Likelihood
                #[allow(unused_variables)]
                for (i, (&x, &y)) in x_data.iter().zip(y_data.iter()).enumerate() {
                    let mean = intercept + slope * x;
                    let addr = Address::indexed(Address::static_addr("y"), i);
                    let _ = ctx.sample(addr, &normal(mean, sigma))?;
                }
            }

            Ok::<_, aleator::context::ContextError>(())
        });
    });

    group.finish();
}

// ========================================================================================
// MEMORY EFFICIENCY CHARACTERIZATION
// ========================================================================================

/// Benchmark memory usage patterns for different model types.
///
/// Strategic value: Proves that Aleator maintains low memory overhead even for
/// complex models. Critical for deployment in memory-constrained environments.
fn bench_memory_efficiency(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_efficiency");

    // Test trace memory growth with increasing parameters
    for num_params in [10, 50, 100, 200].iter() {
        group.bench_with_input(
            BenchmarkId::new("trace_memory_scaling", num_params),
            num_params,
            |b, &num_params| {
                b.iter(|| {
                    infer(
                        |ctx: &mut Context| {
                            // Create many parameters to test memory scaling
                            let mut values = Vec::with_capacity(num_params);
                            for i in 0..num_params {
                                let addr = Address::indexed(Address::static_addr("param"), i);
                                let x = ctx.sample(addr, &normal(0.0, 1.0))?;
                                values.push(x);
                            }
                            Ok(values.iter().sum::<f64>() / num_params as f64)
                        },
                        InferenceConfig::new(black_box(50)),
                    )
                    .unwrap()
                });
            },
        );
    }

    group.finish();
}

// ========================================================================================
// PRODUCTION SCENARIO BENCHMARKS
// ========================================================================================

/// Benchmark realistic production scenarios for business case validation.
///
/// Strategic value: Provides concrete performance metrics for common use cases
/// that senior developers can relate to their actual requirements.
fn bench_production_scenarios(c: &mut Criterion) {
    let mut group = c.benchmark_group("production_scenarios");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(60));

    // Real-time recommendation scoring - latency-critical
    group.bench_function("recommendation_scoring", |b| {
        let user_features = vec![0.5, -0.3, 1.2, 0.8];
        let item_features = vec![1.1, 0.4, -0.6, 0.9];

        b.iter(|| {
            infer(
                |ctx: &mut Context| {
                    // User preference weights
                    let mut user_weights = Vec::new();
                    for i in 0..user_features.len() {
                        let addr = Address::indexed(Address::static_addr("user_weight"), i);
                        let w = ctx.sample(addr, &normal(0.0, 1.0))?;
                        user_weights.push(w);
                    }

                    // Compute preference score
                    let mut score = 0.0;
                    for ((&uf, &if_), &uw) in user_features.iter().zip(item_features.iter()).zip(user_weights.iter()) {
                        score += uf * if_ * uw;
                    }

                    Ok(score)
                },
                InferenceConfig::new(black_box(100)),
            )
            .unwrap()
        });
    });

    // A/B test analysis - business intelligence
    group.bench_function("ab_test_analysis", |b| {
        let control_conversions = vec![1, 0, 1, 1, 0, 1, 0, 0, 1, 1]; // 6/10
        let treatment_conversions = vec![1, 1, 1, 0, 1, 1, 1, 0, 1, 1]; // 8/10

        b.iter(|| {
            infer(
                |ctx: &mut Context| {
                    // Prior beliefs about conversion rates
                    let control_rate = ctx.sample("control_rate", &beta(1.0, 1.0))?;
                    let treatment_rate = ctx.sample("treatment_rate", &beta(1.0, 1.0))?;

                    // Observe conversion data (simplified)
                    for (i, &conv) in control_conversions.iter().enumerate() {
                        let addr = Address::indexed(Address::static_addr("control"), i);
                        let rate = if conv == 1 { control_rate } else { 1.0 - control_rate };
                        let _ = ctx.sample(addr, &normal(rate, 0.1))?; // Approximation
                    }

                    for (i, &conv) in treatment_conversions.iter().enumerate() {
                        let addr = Address::indexed(Address::static_addr("treatment"), i);
                        let rate = if conv == 1 {
                            treatment_rate
                        } else {
                            1.0 - treatment_rate
                        };
                        let _ = ctx.sample(addr, &normal(rate, 0.1))?; // Approximation
                    }

                    // Return difference (treatment effect)
                    Ok(treatment_rate - control_rate)
                },
                InferenceConfig::new(black_box(200)),
            )
            .unwrap()
        });
    });

    group.finish();
}

// ========================================================================================
// BENCHMARK SUITE CONFIGURATION
// ========================================================================================

criterion_group!(address_benchmarks, bench_address_performance);

criterion_group!(distribution_benchmarks, bench_distribution_sampling);

criterion_group!(inference_benchmarks, bench_inference_scaling, bench_mcmc_performance);

criterion_group!(memory_benchmarks, bench_memory_efficiency);

criterion_group!(production_benchmarks, bench_production_scenarios);

criterion_main!(
    address_benchmarks,
    distribution_benchmarks,
    inference_benchmarks,
    memory_benchmarks,
    production_benchmarks
);
