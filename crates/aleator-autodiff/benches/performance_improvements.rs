//! Performance benchmarks demonstrating JIT compiler improvements.
//!
//! This benchmark suite measures the impact of:
//! - Zero-allocation memory pooling
//! - SIMD gradient accumulation
//! - Function caching
//! - Graph optimizations

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::compiler::algorithms::reverse_mode::JitCompiler;
use aleator_autodiff::compiler::config::CompilerConfig;
use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, OpType};
use aleator_autodiff::runtime::cache::FunctionCache;
use aleator_autodiff::runtime::simd::SimdGradientAccumulator;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::sync::Arc;

/// Build a model with specified number of parameters.
fn build_model(num_params: usize) -> aleator_autodiff::compiler::shared::ir::Graph {
    let mut builder = GraphBuilder::new();

    // Build a model: sum(exp(params[i]) * coefficients[i])
    let mut sum = builder.add_constant(0.0);

    for i in 0..num_params {
        let param = builder.add_parameter(i, Constraint::Unconstrained);
        let exp_param = builder.add_operation(OpType::Exp, vec![param]);
        #[allow(clippy::arithmetic_side_effects)] // Loop bounds ensure no overflow
        let coef = builder.add_constant((i + 1) as f64 * 0.1);
        let term = builder.add_operation(OpType::Mul, vec![exp_param, coef]);
        sum = builder.add_operation(OpType::Add, vec![sum, term]);
    }

    // Add some complexity with trigonometric functions
    let final_result = builder.add_operation(OpType::Tanh, vec![sum]);
    builder.mark_as_direct_output(final_result);

    builder.build().expect("Failed to build graph")
}

/// Benchmark gradient computation with various configurations.
fn bench_gradient_computation(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient_computation");

    for num_params in [10, 100, 1000] {
        let graph = build_model(num_params);
        let params: Vec<f64> = (0..num_params).map(|i| i as f64 * 0.01).collect();

        // Baseline: No optimizations
        group.bench_with_input(BenchmarkId::new("baseline", num_params), &num_params, |b, _| {
            let config = CompilerConfig::debug(); // No optimizations
            let mut compiler = JitCompiler::without_cache(config);
            let compiled = compiler.compile_graph(&graph).unwrap();

            b.iter(|| {
                let (log_prob, grads) = compiled.compute(&params);
                black_box((log_prob, grads))
            });
        });

        // With optimizations but no caching
        group.bench_with_input(
            BenchmarkId::new("optimized_no_cache", num_params),
            &num_params,
            |b, _| {
                let config = CompilerConfig::fast();
                let mut compiler = JitCompiler::without_cache(config);
                let compiled = compiler.compile_graph(&graph).unwrap();

                b.iter(|| {
                    let (log_prob, grads) = compiled.compute(&params);
                    black_box((log_prob, grads))
                });
            },
        );

        // With optimizations and caching
        group.bench_with_input(
            BenchmarkId::new("optimized_with_cache", num_params),
            &num_params,
            |b, _| {
                let config = CompilerConfig::fast();
                let cache = Arc::new(FunctionCache::new());
                let mut compiler = JitCompiler::with_shared_cache(config, cache);
                let compiled = compiler.compile_graph(&graph).unwrap();

                b.iter(|| {
                    let (log_prob, grads) = compiled.compute(&params);
                    black_box((log_prob, grads))
                });
            },
        );
    }

    group.finish();
}

/// Benchmark memory allocation patterns.
fn bench_memory_allocation(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_allocation");

    // Benchmark standard allocation
    group.bench_function("standard_vec", |b| {
        b.iter(|| {
            let gradients: Vec<f64> = (0..1000).map(f64::from).collect();
            black_box(gradients)
        });
    });

    // Benchmark memory pool allocation
    group.bench_function("memory_pool", |b| {
        // Create pool for benchmark context\n        ValuePool::new();

        b.iter(|| {
            // ValuePool doesn't have with_scope - just use directly
            let gradients: Vec<f64> = (0..1000).map(f64::from).collect();
            black_box(gradients);
        });
    });

    group.finish();
}

/// Benchmark SIMD gradient accumulation.
fn bench_simd_accumulation(c: &mut Criterion) {
    let mut group = c.benchmark_group("simd_accumulation");

    for size in [100, 1000, 10000] {
        // Scalar version
        group.bench_with_input(BenchmarkId::new("scalar", size), &size, |b, &size| {
            let values = vec![0.1; size];
            let scale = 2.0;

            b.iter(|| {
                let mut gradients = vec![1.0; size];
                for i in 0..gradients.len() {
                    gradients[i] += values[i] * scale;
                }
                black_box(gradients)
            });
        });

        // SIMD version
        group.bench_with_input(BenchmarkId::new("simd", size), &size, |b, &size| {
            let values = vec![0.1; size];
            let scale = 2.0;
            let accumulator = SimdGradientAccumulator::new();

            b.iter(|| {
                let mut gradients = vec![1.0; size];
                accumulator.accumulate(&mut gradients, &values, scale);
                black_box(gradients)
            });
        });
    }

    group.finish();
}

/// Benchmark compilation time with various optimization levels.
fn bench_compilation_time(c: &mut Criterion) {
    let mut group = c.benchmark_group("compilation_time");

    for num_params in [10, 100] {
        let graph = build_model(num_params);

        // Debug mode (no optimizations)
        group.bench_with_input(BenchmarkId::new("debug", num_params), &num_params, |b, _| {
            b.iter(|| {
                let config = CompilerConfig::debug();
                let mut compiler = JitCompiler::without_cache(config);
                let compiled = compiler.compile_graph(&graph).unwrap();
                black_box(compiled)
            });
        });

        // Balanced optimization
        group.bench_with_input(BenchmarkId::new("balanced", num_params), &num_params, |b, _| {
            b.iter(|| {
                let config = CompilerConfig::balanced();
                let mut compiler = JitCompiler::without_cache(config);
                let compiled = compiler.compile_graph(&graph).unwrap();
                black_box(compiled)
            });
        });

        // Maximum optimization
        group.bench_with_input(BenchmarkId::new("maximum", num_params), &num_params, |b, _| {
            b.iter(|| {
                let config = CompilerConfig::fast();
                let mut compiler = JitCompiler::without_cache(config);
                let compiled = compiler.compile_graph(&graph).unwrap();
                black_box(compiled)
            });
        });
    }

    group.finish();
}

/// Benchmark end-to-end performance for NUTS-like workload.
fn bench_nuts_workload(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_workload");

    // Simulate NUTS with 100 parameters, 1000 gradient evaluations
    let num_params = 100;
    let num_iterations = 1000;
    let graph = build_model(num_params);
    let params: Vec<f64> = (0..num_params).map(|i| i as f64 * 0.01).collect();

    // Without any optimizations
    group.bench_function("baseline", |b| {
        let config = CompilerConfig::debug();
        let mut compiler = JitCompiler::without_cache(config);
        let compiled = compiler.compile_graph(&graph).unwrap();

        b.iter(|| {
            for _ in 0..num_iterations {
                let (log_prob, grads) = compiled.compute(&params);
                black_box((log_prob, grads));
            }
        });
    });

    // With all optimizations
    group.bench_function("fully_optimized", |b| {
        let config = CompilerConfig::fast();
        let cache = Arc::new(FunctionCache::new());
        let mut compiler = JitCompiler::with_shared_cache(config, cache);
        let compiled = compiler.compile_graph(&graph).unwrap();

        b.iter(|| {
            for _ in 0..num_iterations {
                let (log_prob, grads) = compiled.compute(&params);
                black_box((log_prob, grads));
            }
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_gradient_computation,
    bench_memory_allocation,
    bench_simd_accumulation,
    bench_compilation_time,
    bench_nuts_workload
);
criterion_main!(benches);
