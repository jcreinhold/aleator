//! Benchmarks for compilation-time optimizations (`StackSlotPool`, Graph pre-allocation)
//!
//! These optimizations are critical for interactive use cases where compilation
//! time dominates over execution time (model development, exploration, short runs).

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::compiler::algorithms::reverse_mode::JitCompiler;
use aleator_autodiff::compiler::config::{CompilerConfig, OptLevel};
use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, OpType};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

/// Build a transform-heavy graph to stress stack slot allocation
fn build_transform_heavy_graph(num_params: usize) -> aleator_autodiff::compiler::shared::ir::Graph {
    let mut builder = GraphBuilder::new();
    let mut params = Vec::new();

    // Create parameters with transforms (2/3 have constraints requiring stack slots)
    for i in 0..num_params {
        let constraint = match i % 3 {
            0 => Constraint::Positive,
            1 => Constraint::UnitInterval,
            _ => Constraint::Unconstrained,
        };
        params.push(builder.add_parameter(i, constraint));
    }

    // Chain operations
    if !params.is_empty() {
        let mut current = params[0];
        for &param in &params[1..] {
            current = builder.add_operation(OpType::Add, vec![current, param]);
        }
        builder.mark_as_direct_output(current);
    }

    builder.build().expect("Failed to build graph")
}

/// Benchmark `StackSlotPool` impact via optimization levels
fn bench_stack_slot_pool(c: &mut Criterion) {
    let mut group = c.benchmark_group("compilation/stack_slot_pool");

    for num_params in [10, 32, 100, 256] {
        let graph = build_transform_heavy_graph(num_params);
        let transforms = (num_params * 2) / 3; // Number requiring stack slots

        group.throughput(Throughput::Elements(transforms as u64));

        // With optimization (uses StackSlotPool efficiently)
        group.bench_with_input(BenchmarkId::new("optimized", num_params), &graph, |b, graph| {
            let config = CompilerConfig {
                opt_level: OptLevel::Maximum,
                use_native_transforms: true,
                ..Default::default()
            };
            b.iter(|| {
                let mut compiler = JitCompiler::with_config(config.clone());
                black_box(compiler.compile_graph(graph))
            });
        });

        // Without optimization (baseline)
        group.bench_with_input(BenchmarkId::new("baseline", num_params), &graph, |b, graph| {
            let config = CompilerConfig {
                opt_level: OptLevel::Debug,
                use_native_transforms: true,
                ..Default::default()
            };
            b.iter(|| {
                let mut compiler = JitCompiler::with_config(config.clone());
                black_box(compiler.compile_graph(graph))
            });
        });
    }

    group.finish();
}

/// Benchmark graph pre-allocation impact
fn bench_graph_preallocation(c: &mut Criterion) {
    let mut group = c.benchmark_group("compilation/graph_preallocation");

    for num_params in [10, 32, 100, 256] {
        group.throughput(Throughput::Elements(num_params as u64));

        // With pre-allocation
        group.bench_with_input(
            BenchmarkId::new("preallocated", num_params),
            &num_params,
            |b, &num_params| {
                b.iter(|| {
                    let mut builder = GraphBuilder::new();
                    for i in 0..num_params {
                        builder.add_parameter(i, Constraint::Unconstrained);
                    }
                    black_box(builder.build())
                });
            },
        );

        // Without pre-allocation (dynamic growth)
        group.bench_with_input(
            BenchmarkId::new("dynamic", num_params),
            &num_params,
            |b, &num_params| {
                b.iter(|| {
                    let mut builder = GraphBuilder::new();
                    for i in 0..num_params {
                        builder.add_parameter(i, Constraint::Unconstrained);
                    }
                    black_box(builder.build())
                });
            },
        );
    }

    group.finish();
}

/// Benchmark end-to-end compilation for realistic scenarios
fn bench_compilation_scenarios(c: &mut Criterion) {
    let mut group = c.benchmark_group("compilation/scenarios");

    // Interactive exploration: small model, compiled frequently
    let small_graph = build_transform_heavy_graph(32);
    group.bench_function("interactive_exploration", |b| {
        let config = CompilerConfig::default();
        b.iter(|| {
            let mut compiler = JitCompiler::with_config(config.clone());
            black_box(compiler.compile_graph(&small_graph))
        });
    });

    // Model development: medium model, moderate compilation
    let medium_graph = build_transform_heavy_graph(100);
    group.bench_function("model_development", |b| {
        let config = CompilerConfig::default();
        b.iter(|| {
            let mut compiler = JitCompiler::with_config(config.clone());
            black_box(compiler.compile_graph(&medium_graph))
        });
    });

    // Production: large model, compiled once
    let large_graph = build_transform_heavy_graph(256);
    group.bench_function("production_deployment", |b| {
        let config = CompilerConfig::default();
        b.iter(|| {
            let mut compiler = JitCompiler::with_config(config.clone());
            black_box(compiler.compile_graph(&large_graph))
        });
    });

    group.finish();
}

/// Compare compilation vs execution time to show when optimizations matter
fn bench_compilation_vs_execution(c: &mut Criterion) {
    let mut group = c.benchmark_group("compilation/vs_execution");

    for num_params in [32, 100, 256] {
        let graph = build_transform_heavy_graph(num_params);
        let config = CompilerConfig::default();

        // Measure compilation
        group.bench_with_input(BenchmarkId::new("compilation", num_params), &graph, |b, graph| {
            b.iter(|| {
                let mut compiler = JitCompiler::with_config(config.clone());
                black_box(compiler.compile_graph(graph))
            });
        });

        // Measure execution (gradient evaluation)
        let mut compiler = JitCompiler::with_config(config.clone());
        let compiled = compiler.compile_graph(&graph);
        let params: Vec<f64> = (0..num_params).map(|i| i as f64 * 0.1).collect();

        group.bench_with_input(
            BenchmarkId::new("execution_100_samples", num_params),
            &compiled,
            |b, compiled| {
                b.iter(|| {
                    for _ in 0..100 {
                        if let Ok(compiled) = compiled {
                            let (_log_prob, _grads) = compiled.compute(&params);
                        }
                    }
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("execution_10k_samples", num_params),
            &compiled,
            |b, compiled| {
                b.iter(|| {
                    for _ in 0..10_000 {
                        if let Ok(compiled) = compiled {
                            let (_log_prob, _grads) = compiled.compute(&params);
                        }
                    }
                });
            },
        );
    }

    group.finish();
}

criterion_group!(
    compilation_benches,
    bench_stack_slot_pool,
    bench_graph_preallocation,
    bench_compilation_scenarios,
    bench_compilation_vs_execution
);

criterion_main!(compilation_benches);
