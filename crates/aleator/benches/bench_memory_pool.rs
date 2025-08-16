//! Benchmarks for memory pool optimizations in autodiff.
//!
//! This benchmark compares:
//! 1. Standard Value allocation (baseline)
//! 2. Arena-based allocation
//! 3. Pooled Value allocation
//! 4. Fast operations with zero allocation

use aleator::autodiff::api::values::Value;
use aleator::autodiff::api::values::pooled::{BatchValue, FastValueOps, PooledGradientContext};
use aleator::autodiff::compiler::graphs::NodeId;
use aleator::autodiff::runtime::memory::{ArenaScope, PoolScope, PooledValue};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

/// Benchmark standard Value allocation patterns.
#[allow(clippy::arithmetic_side_effects)] // Benchmarks use safe arithmetic
fn bench_standard_allocation(c: &mut Criterion) {
    let mut group = c.benchmark_group("standard_allocation");

    // Single allocation
    group.bench_function("single_immediate", |b| {
        b.iter(|| {
            let v = Value::immediate(black_box(std::f64::consts::PI));
            black_box(v);
        });
    });

    group.bench_function("single_node", |b| {
        b.iter(|| {
            let v = Value::node(NodeId(black_box(42)));
            black_box(v);
        });
    });

    // Multiple allocations (typical expression)
    group.bench_function("expression_5_ops", |b| {
        b.iter(|| {
            let v1 = Value::immediate(black_box(1.0));
            let v2 = Value::immediate(black_box(2.0));
            let v3 = v1 + v2;
            let v4 = v3 * Value::immediate(black_box(3.0));
            let v5 = v4 - Value::immediate(black_box(4.0));
            black_box(v5);
        });
    });

    // Heavy allocation (gradient computation simulation)
    group.bench_function("gradient_100_ops", |b| {
        b.iter(|| {
            let mut acc = Value::immediate(0.0);
            for i in 0..100 {
                let v = Value::immediate(f64::from(i));
                acc = acc + v;
            }
            black_box(acc);
        });
    });

    group.finish();
}

/// Benchmark arena-based allocation.
fn bench_arena_allocation(c: &mut Criterion) {
    let mut group = c.benchmark_group("arena_allocation");

    group.bench_function("arena_100_nodes", |b| {
        b.iter(|| {
            let _scope = ArenaScope::new();
            for i in 0..100 {
                let (node, generation) = ArenaScope::alloc_node(NodeId(i));
                black_box((node, generation));
            }
            // Arena reset happens here
        });
    });

    group.bench_function("arena_with_reset", |b| {
        b.iter(|| {
            for _ in 0..10 {
                let _scope = ArenaScope::new();
                for i in 0..10 {
                    let (node, generation) = ArenaScope::alloc_node(NodeId(i));
                    black_box((node, generation));
                }
            }
        });
    });

    group.finish();
}

/// Benchmark pooled Value allocation.
fn bench_pooled_allocation(c: &mut Criterion) {
    let mut group = c.benchmark_group("pooled_allocation");

    group.bench_function("pooled_immediate", |b| {
        b.iter(|| {
            let v = PooledValue::immediate(black_box(std::f64::consts::PI));
            black_box(v);
        });
    });

    group.bench_function("pooled_node", |b| {
        b.iter(|| {
            let v = PooledValue::node(NodeId(black_box(42)));
            black_box(v);
        });
    });

    group.bench_function("pooled_with_release", |b| {
        b.iter(|| {
            let v1 = PooledValue::node(NodeId(1));
            let v2 = PooledValue::node(NodeId(2));
            PooledValue::release(v1);
            PooledValue::release(v2);
            let v3 = PooledValue::node(NodeId(3)); // Should reuse
            black_box(v3);
        });
    });

    group.finish();
}

/// Benchmark fast operations with zero allocation.
#[allow(clippy::arithmetic_side_effects)] // Benchmarks use safe arithmetic
fn bench_fast_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("fast_operations");

    let v1 = Value::immediate(2.0);
    let v2 = Value::immediate(3.0);
    let _n1 = Value::node(NodeId(1));

    group.bench_function("fast_add_immediate", |b| {
        b.iter(|| {
            let result = v1.fast_add(&v2);
            black_box(result);
        });
    });

    group.bench_function("standard_add_immediate", |b| {
        b.iter(|| {
            let result = v1.clone() + v2.clone();
            black_box(result);
        });
    });

    group.bench_function("fast_mul_immediate", |b| {
        b.iter(|| {
            let result = v1.fast_mul(&v2);
            black_box(result);
        });
    });

    group.bench_function("fast_neg", |b| {
        b.iter(|| {
            let result = v1.fast_neg();
            black_box(result);
        });
    });

    // Skip mixed operations as they require a GraphBuilder

    group.finish();
}

/// Benchmark batch operations with SIMD.
#[allow(clippy::arithmetic_side_effects)] // Safe arithmetic in benchmarks
fn bench_batch_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("batch_operations");

    for size in &[4u32, 8, 16, 32, 64] {
        let vals1: Vec<f64> = (0..*size).map(f64::from).collect();
        let vals2: Vec<f64> = (0..*size).map(|i| f64::from(i + 100)).collect();

        group.throughput(Throughput::Elements(u64::from(*size)));

        // Batch SIMD addition
        group.bench_with_input(BenchmarkId::new("batch_simd_add", size), size, |b, _| {
            b.iter(|| {
                let mut result = Vec::with_capacity(vals1.len());
                for chunk in vals1.chunks(8).zip(vals2.chunks(8)) {
                    let batch1 = BatchValue::from_values(chunk.0);
                    let batch2 = BatchValue::from_values(chunk.1);
                    let batch_result = batch1.simd_add(&batch2);
                    result.extend_from_slice(&batch_result.values);
                }
                black_box(result);
            });
        });

        // Standard scalar addition for comparison
        group.bench_with_input(BenchmarkId::new("scalar_add", size), size, |b, _| {
            b.iter(|| {
                let result: Vec<f64> = vals1.iter().zip(vals2.iter()).map(|(a, b)| a + b).collect();
                black_box(result);
            });
        });
    }

    group.finish();
}

/// Benchmark complete gradient computation with pooling.
#[allow(clippy::arithmetic_side_effects)] // Benchmarks use safe arithmetic
fn bench_gradient_computation(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient_computation");

    // Simulate a typical gradient computation workload
    fn compute_expression(n: usize) -> Value {
        let mut acc = Value::immediate(0.0);
        for i in 0..n {
            let x = Value::immediate(i as f64);
            let y = Value::immediate((i + 1) as f64);
            let z = x + y;
            acc = acc + z * Value::immediate(0.1);
        }
        acc
    }

    group.bench_function("standard_gradient_10", |b| {
        b.iter(|| {
            let result = compute_expression(10);
            black_box(result);
        });
    });

    group.bench_function("pooled_gradient_10", |b| {
        b.iter(|| {
            let result = PooledGradientContext::compute_with_pool(|| {
                let v = compute_expression(10);
                vec![v.as_f64()]
            });
            black_box(result);
        });
    });

    group.bench_function("standard_gradient_100", |b| {
        b.iter(|| {
            let result = compute_expression(100);
            black_box(result);
        });
    });

    group.bench_function("pooled_gradient_100", |b| {
        b.iter(|| {
            let result = PooledGradientContext::compute_with_pool(|| {
                let v = compute_expression(100);
                vec![v.as_f64()]
            });
            black_box(result);
        });
    });

    group.finish();
}

/// Benchmark memory usage patterns.
fn bench_memory_patterns(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_patterns");

    // Stack-like allocation pattern (typical for expressions)
    group.bench_function("stack_pattern_standard", |b| {
        b.iter(|| {
            let mut stack = Vec::with_capacity(100);
            for i in 0..100 {
                stack.push(Value::immediate(f64::from(i)));
                if i % 10 == 9 {
                    // Simulate consuming values
                    for _ in 0..5 {
                        stack.pop();
                    }
                }
            }
            black_box(stack);
        });
    });

    group.bench_function("stack_pattern_pooled", |b| {
        b.iter(|| {
            let _scope = PoolScope::new();
            let mut stack = Vec::with_capacity(100);
            for i in 0..100 {
                stack.push(PooledValue::immediate(f64::from(i)));
                if i % 10 == 9 {
                    // Return to pool
                    for _ in 0..5 {
                        if let Some(v) = stack.pop() {
                            PooledValue::release(v);
                        }
                    }
                }
            }
            black_box(stack);
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_standard_allocation,
    bench_arena_allocation,
    bench_pooled_allocation,
    bench_fast_operations,
    bench_batch_operations,
    bench_gradient_computation,
    bench_memory_patterns
);

criterion_main!(benches);
