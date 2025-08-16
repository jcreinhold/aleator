//! Benchmarks for native transform implementations

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::autodiff::compiler::native::transforms::{BatchTransforms, ScalarTransforms};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

fn bench_exp_scalar(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_transforms/exp_scalar");

    for size in [10, 100, 1000] {
        let inputs: Vec<f64> = (0..size)
            .map(|i| (f64::from(i) - f64::from(size) / 2.0) * 0.1)
            .collect();

        group.throughput(Throughput::Elements(size as u64));

        group.bench_with_input(BenchmarkId::new("std_exp", size), &inputs, |b, inputs| {
            b.iter(|| {
                for &x in inputs {
                    black_box(x.exp());
                }
            });
        });

        group.bench_with_input(
            BenchmarkId::new("scalar_exp_with_jacobian", size),
            &inputs,
            |b, inputs| {
                b.iter(|| {
                    for &x in inputs {
                        black_box(ScalarTransforms::exp_with_jacobian(x));
                    }
                });
            },
        );
    }

    group.finish();
}

fn bench_exp_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_transforms/exp_batch");

    for size in [100, 1000, 10000] {
        let inputs: Vec<f64> = (0..size).map(|i| (i as f64 - size as f64 / 2.0) * 0.1).collect();
        let mut outputs = vec![0.0; size];

        group.throughput(Throughput::Elements(size as u64));

        group.bench_with_input(BenchmarkId::new("batch_simd", size), &inputs, |b, inputs| {
            b.iter(|| {
                BatchTransforms::exp_batch(inputs, &mut outputs);
                black_box(&outputs);
            });
        });

        group.bench_with_input(BenchmarkId::new("scalar_loop", size), &inputs, |b, inputs| {
            b.iter(|| {
                for (i, &x) in inputs.iter().enumerate() {
                    outputs[i] = x.exp();
                }
                black_box(&outputs);
            });
        });
    }

    group.finish();
}

fn bench_sigmoid(c: &mut Criterion) {
    let mut group = c.benchmark_group("native_transforms/sigmoid");

    for size in [100, 1000, 10000] {
        let inputs: Vec<f64> = (0..size).map(|i| (i as f64 - size as f64 / 2.0) * 0.01).collect();
        let mut outputs = vec![0.0; size];

        group.throughput(Throughput::Elements(size as u64));

        group.bench_with_input(BenchmarkId::new("batch_simd", size), &inputs, |b, inputs| {
            b.iter(|| {
                BatchTransforms::sigmoid_batch(inputs, &mut outputs);
                black_box(&outputs);
            });
        });

        group.bench_with_input(BenchmarkId::new("scalar_fast", size), &inputs, |b, inputs| {
            b.iter(|| {
                for (i, &x) in inputs.iter().enumerate() {
                    outputs[i] = ScalarTransforms::sigmoid_fast(x);
                }
                black_box(&outputs);
            });
        });

        group.bench_with_input(BenchmarkId::new("scalar_with_jacobian", size), &inputs, |b, inputs| {
            b.iter(|| {
                for (i, &x) in inputs.iter().enumerate() {
                    let (val, jac) = ScalarTransforms::sigmoid_with_jacobian(x);
                    outputs[i] = val;
                    black_box(jac);
                }
                black_box(&outputs);
            });
        });
    }

    group.finish();
}

criterion_group!(benches, bench_exp_scalar, bench_exp_batch, bench_sigmoid);
criterion_main!(benches);
