//! Benchmarks comparing old and new NativeBackend implementations

use aleator_core::backend::NativeBackend as OldNativeBackend;
use aleator_core::backend::native::NativeBackend as NewNativeBackend;
use aleator_core::backend::{ComputationBackend, ComputeBackend, TensorOps};
use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};

fn bench_scalar_ops(c: &mut Criterion) {
    let mut group = c.benchmark_group("scalar_operations");

    // Old backend scalar operations
    group.bench_function("old_scalar_add", |b| {
        let x = <OldNativeBackend<f64> as ComputationBackend>::from_f64(2.0);
        let y = <OldNativeBackend<f64> as ComputationBackend>::from_f64(3.0);

        b.iter(|| <OldNativeBackend<f64> as ComputationBackend>::add(black_box(&x), black_box(&y)));
    });

    // New backend scalar operations
    group.bench_function("new_scalar_add", |b| {
        let backend = NewNativeBackend::<f64>::new();
        let x = backend.scalar(2.0);
        let y = backend.scalar(3.0);

        b.iter(|| backend.add(black_box(&x), black_box(&y)));
    });

    // Math functions comparison
    group.bench_function("old_scalar_exp", |b| {
        let x = <OldNativeBackend<f64> as ComputationBackend>::from_f64(2.0);

        b.iter(|| <OldNativeBackend<f64> as ComputationBackend>::exp(black_box(&x)));
    });

    group.bench_function("new_scalar_exp", |b| {
        let backend = NewNativeBackend::<f64>::new();
        let x = backend.scalar(2.0);

        b.iter(|| backend.exp(black_box(&x)));
    });

    group.finish();
}

fn bench_tensor_ops(c: &mut Criterion) {
    let mut group = c.benchmark_group("tensor_operations");

    for size in [10, 100, 1000].iter() {
        let data: Vec<f64> = (0..*size * *size).map(|i| i as f64).collect();

        // Old backend tensor operations
        group.bench_with_input(BenchmarkId::new("old_tensor_add", size), size, |b, &size| {
            let scalars: Vec<_> = data
                .iter()
                .map(|&x| <OldNativeBackend<f64> as ComputationBackend>::from_f64(x))
                .collect();
            let a = <OldNativeBackend<f64> as ComputationBackend>::scalars_to_tensor(&scalars);
            let b = a.clone();

            b.iter(|| <OldNativeBackend<f64> as ComputationBackend>::tensor_add(black_box(&a), black_box(&b)));
        });

        // New backend tensor operations
        group.bench_with_input(BenchmarkId::new("new_tensor_add", size), size, |b, &size| {
            let backend = NewNativeBackend::<f64>::new();
            let a = backend.from_slice(&data, &[size, size]);
            let b = a.clone();

            b.iter(|| backend.add(black_box(&a), black_box(&b)));
        });
    }

    group.finish();
}

fn bench_broadcasting(c: &mut Criterion) {
    let mut group = c.benchmark_group("broadcasting");

    let sizes = vec![10, 100, 1000];

    for size in sizes {
        // Scalar-tensor broadcasting
        group.bench_with_input(BenchmarkId::new("old_scalar_tensor_mul", size), &size, |b, &size| {
            let scalar = <OldNativeBackend<f64> as ComputationBackend>::from_f64(2.0);
            let data: Vec<_> = (0..size)
                .map(|i| <OldNativeBackend<f64> as ComputationBackend>::from_f64(i as f64))
                .collect();
            let tensor = <OldNativeBackend<f64> as ComputationBackend>::scalars_to_tensor(&data);

            b.iter(|| {
                <OldNativeBackend<f64> as ComputationBackend>::scalar_tensor_mul(black_box(&scalar), black_box(&tensor))
            });
        });

        group.bench_with_input(BenchmarkId::new("new_scalar_tensor_mul", size), &size, |b, &size| {
            let backend = NewNativeBackend::<f64>::new();
            let scalar = backend.scalar(2.0);
            let data: Vec<f64> = (0..size).map(|i| i as f64).collect();
            let tensor = backend.from_slice(&data, &[size]);

            b.iter(|| backend.mul(black_box(&scalar), black_box(&tensor)));
        });
    }

    group.finish();
}

fn bench_reductions(c: &mut Criterion) {
    let mut group = c.benchmark_group("reductions");

    let sizes = vec![10, 50, 100];

    for size in sizes {
        let data: Vec<f64> = (0..size * size).map(|i| i as f64).collect();

        // Sum reduction
        group.bench_with_input(BenchmarkId::new("old_tensor_sum", size), &size, |b, &size| {
            let scalars: Vec<_> = data
                .iter()
                .map(|&x| <OldNativeBackend<f64> as ComputationBackend>::from_f64(x))
                .collect();
            let tensor = <OldNativeBackend<f64> as ComputationBackend>::scalars_to_tensor(&scalars);

            b.iter(|| <OldNativeBackend<f64> as ComputationBackend>::tensor_sum(black_box(&tensor)));
        });

        group.bench_with_input(BenchmarkId::new("new_tensor_sum", size), &size, |b, &size| {
            let backend = NewNativeBackend::<f64>::new();
            let tensor = backend.from_slice(&data, &[size, size]);

            b.iter(|| backend.sum(black_box(&tensor), None));
        });

        // Mean reduction
        group.bench_with_input(BenchmarkId::new("new_tensor_mean", size), &size, |b, &size| {
            let backend = NewNativeBackend::<f64>::new();
            let tensor = backend.from_slice(&data, &[size, size]);

            b.iter(|| backend.mean(black_box(&tensor), None));
        });

        // Axis reduction
        group.bench_with_input(BenchmarkId::new("new_sum_axis_0", size), &size, |b, &size| {
            let backend = NewNativeBackend::<f64>::new();
            let tensor = backend.from_slice(&data, &[size, size]);

            b.iter(|| backend.sum(black_box(&tensor), Some(0)));
        });
    }

    group.finish();
}

fn bench_shape_ops(c: &mut Criterion) {
    let mut group = c.benchmark_group("shape_operations");

    let size = 100;
    let data: Vec<f64> = (0..size * size).map(|i| i as f64).collect();

    // Reshape
    group.bench_function("new_reshape", |b| {
        let backend = NewNativeBackend::<f64>::new();
        let tensor = backend.from_slice(&data, &[size, size]);

        b.iter(|| backend.reshape(black_box(&tensor), &[size * size]));
    });

    // Transpose
    group.bench_function("new_transpose", |b| {
        let backend = NewNativeBackend::<f64>::new();
        let tensor = backend.from_slice(&data, &[size, size]);

        b.iter(|| backend.transpose(black_box(&tensor)));
    });

    // Broadcasting
    group.bench_function("new_broadcast", |b| {
        let backend = NewNativeBackend::<f64>::new();
        let vector = backend.from_slice(&data[..size], &[size]);

        b.iter(|| backend.broadcast(black_box(&vector), &[size, size]));
    });

    group.finish();
}

fn bench_linear_algebra(c: &mut Criterion) {
    let mut group = c.benchmark_group("linear_algebra");

    for size in [10, 50, 100].iter() {
        let data: Vec<f64> = (0..*size * *size).map(|i| i as f64).collect();

        // Matrix multiplication
        group.bench_with_input(BenchmarkId::new("new_matmul", size), size, |b, &size| {
            let backend = NewNativeBackend::<f64>::new();
            let a = backend.from_slice(&data, &[size, size]);
            let b = backend.from_slice(&data, &[size, size]);

            b.iter(|| backend.matmul(black_box(&a), black_box(&b)));
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_scalar_ops,
    bench_tensor_ops,
    bench_broadcasting,
    bench_reductions,
    bench_shape_ops,
    bench_linear_algebra
);
criterion_main!(benches);
