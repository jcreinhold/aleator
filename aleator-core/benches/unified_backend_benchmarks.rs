//! Performance benchmarks for unified tensor backend architecture
//!
//! These benchmarks ensure that the unified architecture doesn't
//! introduce performance regressions.

use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId};
use aleator_core::backend::{ComputeBackend, NativeBackend};
use aleator_core::distributions::*;
use aleator_core::prelude::*;
use rand::thread_rng;

fn bench_scalar_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("scalar_operations");
    
    let backend = NativeBackend::<f64>::new();
    
    group.bench_function("scalar_creation", |b| {
        b.iter(|| {
            let x = backend.scalar(black_box(2.0));
            black_box(x)
        })
    });
    
    group.bench_function("scalar_addition", |b| {
        let a = backend.scalar(2.0);
        let b = backend.scalar(3.0);
        
        b.iter(|| {
            let result = backend.add(black_box(&a), black_box(&b));
            black_box(result)
        })
    });
    
    group.bench_function("scalar_multiplication", |b| {
        let a = backend.scalar(2.0);
        let b = backend.scalar(3.0);
        
        b.iter(|| {
            let result = backend.mul(black_box(&a), black_box(&b));
            black_box(result)
        })
    });
    
    group.bench_function("scalar_exp", |b| {
        let x = backend.scalar(1.0);
        
        b.iter(|| {
            let result = backend.exp(black_box(&x));
            black_box(result)
        })
    });
    
    group.bench_function("scalar_log", |b| {
        let x = backend.scalar(2.0);
        
        b.iter(|| {
            let result = backend.log(black_box(&x));
            black_box(result)
        })
    });
    
    group.bench_function("scalar_sqrt", |b| {
        let x = backend.scalar(4.0);
        
        b.iter(|| {
            let result = backend.sqrt(black_box(&x));
            black_box(result)
        })
    });
    
    group.finish();
}

fn bench_tensor_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("tensor_operations");
    
    let backend = NativeBackend::<f64>::new();
    
    for size in [10, 100, 1000, 10000].iter() {
        let data: Vec<f64> = (0..*size).map(|i| i as f64).collect();
        let tensor = backend.create_from_slice(&data, &[*size]);
        
        group.bench_with_input(
            BenchmarkId::new("tensor_sum", size),
            size,
            |b, _| {
                b.iter(|| {
                    let result = backend.sum(black_box(&tensor), None);
                    black_box(result)
                })
            },
        );
        
        group.bench_with_input(
            BenchmarkId::new("tensor_mean", size),
            size,
            |b, _| {
                b.iter(|| {
                    let result = backend.mean(black_box(&tensor), None);
                    black_box(result)
                })
            },
        );
        
        group.bench_with_input(
            BenchmarkId::new("tensor_max", size),
            size,
            |b, _| {
                b.iter(|| {
                    let result = backend.max(black_box(&tensor), None);
                    black_box(result)
                })
            },
        );
        
        group.bench_with_input(
            BenchmarkId::new("tensor_exp", size),
            size,
            |b, _| {
                b.iter(|| {
                    let result = backend.exp(black_box(&tensor));
                    black_box(result)
                })
            },
        );
    }
    
    group.finish();
}

fn bench_distribution_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("distribution_sampling");
    
    let backend = NativeBackend::<f64>::new();
    let mut rng = thread_rng();
    
    // Normal distribution
    let normal_dist = normal(&backend, 0.0, 1.0);
    group.bench_function("normal_scalar_sample", |b| {
        b.iter(|| {
            let sample = normal_dist.sample(black_box(&mut rng));
            black_box(sample)
        })
    });
    
    // Beta distribution
    let beta_dist = beta(&backend, 2.0, 5.0);
    group.bench_function("beta_scalar_sample", |b| {
        b.iter(|| {
            let sample = beta_dist.sample(black_box(&mut rng));
            black_box(sample)
        })
    });
    
    // Gamma distribution
    let gamma_dist = gamma(&backend, 2.0, 1.0);
    group.bench_function("gamma_scalar_sample", |b| {
        b.iter(|| {
            let sample = gamma_dist.sample(black_box(&mut rng));
            black_box(sample)
        })
    });
    
    // Uniform distribution
    let uniform_dist = uniform(&backend, 0.0, 1.0);
    group.bench_function("uniform_scalar_sample", |b| {
        b.iter(|| {
            let sample = uniform_dist.sample(black_box(&mut rng));
            black_box(sample)
        })
    });
    
    // Bernoulli distribution
    let bernoulli_dist = bernoulli(&backend, 0.5);
    group.bench_function("bernoulli_scalar_sample", |b| {
        b.iter(|| {
            let sample = bernoulli_dist.sample(black_box(&mut rng));
            black_box(sample)
        })
    });
    
    // Categorical distribution
    let categorical_dist = categorical(&backend, vec![0.25, 0.25, 0.25, 0.25]);
    group.bench_function("categorical_scalar_sample", |b| {
        b.iter(|| {
            let sample = categorical_dist.sample(black_box(&mut rng));
            black_box(sample)
        })
    });
    
    group.finish();
}

fn bench_distribution_log_prob(c: &mut Criterion) {
    let mut group = c.benchmark_group("distribution_log_prob");
    
    let backend = NativeBackend::<f64>::new();
    
    let normal_dist = normal(&backend, 0.0, 1.0);
    group.bench_function("normal_scalar_log_prob", |b| {
        let value = backend.scalar(0.5);
        b.iter(|| {
            let log_prob = normal_dist.log_prob(black_box(&value));
            black_box(log_prob)
        })
    });
    
    let test_tensor = backend.create_from_slice(&[0.0, 0.5, 1.0, 1.5], &[4]);
    group.bench_function("normal_tensor_log_prob", |b| {
        b.iter(|| {
            let log_prob = normal_dist.log_prob(black_box(&test_tensor));
            black_box(log_prob)
        })
    });
    
    let beta_dist = beta(&backend, 2.0, 3.0);
    group.bench_function("beta_scalar_log_prob", |b| {
        let value = backend.scalar(0.5);
        b.iter(|| {
            let log_prob = beta_dist.log_prob(black_box(&value));
            black_box(log_prob)
        })
    });
    
    let gamma_dist = gamma(&backend, 2.0, 1.0);
    group.bench_function("gamma_scalar_log_prob", |b| {
        let value = backend.scalar(1.0);
        b.iter(|| {
            let log_prob = gamma_dist.log_prob(black_box(&value));
            black_box(log_prob)
        })
    });
    
    group.finish();
}

fn bench_broadcasting(c: &mut Criterion) {
    let mut group = c.benchmark_group("broadcasting");
    
    let backend = NativeBackend::<f64>::new();
    
    let scalar = backend.scalar(5.0);
    
    for size in [100, 1000, 10000].iter() {
        let vector_data: Vec<f64> = (0..*size).map(|i| i as f64).collect();
        let vector = backend.create_from_slice(&vector_data, &[*size]);
        
        group.bench_with_input(
            BenchmarkId::new("scalar_vector_add", size),
            size,
            |b, _| {
                b.iter(|| {
                    let result = backend.add(black_box(&scalar), black_box(&vector));
                    black_box(result)
                })
            },
        );
        
        group.bench_with_input(
            BenchmarkId::new("scalar_vector_mul", size),
            size,
            |b, _| {
                b.iter(|| {
                    let result = backend.mul(black_box(&scalar), black_box(&vector));
                    black_box(result)
                })
            },
        );
    }
    
    group.finish();
}

fn bench_shape_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("shape_operations");
    
    let backend = NativeBackend::<f64>::new();
    
    let data: Vec<f64> = (0..10000).map(|i| i as f64).collect();
    let tensor = backend.create_from_slice(&data, &[100, 100]);
    
    group.bench_function("reshape", |b| {
        b.iter(|| {
            let reshaped = backend.reshape(black_box(&tensor), &[10000]);
            black_box(reshaped)
        })
    });
    
    group.bench_function("transpose", |b| {
        b.iter(|| {
            let transposed = backend.transpose(black_box(&tensor));
            black_box(transposed)
        })
    });
    
    let vector = backend.create_from_slice(&data[..1000], &[1000]);
    group.bench_function("unsqueeze", |b| {
        b.iter(|| {
            let unsqueezed = backend.unsqueeze(black_box(&vector), 0);
            black_box(unsqueezed)
        })
    });
    
    let matrix_1d = backend.create_from_slice(&data[..1000], &[1, 1000]);
    group.bench_function("squeeze", |b| {
        b.iter(|| {
            let squeezed = backend.squeeze(black_box(&matrix_1d), Some(0));
            black_box(squeezed)
        })
    });
    
    group.finish();
}

fn bench_linear_algebra(c: &mut Criterion) {
    let mut group = c.benchmark_group("linear_algebra");
    
    let backend = NativeBackend::<f64>::new();
    
    for size in [10, 50, 100].iter() {
        let data_a: Vec<f64> = (0..(size * size)).map(|i| i as f64).collect();
        let data_b: Vec<f64> = (0..(size * size)).map(|i| (i + 1) as f64).collect();
        
        let matrix_a = backend.create_from_slice(&data_a, &[*size, *size]);
        let matrix_b = backend.create_from_slice(&data_b, &[*size, *size]);
        
        group.bench_with_input(
            BenchmarkId::new("matmul", size),
            size,
            |b, _| {
                b.iter(|| {
                    let result = backend.matmul(black_box(&matrix_a), black_box(&matrix_b));
                    black_box(result)
                })
            },
        );
    }
    
    group.finish();
}

fn bench_comparison_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("comparison_operations");
    
    let backend = NativeBackend::<f64>::new();
    
    let data_a: Vec<f64> = (0..10000).map(|i| i as f64).collect();
    let data_b: Vec<f64> = (0..10000).map(|i| (i + 500) as f64).collect();
    
    let tensor_a = backend.create_from_slice(&data_a, &[10000]);
    let tensor_b = backend.create_from_slice(&data_b, &[10000]);
    
    group.bench_function("tensor_gt", |b| {
        b.iter(|| {
            let result = backend.gt(black_box(&tensor_a), black_box(&tensor_b));
            black_box(result)
        })
    });
    
    group.bench_function("tensor_lt", |b| {
        b.iter(|| {
            let result = backend.lt(black_box(&tensor_a), black_box(&tensor_b));
            black_box(result)
        })
    });
    
    group.bench_function("tensor_eq", |b| {
        b.iter(|| {
            let result = backend.eq(black_box(&tensor_a), black_box(&tensor_a));
            black_box(result)
        })
    });
    
    group.finish();
}

fn bench_complex_distributions(c: &mut Criterion) {
    let mut group = c.benchmark_group("complex_distributions");
    
    let backend = NativeBackend::<f64>::new();
    let mut rng = thread_rng();
    
    // Batch sampling
    for n in [100, 1000, 10000].iter() {
        let normal_dist = normal(&backend, 0.0, 1.0);
        
        group.bench_with_input(
            BenchmarkId::new("normal_batch_sample", n),
            n,
            |b, &n| {
                b.iter(|| {
                    let samples = normal_dist.sample_n(black_box(&mut rng), black_box(n));
                    black_box(samples)
                })
            },
        );
    }
    
    group.finish();
}

fn bench_memory_efficiency(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_efficiency");
    
    let backend = NativeBackend::<f64>::new();
    
    group.bench_function("repeated_scalar_creation", |b| {
        b.iter(|| {
            for i in 0..1000 {
                let scalar = backend.scalar(i as f64);
                black_box(scalar);
            }
        })
    });
    
    group.bench_function("repeated_tensor_creation", |b| {
        b.iter(|| {
            for i in 0..100 {
                let data = vec![i as f64; 100];
                let tensor = backend.create_from_slice(&data, &[10, 10]);
                black_box(tensor);
            }
        })
    });
    
    group.bench_function("tensor_operations_chain", |b| {
        let initial = backend.create_from_slice(&(0..1000).map(|i| i as f64).collect::<Vec<_>>(), &[1000]);
        
        b.iter(|| {
            let mut current = initial.clone();
            for _ in 0..10 {
                current = backend.add(&current, &backend.scalar(1.0));
                current = backend.mul(&current, &backend.scalar(0.99));
                current = backend.sqrt(&current);
            }
            black_box(current)
        })
    });
    
    group.finish();
}

#[cfg(feature = "burn-backend")]
fn bench_backend_comparison(c: &mut Criterion) {
    use aleator_core::backend::BurnBackend;
    use burn::backend::NdArray as BurnNdArray;
    
    let mut group = c.benchmark_group("backend_comparison");
    
    let native_backend = NativeBackend::<f64>::new();
    let burn_backend = BurnBackend::<BurnNdArray>::new();
    
    let data: Vec<f64> = (0..10000).map(|i| i as f64).collect();
    
    // Native backend operations
    group.bench_function("native_tensor_sum", |b| {
        let tensor = native_backend.create_from_slice(&data, &[10000]);
        b.iter(|| {
            let result = native_backend.sum(black_box(&tensor), None);
            black_box(result)
        })
    });
    
    // Burn backend operations
    group.bench_function("burn_tensor_sum", |b| {
        let tensor = burn_backend.create_from_slice(&data, &[10000]);
        b.iter(|| {
            let result = burn_backend.sum(black_box(&tensor), None);
            black_box(result)
        })
    });
    
    // Distribution operations
    let mut rng = thread_rng();
    
    group.bench_function("native_normal_sampling", |b| {
        let dist = normal(&native_backend, 0.0, 1.0);
        b.iter(|| {
            let sample = dist.sample(black_box(&mut rng));
            black_box(sample)
        })
    });
    
    group.bench_function("burn_normal_sampling", |b| {
        let dist = normal(&burn_backend, 0.0, 1.0);
        b.iter(|| {
            let sample = dist.sample(black_box(&mut rng));
            black_box(sample)
        })
    });
    
    group.finish();
}

criterion_group!(
    benches,
    bench_scalar_operations,
    bench_tensor_operations,
    bench_distribution_sampling,
    bench_distribution_log_prob,
    bench_broadcasting,
    bench_shape_operations,
    bench_linear_algebra,
    bench_comparison_operations,
    bench_complex_distributions,
    bench_memory_efficiency,
);

#[cfg(feature = "burn-backend")]
criterion_group!(burn_benches, bench_backend_comparison);

#[cfg(feature = "burn-backend")]
criterion_main!(benches, burn_benches);

#[cfg(not(feature = "burn-backend"))]
criterion_main!(benches);