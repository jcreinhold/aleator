//! Showcase of the unified tensor backend architecture
//!
//! This example demonstrates the key features and benefits of the
//! unified tensor-only backend system.

use aleator_core::prelude::*;
use rand::thread_rng;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("🎯 Aleator Unified Tensor Backend Showcase");
    println!("==========================================");

    let backend = NativeBackend::<f64>::new();
    let mut rng = thread_rng();

    // 1. Scalar Operations (0D tensors)
    println!("\n1. Scalar Operations (0D Tensors)");
    println!("---------------------------------");

    let x = backend.scalar(2.0);
    let y = backend.scalar(3.0);

    println!("x = {} (shape: {:?})", x.as_scalar(), x.shape());
    println!("y = {} (shape: {:?})", y.as_scalar(), y.shape());

    let sum = backend.add(&x, &y);
    let product = backend.mul(&x, &y);
    let power = backend.pow(&x, &y);

    println!("x + y = {}", sum.as_scalar());
    println!("x * y = {}", product.as_scalar());
    println!("x^y = {}", power.as_scalar());

    // 2. Natural Broadcasting
    println!("\n2. Natural Broadcasting");
    println!("----------------------");

    let scalar = backend.scalar(10.0);
    let vector = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let matrix = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);

    println!("Scalar: {} (shape: {:?})", scalar.as_scalar(), scalar.shape());
    println!("Vector: {:?} (shape: {:?})", vector.to_vec(), vector.shape());
    println!("Matrix: {:?} (shape: {:?})", matrix.to_vec(), matrix.shape());

    // Broadcasting operations
    let scalar_plus_vector = backend.add(&scalar, &vector);
    let scalar_times_matrix = backend.mul(&scalar, &matrix);

    println!("Scalar + Vector = {:?}", scalar_plus_vector.to_vec());
    println!("Scalar * Matrix = {:?}", scalar_times_matrix.to_vec());

    // 3. Unified Distribution API
    println!("\n3. Unified Distribution API");
    println!("---------------------------");

    // Scalar distributions (traditional use)
    let standard_normal = normal(&backend, 0.0, 1.0);
    let sample = standard_normal.sample(&mut rng);
    let log_prob = standard_normal.log_prob(&sample);

    println!("Standard Normal sample: {}", sample.as_scalar());
    println!("Log probability: {}", log_prob.as_scalar());

    // Multiple distributions working together
    let distributions = vec![
        (
            "Normal(0,1)",
            Box::new(normal(&backend, 0.0, 1.0)) as Box<dyn Distribution<_>>,
        ),
        ("Beta(2,3)", Box::new(beta(&backend, 2.0, 3.0))),
        ("Gamma(2,1)", Box::new(gamma(&backend, 2.0, 1.0))),
        ("Uniform(0,1)", Box::new(uniform(&backend, 0.0, 1.0))),
    ];

    println!("\nSampling from multiple distributions:");
    for (name, dist) in &distributions {
        let sample = dist.sample(&mut rng);
        let test_value = backend.scalar(sample.as_scalar());
        let log_prob = dist.log_prob(&test_value);
        println!(
            "{}: sample={:.4}, log_prob={:.4}",
            name,
            sample.as_scalar(),
            log_prob.as_scalar()
        );
    }

    // 4. Mathematical Functions on Tensors
    println!("\n4. Mathematical Functions on Tensors");
    println!("------------------------------------");

    let data = backend.create_from_slice(&[0.0, 1.0, 2.0, 3.0], &[4]);
    let exp_data = backend.exp(&data);
    let log_data = backend.log(&backend.add(&data, &backend.scalar(1.0))); // log(x+1)
    let sqrt_data = backend.sqrt(&backend.abs(&data));

    println!("Original: {:?}", data.to_vec());
    println!(
        "Exponential: {:?}",
        exp_data
            .to_vec()
            .iter()
            .map(|x| format!("{:.2}", x))
            .collect::<Vec<_>>()
    );
    println!(
        "Log(x+1): {:?}",
        log_data
            .to_vec()
            .iter()
            .map(|x| format!("{:.2}", x))
            .collect::<Vec<_>>()
    );
    println!(
        "Sqrt(|x|): {:?}",
        sqrt_data
            .to_vec()
            .iter()
            .map(|x| format!("{:.2}", x))
            .collect::<Vec<_>>()
    );

    // 5. Reduction Operations
    println!("\n5. Reduction Operations");
    println!("----------------------");

    let big_matrix = backend.create_from_slice(&(0..20).map(|i| i as f64).collect::<Vec<_>>(), &[4, 5]);

    let total_sum = backend.sum(&big_matrix, None);
    let mean_value = backend.mean(&big_matrix, None);
    let max_value = backend.max(&big_matrix, None);
    let min_value = backend.min(&big_matrix, None);

    println!("Matrix shape: {:?}", big_matrix.shape());
    println!("Total sum: {}", total_sum.as_scalar());
    println!("Mean: {}", mean_value.as_scalar());
    println!("Max: {}", max_value.as_scalar());
    println!("Min: {}", min_value.as_scalar());

    // 6. Shape Operations
    println!("\n6. Shape Operations");
    println!("------------------");

    let original = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    println!("Original shape: {:?}", original.shape());

    let reshaped = backend.reshape(&original, &[3, 2]);
    println!("Reshaped to [3,2]: {:?}", reshaped.shape());

    let flattened = backend.reshape(&original, &[6]);
    println!("Flattened: {:?} (shape: {:?})", flattened.to_vec(), flattened.shape());

    let back_to_scalar = backend.reshape(&backend.create_from_slice(&[42.0], &[1]), &[]);
    println!(
        "Reshaped to scalar: {} (shape: {:?})",
        back_to_scalar.as_scalar(),
        back_to_scalar.shape()
    );

    // 7. Linear Algebra
    println!("\n7. Linear Algebra");
    println!("-----------------");

    let a = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let b = backend.create_from_slice(&[5.0, 6.0, 7.0, 8.0], &[2, 2]);

    let product = backend.matmul(&a, &b);
    let transpose_a = backend.transpose(&a);

    println!("Matrix A: {:?}", a.to_vec());
    println!("Matrix B: {:?}", b.to_vec());
    println!("A * B: {:?}", product.to_vec());
    println!("A^T: {:?}", transpose_a.to_vec());

    // 8. Complex Distribution Operations
    println!("\n8. Complex Distribution Operations");
    println!("----------------------------------");

    // Demonstrate hierarchical modeling potential
    let mu_prior = normal(&backend, 0.0, 10.0);
    let sigma_prior = gamma(&backend, 1.0, 1.0);

    let mu_sample = mu_prior.sample(&mut rng);
    let sigma_sample = sigma_prior.sample(&mut rng);

    println!("Hierarchical prior samples:");
    println!("μ ~ Normal(0, 10): {:.3}", mu_sample.as_scalar());
    println!("σ ~ Gamma(1, 1): {:.3}", sigma_sample.as_scalar());

    // Use sampled hyperparameters for data distribution
    let data_dist = normal(&backend, mu_sample.as_scalar(), sigma_sample.as_scalar());
    let data_samples: Vec<f64> = (0..5).map(|_| data_dist.sample(&mut rng).as_scalar()).collect();

    println!(
        "Data samples from Normal({:.3}, {:.3}): {:?}",
        mu_sample.as_scalar(),
        sigma_sample.as_scalar(),
        data_samples.iter().map(|x| format!("{:.2}", x)).collect::<Vec<_>>()
    );

    // Compute joint log probability
    let mut joint_log_prob =
        mu_prior.log_prob(&mu_sample).as_scalar() + sigma_prior.log_prob(&sigma_sample).as_scalar();

    for &data_point in &data_samples {
        let data_tensor = backend.scalar(data_point);
        joint_log_prob += data_dist.log_prob(&data_tensor).as_scalar();
    }

    println!("Joint log probability: {:.3}", joint_log_prob);

    // 9. Performance Demonstration
    println!("\n9. Performance Demonstration");
    println!("----------------------------");

    use std::time::Instant;

    // Scalar operations performance
    let start = Instant::now();
    for _ in 0..10000 {
        let a = backend.scalar(1.0);
        let b = backend.scalar(2.0);
        let _c = backend.add(&a, &b);
    }
    let scalar_time = start.elapsed();

    // Vector operations performance
    let large_vector = backend.create_from_slice(&(0..10000).map(|i| i as f64).collect::<Vec<_>>(), &[10000]);
    let scalar_broadcast = backend.scalar(2.0);

    let start = Instant::now();
    for _ in 0..1000 {
        let _result = backend.add(&large_vector, &scalar_broadcast);
    }
    let vector_time = start.elapsed();

    println!("10k scalar operations: {:.2}ms", scalar_time.as_millis());
    println!("1k vector(10k) + scalar operations: {:.2}ms", vector_time.as_millis());

    // Distribution sampling performance
    let normal_dist = normal(&backend, 0.0, 1.0);

    let start = Instant::now();
    for _ in 0..100000 {
        let _sample = normal_dist.sample(&mut rng);
    }
    let sampling_time = start.elapsed();

    println!(
        "100k normal samples: {:.2}ms ({:.0} samples/sec)",
        sampling_time.as_millis(),
        100000.0 / sampling_time.as_secs_f64()
    );

    // 10. Architecture Benefits Summary
    println!("\n10. Architecture Benefits Summary");
    println!("---------------------------------");

    println!("✓ Single tensor type - no scalar/tensor confusion");
    println!("✓ Natural broadcasting - scalar + vector just works");
    println!("✓ Consistent API - all operations work on tensors");
    println!("✓ Memory efficient - 0D tensors are lightweight scalars");
    println!("✓ Future ready - autodiff will integrate seamlessly");
    println!("✓ Clean abstractions - ComputeBackend trait provides flexibility");
    println!("✓ High performance - native Rust implementation");

    println!("\n✅ All unified backend features demonstrated successfully!");

    Ok(())
}
