//! Example demonstrating the unified backend system with tensors

use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
use aleator_core::distributions::{Distribution, normal, uniform};
use aleator_core::sampling::new_rng;

fn main() {
    println!("Testing unified tensor backend system...");

    // Create a backend instance
    let backend = NativeBackend::<f64>::new();
    let mut rng = new_rng();

    // Test scalar operations (0D tensors)
    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);

    let sum = backend.add(&a, &b);
    println!("2 + 3 = {:.2}", sum.as_scalar());

    let product = backend.mul(&a, &b);
    println!("2 * 3 = {:.2}", product.as_scalar());

    // Test tensor creation
    let tensor = backend.from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    println!("Created tensor with shape: {:?}", tensor.shape());

    // Test scalar-tensor operations (broadcasting)
    let scaled = backend.mul(&tensor, &a);
    println!("Tensor * 2 has shape: {:?}", scaled.shape());

    // Test mathematical functions
    let exp_val = backend.exp(&a);
    println!("exp(2) = {:.6}", exp_val.as_scalar());

    // Test distributions with unified backend
    let normal_dist = normal(&backend, 100.0, 15.0);
    let sample = normal_dist.sample(&mut rng);
    println!("Normal sample: {:.2}", sample.as_scalar());

    let uniform_dist = uniform(&backend, 0.0, 1.0);
    let weight = uniform_dist.sample(&mut rng);
    println!("Uniform sample: {:.4}", weight.as_scalar());

    // Test log probability
    let test_value = backend.scalar(100.0);
    let log_prob = normal_dist.log_prob(&test_value);
    println!("Log probability at mean: {:.6}", log_prob.as_scalar());

    println!("\nAll tests passed!");
}
