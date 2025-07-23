//! Demonstration of scalar operation performance with optimized tensor implementation
//!
//! This example shows the performance characteristics of scalar operations
//! in the native backend, which uses an enum-based tensor representation
//! to avoid heap allocation for scalar values.

#![allow(clippy::uninlined_format_args)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_lossless)]

use aleator_core::backend::{ComputeBackend, TensorOps, native::NativeBackend};
use std::time::Instant;

fn main() {
    println!("Scalar Operation Performance Demonstration");
    println!("=========================================\n");
    println!("The NativeBackend now uses an optimized tensor representation");
    println!("that avoids heap allocation for scalar operations.\n");

    // Warm up
    let warmup_iterations = 1000;
    let benchmark_iterations = 100_000;

    // Test 1: Simple scalar addition
    println!("Test 1: Scalar Addition (x + y)");
    benchmark_scalar_addition(warmup_iterations, benchmark_iterations);

    // Test 2: Complex expression (typical in log prob calculation)
    println!("\nTest 2: Log Probability Expression ((x - mean)² / (2 * std²))");
    benchmark_log_prob_expression(warmup_iterations, benchmark_iterations);

    // Test 3: Sequential operations (simulating MCMC)
    println!("\nTest 3: Sequential Operations (accumulating sum)");
    benchmark_sequential_ops(warmup_iterations, 10_000);

    // Test 4: Memory allocation stress
    println!("\nTest 4: Allocation Stress (1000 temporary scalars)");
    benchmark_allocation_stress(100, 1000);

    // Test 5: Mixed scalar and tensor operations
    println!("\nTest 5: Mixed Operations (scalar * tensor)");
    benchmark_mixed_operations(warmup_iterations, benchmark_iterations);
}

fn benchmark_scalar_addition(warmup: usize, iterations: usize) {
    let backend = NativeBackend::<f64>::new();

    // Warmup
    for _ in 0..warmup {
        let x = backend.scalar(2.0);
        let y = backend.scalar(3.0);
        let _ = backend.add(&x, &y);
    }

    // Timing with optimized backend
    let start = Instant::now();
    for i in 0..iterations {
        let x = backend.scalar(i as f64);
        let y = backend.scalar((i + 1) as f64);
        let z = backend.add(&x, &y);
        std::hint::black_box(z.as_scalar());
    }
    let elapsed = start.elapsed();

    println!("  Time for {} iterations: {:?}", iterations, elapsed);
    println!("  Average time per operation: {:?}", elapsed / iterations as u32);
    println!(
        "  Operations per second: {:.0}",
        iterations as f64 / elapsed.as_secs_f64()
    );
}

fn benchmark_log_prob_expression(warmup: usize, iterations: usize) {
    let backend = NativeBackend::<f64>::new();

    // Warmup
    for _ in 0..warmup {
        let x = backend.scalar(1.5);
        let mean = backend.scalar(0.0);
        let std = backend.scalar(1.0);
        let diff = backend.sub(&x, &mean);
        let std_sq = backend.mul(&std, &std);
        let two = backend.scalar(2.0);
        let two_std_sq = backend.mul(&two, &std_sq);
        let diff_sq = backend.mul(&diff, &diff);
        let _ = backend.div(&diff_sq, &two_std_sq);
    }

    // Timing
    let start = Instant::now();
    for i in 0..iterations {
        let x = backend.scalar((i as f64) * 0.01);
        let mean = backend.scalar(0.0);
        let std = backend.scalar(1.0);

        // Compute (x - mean)^2 / (2 * std^2)
        let diff = backend.sub(&x, &mean);
        let std_sq = backend.mul(&std, &std);
        let two = backend.scalar(2.0);
        let two_std_sq = backend.mul(&two, &std_sq);
        let diff_sq = backend.mul(&diff, &diff);
        let result = backend.div(&diff_sq, &two_std_sq);

        std::hint::black_box(result.as_scalar());
    }
    let elapsed = start.elapsed();

    println!("  Time for {} iterations: {:?}", iterations, elapsed);
    println!("  Average time per expression: {:?}", elapsed / iterations as u32);
    println!(
        "  Expressions per second: {:.0}",
        iterations as f64 / elapsed.as_secs_f64()
    );
}

fn benchmark_sequential_ops(warmup: usize, iterations: usize) {
    let backend = NativeBackend::<f64>::new();

    // Warmup
    for _ in 0..warmup {
        let mut sum = backend.scalar(0.0);
        for i in 0..10 {
            let value = backend.scalar(i as f64);
            sum = backend.add(&sum, &value);
        }
        std::hint::black_box(sum.as_scalar());
    }

    // Timing
    let start = Instant::now();
    let mut sum = backend.scalar(0.0);
    for i in 0..iterations {
        let value = backend.scalar(i as f64);
        sum = backend.add(&sum, &value);
    }
    let elapsed = start.elapsed();
    let final_sum = sum.as_scalar();

    println!("  Time for {} accumulations: {:?}", iterations, elapsed);
    println!("  Average time per operation: {:?}", elapsed / iterations as u32);
    println!(
        "  Operations per second: {:.0}",
        iterations as f64 / elapsed.as_secs_f64()
    );
    println!("  Final sum: {}", final_sum);
}

fn benchmark_allocation_stress(warmup: usize, scalar_count: usize) {
    let backend = NativeBackend::<f64>::new();

    // Warmup
    for _ in 0..warmup {
        let mut results = Vec::with_capacity(100);
        for i in 0..100 {
            let x = backend.scalar(i as f64);
            let y = backend.scalar((i + 1) as f64);
            let z = backend.add(&x, &y);
            results.push(z.as_scalar());
        }
        std::hint::black_box(results);
    }

    // Timing
    let iterations = 1000;
    let start = Instant::now();
    for _ in 0..iterations {
        let mut results = Vec::with_capacity(scalar_count);
        for i in 0..scalar_count {
            let x = backend.scalar(i as f64);
            let y = backend.scalar((i + 1) as f64);
            let z = backend.add(&x, &y);
            results.push(z.as_scalar());
        }
        std::hint::black_box(results);
    }
    let elapsed = start.elapsed();

    println!(
        "  Time for {} iterations of {} scalars: {:?}",
        iterations, scalar_count, elapsed
    );
    println!("  Average time per iteration: {:?}", elapsed / iterations as u32);
    println!("  Total scalar operations: {}", iterations * scalar_count * 3); // create x, y, and add
}

fn benchmark_mixed_operations(warmup: usize, iterations: usize) {
    let backend = NativeBackend::<f64>::new();
    let tensor = backend.from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);

    // Warmup
    for _ in 0..warmup {
        let scalar = backend.scalar(2.5);
        let result = backend.mul(&scalar, &tensor);
        std::hint::black_box(result.to_vec());
    }

    // Timing
    let start = Instant::now();
    for i in 0..iterations {
        let scalar = backend.scalar((i as f64) * 0.01);
        let result = backend.mul(&scalar, &tensor);
        std::hint::black_box(result.to_vec());
    }
    let elapsed = start.elapsed();

    println!("  Time for {} scalar-tensor multiplications: {:?}", iterations, elapsed);
    println!("  Average time per operation: {:?}", elapsed / iterations as u32);
    println!(
        "  Operations per second: {:.0}",
        iterations as f64 / elapsed.as_secs_f64()
    );
}
