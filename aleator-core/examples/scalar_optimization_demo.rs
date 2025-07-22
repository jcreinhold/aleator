//! Demonstration of scalar optimization performance benefits

use aleator_core::backend::{
    ComputeBackend, TensorOps,
    native::{NativeBackend, OptimizedNativeBackend},
};
use std::time::Instant;

fn main() {
    println!("Scalar Optimization Performance Demonstration");
    println!("============================================\n");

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
}

fn benchmark_scalar_addition(warmup: usize, iterations: usize) {
    let native_backend = NativeBackend::<f64>::new();
    let optimized_backend = OptimizedNativeBackend::<f64>::new();

    // Warmup
    for _ in 0..warmup {
        let x = native_backend.scalar(2.0);
        let y = native_backend.scalar(3.0);
        let _ = native_backend.add(&x, &y);
    }

    // NativeBackend timing
    let start = Instant::now();
    for i in 0..iterations {
        let x = native_backend.scalar(i as f64);
        let y = native_backend.scalar((i + 1) as f64);
        let z = native_backend.add(&x, &y);
        let _ = z.as_scalar(); // Force evaluation
    }
    let native_time = start.elapsed();

    // OptimizedNativeBackend timing
    let start = Instant::now();
    for i in 0..iterations {
        let x = optimized_backend.scalar(i as f64);
        let y = optimized_backend.scalar((i + 1) as f64);
        let z = optimized_backend.add(&x, &y);
        let _ = z.as_scalar(); // Force evaluation
    }
    let optimized_time = start.elapsed();

    println!(
        "  NativeBackend:          {:?} ({:.2} ops/sec)",
        native_time,
        iterations as f64 / native_time.as_secs_f64()
    );
    println!(
        "  OptimizedNativeBackend: {:?} ({:.2} ops/sec)",
        optimized_time,
        iterations as f64 / optimized_time.as_secs_f64()
    );
    println!(
        "  Speedup: {:.2}x",
        native_time.as_secs_f64() / optimized_time.as_secs_f64()
    );
}

fn benchmark_log_prob_expression(warmup: usize, iterations: usize) {
    let native_backend = NativeBackend::<f64>::new();
    let optimized_backend = OptimizedNativeBackend::<f64>::new();

    // Warmup
    for _ in 0..warmup {
        let x = native_backend.scalar(1.5);
        let mean = native_backend.scalar(0.0);
        let std = native_backend.scalar(1.0);
        let diff = native_backend.sub(&x, &mean);
        let std_sq = native_backend.mul(&std, &std);
        let two = native_backend.scalar(2.0);
        let two_std_sq = native_backend.mul(&two, &std_sq);
        let diff_sq = native_backend.mul(&diff, &diff);
        let _ = native_backend.div(&diff_sq, &two_std_sq);
    }

    // NativeBackend timing
    let start = Instant::now();
    for i in 0..iterations {
        let x = native_backend.scalar((i as f64).mul_add(0.00001, 1.5));
        let mean = native_backend.scalar(0.0);
        let std = native_backend.scalar(1.0);

        let diff = native_backend.sub(&x, &mean);
        let std_sq = native_backend.mul(&std, &std);
        let two = native_backend.scalar(2.0);
        let two_std_sq = native_backend.mul(&two, &std_sq);
        let diff_sq = native_backend.mul(&diff, &diff);
        let result = native_backend.div(&diff_sq, &two_std_sq);
        let _ = result.as_scalar();
    }
    let native_time = start.elapsed();

    // OptimizedNativeBackend timing
    let start = Instant::now();
    for i in 0..iterations {
        let x = optimized_backend.scalar((i as f64).mul_add(0.00001, 1.5));
        let mean = optimized_backend.scalar(0.0);
        let std = optimized_backend.scalar(1.0);

        let diff = optimized_backend.sub(&x, &mean);
        let std_sq = optimized_backend.mul(&std, &std);
        let two = optimized_backend.scalar(2.0);
        let two_std_sq = optimized_backend.mul(&two, &std_sq);
        let diff_sq = optimized_backend.mul(&diff, &diff);
        let result = optimized_backend.div(&diff_sq, &two_std_sq);
        let _ = result.as_scalar();
    }
    let optimized_time = start.elapsed();

    println!(
        "  NativeBackend:          {:?} ({:.2} ops/sec)",
        native_time,
        iterations as f64 / native_time.as_secs_f64()
    );
    println!(
        "  OptimizedNativeBackend: {:?} ({:.2} ops/sec)",
        optimized_time,
        iterations as f64 / optimized_time.as_secs_f64()
    );
    println!(
        "  Speedup: {:.2}x",
        native_time.as_secs_f64() / optimized_time.as_secs_f64()
    );
}

fn benchmark_sequential_ops(warmup: usize, iterations: usize) {
    let native_backend = NativeBackend::<f64>::new();
    let optimized_backend = OptimizedNativeBackend::<f64>::new();

    // Warmup
    for _ in 0..warmup {
        let mut sum = native_backend.scalar(0.0);
        for i in 0..10 {
            let value = native_backend.scalar(f64::from(i));
            sum = native_backend.add(&sum, &value);
        }
    }

    // NativeBackend timing
    let start = Instant::now();
    let mut sum = native_backend.scalar(0.0);
    for i in 0..iterations {
        let value = native_backend.scalar(i as f64);
        sum = native_backend.add(&sum, &value);
    }
    let _ = sum.as_scalar();
    let native_time = start.elapsed();

    // OptimizedNativeBackend timing
    let start = Instant::now();
    let mut sum = optimized_backend.scalar(0.0);
    for i in 0..iterations {
        let value = optimized_backend.scalar(i as f64);
        sum = optimized_backend.add(&sum, &value);
    }
    let _ = sum.as_scalar();
    let optimized_time = start.elapsed();

    println!(
        "  NativeBackend:          {:?} ({:.2} ops/sec)",
        native_time,
        iterations as f64 / native_time.as_secs_f64()
    );
    println!(
        "  OptimizedNativeBackend: {:?} ({:.2} ops/sec)",
        optimized_time,
        iterations as f64 / optimized_time.as_secs_f64()
    );
    println!(
        "  Speedup: {:.2}x",
        native_time.as_secs_f64() / optimized_time.as_secs_f64()
    );
}

fn benchmark_allocation_stress(warmup: usize, size: usize) {
    let native_backend = NativeBackend::<f64>::new();
    let optimized_backend = OptimizedNativeBackend::<f64>::new();

    // Warmup
    for _ in 0..warmup {
        for i in 0..10 {
            let x = native_backend.scalar(f64::from(i));
            let y = native_backend.scalar(f64::from(i + 1));
            let z = native_backend.add(&x, &y);
            let _ = z.as_scalar();
        }
    }

    let iterations = 1000i32; // Number of times to repeat the allocation test

    // NativeBackend timing
    let start = Instant::now();
    for _ in 0..iterations {
        let mut results = Vec::with_capacity(size);
        for i in 0..size {
            let x = native_backend.scalar(i as f64);
            let y = native_backend.scalar((i + 1) as f64);
            let z = native_backend.add(&x, &y);
            results.push(z.as_scalar());
        }
        let _ = results[size / 2]; // Prevent optimization
    }
    let native_time = start.elapsed();

    // OptimizedNativeBackend timing
    let start = Instant::now();
    for _ in 0..iterations {
        let mut results = Vec::with_capacity(size);
        for i in 0..size {
            let x = optimized_backend.scalar(i as f64);
            let y = optimized_backend.scalar((i + 1) as f64);
            let z = optimized_backend.add(&x, &y);
            results.push(z.as_scalar());
        }
        let _ = results[size / 2]; // Prevent optimization
    }
    let optimized_time = start.elapsed();

    println!(
        "  NativeBackend:          {:?} ({:.2} iters/sec)",
        native_time,
        f64::from(iterations) / native_time.as_secs_f64()
    );
    println!(
        "  OptimizedNativeBackend: {:?} ({:.2} iters/sec)",
        optimized_time,
        f64::from(iterations) / optimized_time.as_secs_f64()
    );
    println!(
        "  Speedup: {:.2}x",
        native_time.as_secs_f64() / optimized_time.as_secs_f64()
    );
}
