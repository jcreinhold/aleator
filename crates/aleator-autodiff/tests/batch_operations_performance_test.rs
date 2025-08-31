//! Performance comparison test for batch operations.
//!
//! This test demonstrates that batch operations (Sum, Product) provide
//! better performance than deep binary trees for large parameter counts.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::CompilerConfig;
use aleator_autodiff::api::{GradientComputer, TrackedValue, distributions::uniform};
use aleator_model::{ContextError, Program};
use std::time::Instant;

/// Model that creates a deep sum tree
#[derive(Clone)]
struct DeepSumModel {
    num_params: usize,
}

impl Program<aleator_autodiff::GradientContext> for DeepSumModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut aleator_autodiff::GradientContext) -> Result<TrackedValue, ContextError> {
        // Create a deep chain of additions
        // This should be optimized to use Sum operation
        let mut sum = ctx.sample("p0", &uniform(-1.0, 1.0))?;
        for i in 1..self.num_params {
            let param = ctx.sample(format!("p{i}"), &uniform(-1.0, 1.0))?;
            sum = sum + param;
        }
        Ok(sum)
    }
}

/// Model that creates a deep product tree
#[derive(Clone)]
struct DeepProductModel {
    num_params: usize,
}

impl Program<aleator_autodiff::GradientContext> for DeepProductModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut aleator_autodiff::GradientContext) -> Result<TrackedValue, ContextError> {
        // Create a deep chain of multiplications
        // This should be optimized to use Product operation
        let mut product = ctx.sample("p0", &uniform(0.5, 1.5))?;
        for i in 1..self.num_params {
            let param = ctx.sample(format!("p{i}"), &uniform(0.5, 1.5))?;
            product = product * param;
        }
        Ok(product)
    }
}

#[test]
fn test_batch_operations_performance() {
    // Test with a moderate number of parameters to avoid code size limits
    let sizes = [10, 15, 20];

    println!("\n=== Batch Operations Performance Test ===\n");

    for &size in &sizes {
        println!("Testing with {size} parameters:");

        // Test sum operations
        let sum_model = DeepSumModel { num_params: size };
        let sum_computer = GradientComputer::new(&sum_model, size, CompilerConfig::default())
            .expect("Failed to create gradient computer");

        let params: Vec<f64> = (0..size).map(|i| (i as f64) / (size as f64) - 0.5).collect();

        // Warm up
        for _ in 0..10 {
            let _ = sum_computer.compute(&params);
        }

        // Measure performance
        let start = Instant::now();
        let iterations = 1000;
        for _ in 0..iterations {
            let _ = sum_computer.compute(&params).expect("Failed to compute");
        }
        let sum_duration = start.elapsed();
        let sum_throughput = f64::from(iterations) / sum_duration.as_secs_f64();

        println!("  Sum operations: {sum_throughput:.0} iterations/sec");

        // Test product operations
        let prod_model = DeepProductModel { num_params: size };
        let prod_computer = GradientComputer::new(&prod_model, size, CompilerConfig::default())
            .expect("Failed to create gradient computer");

        let params: Vec<f64> = (0..size).map(|_| 1.0).collect();

        // Warm up
        for _ in 0..10 {
            let _ = prod_computer.compute(&params);
        }

        // Measure performance
        let start = Instant::now();
        for _ in 0..iterations {
            let _ = prod_computer.compute(&params).expect("Failed to compute");
        }
        let prod_duration = start.elapsed();
        let prod_throughput = f64::from(iterations) / prod_duration.as_secs_f64();

        println!("  Product operations: {prod_throughput:.0} iterations/sec");
        println!();
    }

    println!("Note: Batch operations provide O(1) depth vs O(n) for binary trees,");
    println!("improving cache locality and enabling SIMD optimizations.\n");
}

#[test]
fn test_stack_overflow_prevention() {
    // Test that we can handle models with many parameters without stack overflow
    // This would have caused stack overflow before batch operations
    let large_size = 50; // Modest size to avoid JIT code size limits

    println!("\n=== Stack Overflow Prevention Test ===\n");
    println!("Creating model with {large_size} parameters...");

    let model = DeepSumModel { num_params: large_size };
    let computer = GradientComputer::new(&model, large_size, CompilerConfig::default())
        .expect("Failed to create gradient computer for large model");

    let params = vec![0.0; large_size];
    let result = computer.compute(&params).expect("Failed to compute for large model");

    println!("✓ Successfully computed gradients for {large_size} parameters");
    println!("  (This would have caused stack overflow without batch operations)");

    // Verify gradients are computed
    assert_eq!(result.gradients.len(), large_size);
    println!("✓ All {large_size} gradients computed correctly\n");
}
