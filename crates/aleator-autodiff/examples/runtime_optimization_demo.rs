//! Demonstration of runtime re-optimization capabilities.
//!
//! This example shows how to use the new runtime optimization features
//! to adaptively improve performance based on execution patterns.

#![allow(clippy::arithmetic_side_effects)] // Safe arithmetic in controlled loops
#![allow(clippy::expect_used)] // Example code with known valid inputs
#![allow(clippy::cast_precision_loss)] // Safe casts in example code

use aleator_autodiff::{CompilerConfig, GradientComputer, GradientContext};
use aleator_model::{ContextError, Program};
use std::time::Instant;

/// A model with many observations that benefits from batch optimization.
struct HierarchicalModel {
    num_groups: usize,
    observations_per_group: usize,
}

impl Program<GradientContext> for HierarchicalModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        use aleator_autodiff::{gamma, normal};

        // Global parameters
        let global_mean = ctx.sample("global_mean", &normal(0.0, 1.0))?;
        let global_variance = ctx.sample("global_variance", &gamma(1.0, 1.0))?;

        // Group-level parameters and observations
        for group in 0..self.num_groups {
            let group_mean = ctx.sample(format!("group_mean_{group}"), &normal(global_mean, global_variance))?;

            // Many observations within each group
            for obs in 0..self.observations_per_group {
                ctx.observe(format!("obs_{group}_{obs}"), &normal(group_mean, 1.0), 0.0)?;
            }
        }

        Ok(0.0)
    }
}

fn main() {
    println!("=== Runtime Optimization Demo ===\n");

    // Create a hierarchical model with many repeated operations
    let model = HierarchicalModel {
        num_groups: 10,
        observations_per_group: 20,
    };

    println!("Model structure:");
    println!("  - {} groups", model.num_groups);
    println!("  - {} observations per group", model.observations_per_group);
    println!(
        "  - {} total observations",
        model.num_groups * model.observations_per_group
    );
    println!("  - {} parameters total\n", 2 + model.num_groups);

    // Create gradient computer with basic configuration
    let config = CompilerConfig::fast();
    let mut computer =
        GradientComputer::new(&model, 2 + model.num_groups, config).expect("Failed to create gradient computer");

    // Parameters: [global_mean, global_variance, group_mean_0, ..., group_mean_9]
    let params: Vec<f64> = vec![0.0; 2 + model.num_groups];

    // Benchmark initial performance
    println!("Initial performance:");
    let start = Instant::now();
    let warmup_iterations = 100;
    for _ in 0..warmup_iterations {
        computer.compute(&params).expect("Failed to compute");
    }
    let warmup_time = start.elapsed();
    println!(
        "  Warmup: {} iterations in {:.2}ms",
        warmup_iterations,
        warmup_time.as_millis()
    );

    let start = Instant::now();
    let iterations = 1000;
    for _ in 0..iterations {
        let result = computer.compute(&params).expect("Failed to compute");
        // Use the result to prevent optimization
        std::hint::black_box(result);
    }
    let initial_time = start.elapsed();
    let initial_per_iter = initial_time.as_secs_f64() / f64::from(iterations);
    println!("  Performance: {:.3}ms per iteration\n", initial_per_iter * 1000.0);

    // Analyze optimization opportunities
    println!("Analyzing optimization opportunities...");
    let suggestions = computer.suggest_optimizations();
    println!("  Forward mode recommended: {}", suggestions.use_forward_mode);
    println!(
        "  Batch operations recommended: {}",
        suggestions.enable_batch_operations
    );
    println!("  Reason: {}\n", suggestions.reason);

    // Apply runtime re-optimization
    println!("Applying runtime re-optimization...");
    let report = computer.reoptimize().expect("Failed to reoptimize");
    println!("  Optimizations applied: {}", report.optimizations_applied);
    println!("  Batch operations enabled: {}", report.batch_operations_enabled);
    println!("  Message: {}\n", report.message);

    // Benchmark optimized performance
    println!("Optimized performance:");
    let start = Instant::now();
    for _ in 0..iterations {
        let result = computer.compute(&params).expect("Failed to compute");
        std::hint::black_box(result);
    }
    let optimized_time = start.elapsed();
    let optimized_per_iter = optimized_time.as_secs_f64() / f64::from(iterations);
    println!("  Performance: {:.3}ms per iteration", optimized_per_iter * 1000.0);

    // Calculate improvement
    let speedup = initial_per_iter / optimized_per_iter;
    let improvement = ((1.0 - optimized_per_iter / initial_per_iter) * 100.0).max(0.0);
    println!("\nResults:");
    println!("  Speedup: {speedup:.2}x");
    println!("  Improvement: {improvement:.1}%");

    // Demonstrate that results are still correct
    println!("\nVerifying correctness:");
    let result = computer.compute(&params).expect("Failed to compute");
    println!("  Log probability: {:.6}", result.log_prob);
    println!("  Gradient dimensions: {}", result.gradients.len());
    println!(
        "  All gradients finite: {}",
        result.gradients.iter().all(|g| g.is_finite())
    );
}
