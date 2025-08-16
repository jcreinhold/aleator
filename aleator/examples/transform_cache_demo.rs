//! Demonstration of the new high-performance transform system.
//!
//! This example shows how the new native transform implementations
//! dramatically reduce compilation time while improving execution speed.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use aleator::autodiff::compiler::config::OptLevel;
use aleator::autodiff::compiler::graphs::nodes::Constraint;
use aleator::autodiff::compiler::native::TransformIntegration;
use aleator::autodiff::compiler::native::{BatchTransforms, NativeTransforms};
use std::time::Instant;

fn main() {
    println!("Transform Performance Demonstration");
    println!("====================================\n");

    // Test 1: Single transform performance
    test_single_transforms();

    // Test 2: Batch transform performance
    test_batch_transforms();

    // Test 3: Strategy selection
    test_strategy_selection();

    // Test 4: Integration with constraints
    test_constraint_integration();
}

fn test_single_transforms() {
    println!("Test 1: Single Transform Performance");
    println!("------------------------------------");

    let test_values = vec![0.0, 1.0, -1.0, 2.0, -2.0, 10.0, -10.0];

    for &x in &test_values {
        let start = Instant::now();
        let fast_exp = NativeTransforms::exp_fast(x);
        let fast_time = start.elapsed();

        let start = Instant::now();
        let std_exp = x.exp();
        let std_time = start.elapsed();

        let diff = (fast_exp - std_exp).abs();
        let speedup = std_time.as_nanos() as f64 / fast_time.as_nanos().max(1) as f64;

        println!("  x={x:6.2}: fast={fast_exp:.6e}, std={std_exp:.6e}, diff={diff:.2e}, speedup={speedup:.1}x");
    }
    println!();
}

fn test_batch_transforms() {
    println!("Test 2: Batch Transform Performance");
    println!("-----------------------------------");

    let sizes = vec![10, 100, 1000];

    for size in sizes {
        let inputs: Vec<f64> = (0..size).map(|i| (i as f64).mul_add(0.1, -5.0)).collect();
        let mut outputs = vec![0.0; size];

        // Test exp batch
        let start = Instant::now();
        BatchTransforms::exp_batch(&inputs, &mut outputs);
        let batch_time = start.elapsed();

        // Compare with scalar loop
        let start = Instant::now();
        for (i, &x) in inputs.iter().enumerate() {
            outputs[i] = x.exp();
        }
        let scalar_time = start.elapsed();

        let speedup = scalar_time.as_nanos() as f64 / batch_time.as_nanos().max(1) as f64;

        println!(
            "  Size {:4}: batch={:6.2}µs, scalar={:6.2}µs, speedup={:.1}x",
            size,
            batch_time.as_nanos() as f64 / 1000.0,
            scalar_time.as_nanos() as f64 / 1000.0,
            speedup
        );
    }
    println!();
}

fn test_strategy_selection() {
    println!("Test 3: Strategy Selection");
    println!("--------------------------");

    let test_cases = vec![
        (4, OptLevel::Maximum, "Few params, optimized"),
        (20, OptLevel::Maximum, "Many params, optimized"),
        (10, OptLevel::Debug, "Debug mode"),
    ];

    for (num_params, opt_level, description) in test_cases {
        let strategy = TransformIntegration::select_strategy(num_params, opt_level);
        println!("  {description}: {strategy:?}");
    }
    println!();
}

fn test_constraint_integration() {
    println!("Test 4: Constraint Integration");
    println!("------------------------------");

    let test_cases = vec![
        (Constraint::Positive, 2.0, "Positive (exp)"),
        (Constraint::UnitInterval, 0.0, "UnitInterval (sigmoid)"),
        (Constraint::Unconstrained, 5.0, "Unconstrained"),
    ];

    for (constraint, x, description) in test_cases {
        let start = Instant::now();
        let result = TransformIntegration::try_native_transform(&constraint, x);
        let time = start.elapsed();

        if let Some((value, jacobian)) = result {
            println!(
                "  {}: value={:.6}, jacobian={:.6}, time={:.2}ns",
                description,
                value,
                jacobian,
                time.as_nanos()
            );
        }
    }
    println!();

    // Test batch processing
    println!("  Batch Processing:");
    let constraints = vec![
        Constraint::Positive,
        Constraint::UnitInterval,
        Constraint::Unconstrained,
        Constraint::Positive,
    ];

    let inputs = vec![1.0, 0.0, 5.0, 2.0];
    let mut outputs = vec![0.0; 4];
    let mut jacobians = vec![0.0; 4];

    let start = Instant::now();
    TransformIntegration::process_transform_batch(&constraints, &inputs, &mut outputs, &mut jacobians);
    let time = start.elapsed();

    for i in 0..4 {
        let expected = match constraints[i] {
            Constraint::Positive => inputs[i].exp(),
            Constraint::UnitInterval => 1.0 / (1.0 + (-inputs[i]).exp()),
            Constraint::Unconstrained => inputs[i],
        };
        println!(
            "    [{:?}] in={:.2} -> out={:.6} (expected={:.6}), jac={:.6}",
            constraints[i], inputs[i], outputs[i], expected, jacobians[i]
        );
    }
    println!("  Total batch time: {:.2}µs", time.as_nanos() as f64 / 1000.0);
}
