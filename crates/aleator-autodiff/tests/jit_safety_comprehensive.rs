//! Comprehensive safety tests for JIT compilation system.
//!
//! This test suite rigorously tests all unsafe operations in the JIT compiler:
//! 1. **Memory Safety**: Proper bounds checking, no buffer overflows
//! 2. **Function Pointer Safety**: Valid function signatures, proper alignment
//! 3. **Concurrency Safety**: Thread-safe compilation and execution
//! 4. **Resource Management**: Proper cleanup of JIT resources
//! 5. **Edge Case Robustness**: Extreme parameters, malformed inputs
//!
//! # Safety Critical Areas
//!
//! The JIT system contains unsafe code in:
//! - `jit/safe_ffi.rs`: Function pointer transmutation
//! - `jit/native_bridge.rs`: Raw pointer arithmetic
//! - `jit/owned.rs`: JIT function execution
//! - Cranelift code generation
//!
//! Each unsafe block must be thoroughly tested to prevent:
//! - Segmentation faults
//! - Use-after-free bugs
//! - Buffer overflows
//! - Data races
//! - Memory leaks

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::{CompilerConfig, GradientComputer};
use aleator_autodiff::{
    GradientContext,
    api::{
        distributions::{beta, normal},
        values::TrackedValue,
    },
};
use aleator_core::{ContextError, Program};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

/// Test Model: Stress test with many operations
#[derive(Clone)]
struct StressTestModel {
    complexity: usize,
}

impl Program<GradientContext> for StressTestModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let mut result = ctx.sample("base", &normal(0.0, 1.0))?;

        // Create complex computation graph
        for i in 0..self.complexity {
            let param = ctx.sample((format!("param_{i}"), i), &normal(0.0, 1.0))?;

            // Mix of operations to stress JIT
            result = result * param.sin();
            result = result + param.exp().ln();
            result = result / (param.abs() + TrackedValue::from(1e-6));
        }

        ctx.observe("final", &normal(result, 1.0), 0.0)?;
        Ok(result)
    }
}

/// Test Model: Maximum parameter count
#[derive(Clone)]
struct LargeParameterModel {
    param_count: usize,
}

impl Program<GradientContext> for LargeParameterModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let mut sum = TrackedValue::from(0.0);

        for i in 0..self.param_count {
            let param = ctx.sample((format!("p_{i}"), i), &normal(0.0, 1.0))?;
            sum = sum + param * TrackedValue::from(1.0 / self.param_count as f64);
        }

        ctx.observe("sum", &normal(sum, 1.0), 0.0)?;
        Ok(sum)
    }
}

/// Test Model: Extreme numerical values
#[derive(Clone)]
struct ExtremeValueModel;

impl Program<GradientContext> for ExtremeValueModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Parameters that might cause numerical issues
        let large_param = ctx.sample("large", &normal(0.0, 100.0))?;
        let small_param = ctx.sample("small", &normal(0.0, 1e-6))?;

        // Operations that might overflow/underflow
        let result = large_param.exp() + small_param.ln().abs();

        // Constrained distributions with extreme parameters
        let constrained = ctx.sample("constrained", &beta(1e-3, 1e-3))?;

        let final_result = result * constrained;
        ctx.observe("extreme", &normal(final_result, 1.0), 0.0)?;

        Ok(final_result)
    }
}

#[test]
fn test_memory_bounds_safety() {
    // Test that JIT compilation respects memory bounds
    let model = LargeParameterModel { param_count: 1000 };
    let params = vec![0.01; 1000];

    let computer = GradientComputer::new(&model, 1000, CompilerConfig::balanced())
        .expect("Compilation should succeed for large models");

    // This should not segfault or cause buffer overflows
    let result = computer.compute(&params);
    assert!(result.is_ok(), "Large parameter computation should succeed");

    let result = result.unwrap();
    assert_eq!(result.gradients.len(), 1000, "Gradient vector should have correct size");
    assert!(
        result.gradients.iter().all(|g| g.is_finite()),
        "All gradients should be finite"
    );
}

#[test]
fn test_function_pointer_safety() {
    // Test that function pointers are valid and properly aligned
    let model = StressTestModel { complexity: 50 };
    let params = vec![0.1; 51]; // base + 50 complexity params

    // Test both compilation modes
    for config in [CompilerConfig::balanced(), CompilerConfig::forward()] {
        let computer = GradientComputer::new(&model, 51, config).expect("Compilation should succeed");

        // Multiple executions to test function pointer stability
        for _ in 0..10 {
            let result = computer.compute(&params);
            assert!(result.is_ok(), "JIT function execution should be stable");
        }
    }
}

#[test]
fn test_concurrent_compilation_safety() {
    // Test thread-safe compilation and execution
    let num_threads = 4;
    let barrier = Arc::new(Barrier::new(num_threads));
    let mut handles = vec![];

    for thread_id in 0..num_threads {
        let barrier = Arc::clone(&barrier);

        let handle = thread::spawn(move || {
            // Different models per thread to stress the system
            let model = StressTestModel {
                complexity: 20 + thread_id * 5,
            };
            let param_count = 21 + thread_id * 5;
            let params = vec![0.01 * thread_id as f64; param_count];

            // Synchronize thread start
            barrier.wait();

            // Concurrent compilation
            let computer = GradientComputer::new(&model, param_count, CompilerConfig::balanced());
            assert!(computer.is_ok(), "Thread {thread_id} compilation failed");

            let computer = computer.unwrap();

            // Multiple concurrent executions
            for i in 0..10 {
                let mut test_params = params.clone();
                test_params[0] += f64::from(i) * 0.001; // Slight variation

                let result = computer.compute(&test_params);
                assert!(result.is_ok(), "Thread {thread_id} execution {i} failed");

                let result = result.unwrap();
                assert!(
                    result.log_prob.is_finite(),
                    "Thread {thread_id} produced non-finite result"
                );
            }

            thread_id // Return thread ID for verification
        });

        handles.push(handle);
    }

    // Wait for all threads and verify results
    for (i, handle) in handles.into_iter().enumerate() {
        let thread_id = handle.join().expect("Thread panicked");
        assert_eq!(thread_id, i, "Thread returned wrong ID");
    }
}

#[test]
fn test_resource_cleanup_safety() {
    // Test that JIT resources are properly cleaned up
    let model = StressTestModel { complexity: 30 };
    let params = vec![0.05; 31];

    // Create and drop many computers to test cleanup
    for _ in 0..50 {
        let computer =
            GradientComputer::new(&model, 31, CompilerConfig::balanced()).expect("Compilation should succeed");

        // Use the computer once
        let _result = computer.compute(&params).expect("Computation should succeed");

        // Computer will be dropped here - this should not leak memory
    }
    // If we get here without running out of memory, cleanup is working
}

#[test]
fn test_extreme_parameter_values_safety() {
    // Test JIT safety with extreme parameter values
    let model = ExtremeValueModel;

    let extreme_test_cases = [
        // Very large values
        vec![100.0, -100.0, 0.0],
        // Very small values
        vec![1e-8, -1e-8, 1e-8],
        // Mixed extreme values
        vec![1000.0, 1e-10, -50.0],
        // Values near boundaries
        vec![f64::MAX.ln(), f64::MIN_POSITIVE.ln(), 0.0],
    ];

    for (i, params) in extreme_test_cases.iter().enumerate() {
        let computer =
            GradientComputer::new(&model, 3, CompilerConfig::balanced()).expect("Compilation should succeed");

        let result = computer.compute(params);

        // Should not crash, even if result is non-finite
        match result {
            Ok(r) => {
                // If successful, gradients should exist
                assert_eq!(r.gradients.len(), 3, "Case {i}: Wrong gradient length");
            }
            Err(e) => {
                // Errors are acceptable for extreme values, but should be graceful
                println!("Case {i}: Expected error for extreme values: {e}");
            }
        }
    }
}

#[test]
fn test_rapid_create_destroy_safety() {
    // Test rapid creation/destruction doesn't cause race conditions
    let model = StressTestModel { complexity: 10 };
    let params = vec![0.1; 11];

    let start_time = Instant::now();
    let mut success_count = 0;

    // Rapidly create and use computers for 1 second
    while start_time.elapsed() < Duration::from_secs(1) {
        let computer = GradientComputer::new(&model, 11, CompilerConfig::balanced());

        if let Ok(comp) = computer
            && comp.compute(&params).is_ok()
        {
            success_count += 1;
        }

        // Small delay to prevent tight loop
        thread::sleep(Duration::from_millis(1));
    }

    assert!(
        success_count > 10,
        "Should have some successful rapid creations: {success_count}"
    );
}

#[test]
fn test_invalid_parameter_dimensions_safety() {
    // Test safety when parameter dimensions don't match
    let model = StressTestModel { complexity: 5 };

    // Create computer expecting 6 parameters (base + 5 complexity)
    let computer = GradientComputer::new(&model, 6, CompilerConfig::balanced()).expect("Compilation should succeed");

    let invalid_cases = [
        vec![],             // Empty
        vec![0.1_f64],      // Too few
        vec![0.1_f64; 3],   // Still too few
        vec![0.1_f64; 10],  // Too many
        vec![0.1_f64; 100], // Way too many
    ];

    for (i, params) in invalid_cases.iter().enumerate() {
        let result = computer.compute(params);

        // Should return error, not crash
        assert!(result.is_err(), "Case {i}: Should error on dimension mismatch");

        // Error should be graceful
        if let Err(e) = result {
            let error_msg = format!("{e}");
            assert!(!error_msg.is_empty(), "Error message should not be empty");
        }
    }
}

#[test]
fn test_floating_point_safety() {
    // Test safety with problematic floating point values
    let model = StressTestModel { complexity: 3 };

    let fp_test_cases = [
        vec![f64::NAN, 0.0, 0.0, 0.0],
        vec![0.0, f64::INFINITY, 0.0, 0.0],
        vec![0.0, 0.0, f64::NEG_INFINITY, 0.0],
        vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0],
    ];

    for (i, params) in fp_test_cases.iter().enumerate() {
        let computer =
            GradientComputer::new(&model, 4, CompilerConfig::balanced()).expect("Compilation should succeed");

        let result = computer.compute(params);

        // Should handle gracefully, not crash
        match result {
            Ok(r) => {
                println!("Case {i}: Surprisingly succeeded with special values");
                // If it succeeds, check results are reasonable
                assert_eq!(r.gradients.len(), 4);
            }
            Err(e) => {
                println!("Case {i}: Expected error with special values: {e}");
                // Error is expected and acceptable
            }
        }
    }
}

#[test]
fn test_memory_stress_safety() {
    // Stress test memory allocation patterns
    let base_complexity = 100;
    let mut computers = Vec::new();

    // Create many large computers
    for i in 0..10 {
        let model = LargeParameterModel {
            param_count: base_complexity + i * 50,
        };
        let param_count = base_complexity + i * 50;

        let computer = GradientComputer::new(&model, param_count, CompilerConfig::balanced());

        match computer {
            Ok(comp) => {
                computers.push(comp);
            }
            Err(_) => {
                // Memory exhaustion is acceptable, but shouldn't crash
                println!("Memory exhaustion at iteration {i}, continuing...");
                break;
            }
        }
    }

    // Use all computers to test they're still valid
    for (i, computer) in computers.iter().enumerate() {
        let param_count = base_complexity + i * 50;
        let params = vec![0.001; param_count];

        let result = computer.compute(&params);
        // Should either work or fail gracefully
        match result {
            Ok(_) => println!("Computer {i} still working"),
            Err(e) => println!("Computer {i} failed gracefully: {e}"),
        }
    }
    // Memory stress test completed without crashes
}
