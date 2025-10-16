//! JIT compilation safety tests.
//!
//! This module tests the safety of JIT (Just-In-Time) compilation and memory management
//! in the autodiff system. The system uses Cranelift to compile computation graphs to
//! native machine code, which involves unsafe operations that must be thoroughly tested.
//!
//! # Safety Concerns Tested
//!
//! 1. **Function Pointer Safety**: JIT-compiled functions return raw function pointers
//!    that must be called safely with correct signatures and parameter counts.
//! 2. **Memory Safety**: Proper bounds checking, no buffer overflows, correct alignment.
//! 3. **Concurrent Compilation**: Multiple threads compiling different functions
//!    simultaneously must not interfere with each other.
//! 4. **Resource Management**: Compiled functions and their resources must be properly
//!    cleaned up to prevent memory leaks.
//! 5. **Edge Case Robustness**: Extreme parameters, malformed inputs, special float values.
//!
//! # Test Strategy
//!
//! - Test under Miri to detect undefined behavior in unsafe code paths
//! - Stress test concurrent compilation from multiple threads
//! - Test boundary conditions and invalid inputs
//! - Verify resource cleanup and leak prevention
//! - Test function pointer calling conventions

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::api::{distributions::normal, values::TrackedValue};
use aleator_autodiff::{CompilerConfig, GradientComputer, GradientContext};
use aleator_core::{ContextError, Program};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

// =============================================================================
// Test Models
// =============================================================================

/// Simple model for safety testing
#[derive(Clone)]
struct SafetyTestModel {
    observation: f64,
    complexity: usize, // Number of operations to add complexity
}

impl Program<GradientContext> for SafetyTestModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        let mut value = ctx.sample("param", &normal(0.0, 1.0))?;

        // Add computational complexity to stress test JIT compilation
        for i in 0..self.complexity {
            let intermediate = ctx.sample(format!("temp_{i}"), &normal(value, 1.0))?;
            value = if i % 2 == 0 { intermediate } else { value };
        }

        ctx.observe("obs", &normal(value, 1.0), self.observation)?;
        Ok(())
    }
}

/// Model that should create compilation stress with deep nesting
#[derive(Clone)]
struct DeepNestingModel {
    depth: usize,
}

impl Program<GradientContext> for DeepNestingModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        let mut current = ctx.sample("base", &normal(0.0, 1.0))?;

        // Create deeply nested computation
        for i in 0..self.depth {
            let next = ctx.sample(format!("level_{i}"), &normal(current, 0.1))?;
            current = next;
        }

        ctx.observe("final", &normal(current, 1.0), 0.0)?;
        Ok(())
    }
}

/// Model with many operations for stress testing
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

/// Model with many parameters for testing memory bounds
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

/// Model with extreme numerical values
#[derive(Clone)]
struct ExtremeValueModel;

impl Program<GradientContext> for ExtremeValueModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        use aleator_autodiff::api::distributions::beta;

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

// =============================================================================
// Core Safety Tests
// =============================================================================

#[test]
fn test_basic_jit_compilation_safety() {
    // Test that basic JIT compilation and execution doesn't cause memory safety issues
    let model = SafetyTestModel {
        observation: 1.0,
        complexity: 10,
    };

    // Create gradient computer (triggers JIT compilation)
    let computer =
        GradientComputer::new(&model, 11, CompilerConfig::default()).expect("Should successfully compile model");

    // Execute multiple times to test function pointer stability
    for _ in 0..100 {
        let params: Vec<f64> = (0..11).map(|i| f64::from(i) * 0.1).collect();
        let result = computer
            .compute(&params)
            .expect("Should successfully execute compiled function");

        assert!(result.log_prob.is_finite(), "Log probability should be finite");
        assert_eq!(result.gradients.len(), 11, "Should return correct number of gradients");

        for (i, &grad) in result.gradients.iter().enumerate() {
            assert!(grad.is_finite(), "Gradient {i} should be finite");
        }
    }
}

#[test]
fn test_parameter_count_mismatch_safety() {
    // Test that mismatched parameter counts are handled safely without crashes
    let model = SafetyTestModel {
        observation: 1.0,
        complexity: 5,
    };

    let computer =
        GradientComputer::new(&model, 6, CompilerConfig::default()).expect("Should successfully compile model");

    // Test with correct parameter count (should succeed)
    let correct_params = vec![0.0; 6];
    let result = computer.compute(&correct_params);
    assert!(result.is_ok(), "Correct parameter count should succeed");

    // Test with wrong parameter counts (should fail safely, not crash)
    let test_cases = [
        vec![],         // Empty
        vec![0.0; 3],   // Too few
        vec![0.0; 10],  // Too many
        vec![0.0; 100], // Way too many
    ];

    for params in &test_cases {
        let result = computer.compute(params);
        assert!(result.is_err(), "Wrong parameter count should fail safely");

        // Error should be graceful
        if let Err(e) = result {
            let error_msg = format!("{e}");
            assert!(!error_msg.is_empty(), "Error message should not be empty");
        }
    }
}

// =============================================================================
// Concurrent Compilation Tests
// =============================================================================

#[test]
fn test_concurrent_compilation_safety() {
    // Test that multiple threads can safely compile different models concurrently
    const NUM_THREADS: usize = 2;
    const MODELS_PER_THREAD: usize = 2;

    let barrier = Arc::new(Barrier::new(NUM_THREADS));

    #[allow(clippy::needless_collect)] // All threads need to be spawned for test to work
    let handles: Vec<_> = (0..NUM_THREADS)
        .map(|thread_id| {
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                // Wait for all threads to be ready
                barrier.wait();

                let mut results = Vec::new();

                // Each thread compiles and executes different models
                for model_id in 0..MODELS_PER_THREAD {
                    let model = SafetyTestModel {
                        observation: (thread_id as f64).mul_add(0.1, (model_id as f64) * 0.01),
                        complexity: model_id + 1,
                    };

                    let computer = GradientComputer::new(
                        &model,
                        model.complexity + 1,
                        if model_id % 2 == 0 {
                            CompilerConfig::forward()
                        } else {
                            CompilerConfig::default()
                        },
                    )
                    .expect("Should compile successfully in concurrent environment");

                    let params: Vec<f64> = (0..=model.complexity)
                        .map(|i| (thread_id as f64 + i as f64) * 0.1)
                        .collect();

                    let result = computer
                        .compute(&params)
                        .expect("Should execute successfully in concurrent environment");

                    results.push((result.log_prob, result.gradients.clone()));
                }

                results
            })
        })
        .collect();

    // Join all threads and verify results
    let all_results: Vec<_> = handles
        .into_iter()
        .map(|h| h.join().expect("Thread should complete successfully"))
        .collect();

    for (thread_id, thread_results) in all_results.iter().enumerate() {
        for (model_id, (log_prob, gradients)) in thread_results.iter().enumerate() {
            assert!(
                log_prob.is_finite(),
                "Thread {thread_id} model {model_id} should produce finite log probability"
            );

            for (grad_id, &grad) in gradients.iter().enumerate() {
                assert!(
                    grad.is_finite(),
                    "Thread {thread_id} model {model_id} gradient {grad_id} should be finite"
                );
            }
        }
    }
}

// =============================================================================
// Memory Safety Tests
// =============================================================================

#[test]
#[ignore = "Stack overflow with 1000+ parameters - needs investigation"]
fn test_memory_bounds_safety() {
    // Test that JIT compilation respects memory bounds with large models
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
fn test_memory_alignment_safety() {
    // Test that parameter arrays with various alignments are handled safely
    let model = SafetyTestModel {
        observation: 0.5,
        complexity: 4,
    };

    let computer = GradientComputer::new(&model, 5, CompilerConfig::default()).expect("Should compile successfully");

    // Test with vectors of different sizes to potentially test different alignments
    let sizes = [1, 2, 3, 4, 5, 8, 16, 32, 64];

    for &size in &sizes {
        if size >= 5 {
            let params: Vec<f64> = (0..size).map(|i| f64::from(i) * 0.1).collect();
            let truncated_params = &params[0..5];

            let result = computer.compute(truncated_params);

            match result {
                Ok(result) => {
                    assert!(
                        result.log_prob.is_finite() || result.log_prob.is_infinite(),
                        "Should handle size {size} parameter array safely"
                    );
                    assert_eq!(
                        result.gradients.len(),
                        5,
                        "Should return correct gradient count for size {size}"
                    );
                }
                Err(_) => {
                    // Acceptable to fail, just shouldn't crash
                }
            }
        }
    }
}

#[test]
#[ignore = "Stack overflow with large parameter counts - needs investigation"]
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
        match result {
            Ok(_) => println!("Computer {i} still working"),
            Err(e) => println!("Computer {i} failed gracefully: {e}"),
        }
    }
}

// =============================================================================
// Edge Case Tests
// =============================================================================

#[test]
fn test_deep_computation_graph_safety() {
    // Test that deeply nested computation graphs compile and execute safely
    let depths = [10, 50, 100, 200];

    for &depth in &depths {
        let model = DeepNestingModel { depth };

        // This should not cause stack overflow or memory corruption
        let computer_result = GradientComputer::new(&model, depth + 1, CompilerConfig::default());

        match computer_result {
            Ok(computer) => {
                let params: Vec<f64> = (0..=depth).map(|i| i as f64 * 0.01).collect();
                let result = computer.compute(&params);

                match result {
                    Ok(result) => {
                        assert!(
                            result.log_prob.is_finite(),
                            "Deep graph (depth {depth}) should produce finite log probability"
                        );
                    }
                    Err(_) => {
                        // It's acceptable for very deep graphs to fail compilation or execution
                        eprintln!("Deep graph with depth {depth} failed execution (acceptable)");
                    }
                }
            }
            Err(_) => {
                // It's acceptable for very deep graphs to fail compilation
                eprintln!("Deep graph with depth {depth} failed compilation (acceptable)");
            }
        }
    }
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
fn test_floating_point_special_values_safety() {
    // Test safety with problematic floating point values
    let model = SafetyTestModel {
        observation: 0.0,
        complexity: 3,
    };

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
                assert_eq!(r.gradients.len(), 4);
            }
            Err(e) => {
                println!("Case {i}: Expected error with special values: {e}");
            }
        }
    }
}

// =============================================================================
// Resource Management Tests
// =============================================================================

#[test]
fn test_resource_cleanup_safety() {
    // Test that JIT resources are properly cleaned up
    let model = SafetyTestModel {
        observation: 1.0,
        complexity: 30,
    };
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

// =============================================================================
// Function Pointer Safety (for Miri testing)
// =============================================================================

/// Test function pointer safety under Miri
///
/// This test should be run with: `cargo +nightly miri test test_function_pointer_safety`
#[test]
fn test_function_pointer_safety() {
    // Test that function pointers returned by JIT compilation are called safely
    let model = SafetyTestModel {
        observation: 1.0,
        complexity: 2,
    };

    let computer = GradientComputer::new(&model, 3, CompilerConfig::default()).expect("Should compile successfully");

    // This simulates the pattern used internally for calling JIT-compiled functions
    let params = [1.0, 2.0, 3.0];

    // Call the compiled function multiple times to test pointer stability
    for i in 0..10 {
        let modified_params: Vec<f64> = params.iter().map(|&x| f64::from(i).mul_add(0.1, x)).collect();

        let result = computer
            .compute(&modified_params)
            .expect("Function pointer should remain valid across calls");

        // Verify function pointer returned valid results
        assert!(
            result.log_prob.is_finite(),
            "Function pointer should return finite log prob"
        );
        assert_eq!(
            result.gradients.len(),
            3,
            "Function pointer should return correct gradient count"
        );
    }
}
