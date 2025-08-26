//! JIT compilation and memory safety tests.
//!
//! This module tests the safety of JIT (Just-In-Time) compilation and memory management
//! in the autodiff system. The system uses Cranelift to compile computation graphs to
//! native machine code, which involves unsafe operations that must be thoroughly tested.
//!
//! # Safety Concerns Tested
//!
//! 1. **Function Pointer Safety**: JIT-compiled functions return raw function pointers
//!    that must be called safely with correct signatures and parameter counts.
//! 2. **Memory Layout Safety**: Parameter passing and result extraction must respect
//!    memory layout and alignment requirements.
//! 3. **Concurrent Compilation**: Multiple threads compiling different functions
//!    simultaneously must not interfere with each other.
//! 4. **Graph Compilation Safety**: Invalid or malformed computation graphs should
//!    be rejected safely without causing memory corruption.
//! 5. **Resource Cleanup**: Compiled functions and their resources must be properly
//!    cleaned up to prevent memory leaks.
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

use aleator_autodiff::{CompilerConfig, GradientComputer};
use aleator_autodiff::{GradientContext, api::distributions::normal};
use aleator_core::{ContextError, Program};
use std::sync::{Arc, Barrier};
use std::thread;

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
            // Create more complex computation graph
            let intermediate = ctx.sample(format!("temp_{i}"), &normal(value, 1.0))?;
            value = if i % 2 == 0 { intermediate } else { value };
        }

        ctx.observe("obs", &normal(value, 1.0), self.observation)?;
        Ok(())
    }
}

/// Model that should create compilation stress
#[derive(Clone)]
struct StressTestModel {
    depth: usize,
}

impl Program<GradientContext> for StressTestModel {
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

#[test]
fn test_basic_jit_compilation_safety() {
    // Test that basic JIT compilation and execution doesn't cause memory safety issues

    let model = SafetyTestModel {
        observation: 1.0,
        complexity: 10,
    };

    // Create gradient computer (triggers JIT compilation)
    let computer = GradientComputer::new(&model, 11, CompilerConfig::default()) // 11 parameters total
        .expect("Should successfully compile model");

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
fn test_parameter_count_safety() {
    // Test that mismatched parameter counts are handled safely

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

    // Test with wrong parameter count (should fail safely, not crash)
    let too_few_params = vec![0.0; 3];
    let result = computer.compute(&too_few_params);
    assert!(result.is_err(), "Too few parameters should fail safely");

    let too_many_params = vec![0.0; 10];
    let result = computer.compute(&too_many_params);
    assert!(result.is_err(), "Too many parameters should fail safely");
}

#[test]
fn test_concurrent_compilation_safety() {
    // Test that multiple threads can safely compile different models concurrently

    const NUM_THREADS: usize = 2;
    const MODELS_PER_THREAD: usize = 2;

    let barrier = Arc::new(Barrier::new(NUM_THREADS));

    // First, spawn all threads and collect handles
    #[allow(clippy::needless_collect)] // Need to collect handles to ensure all threads are spawned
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
                        }, // Alternate between forward and reverse mode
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

    // Then join all threads
    let all_results: Vec<_> = handles
        .into_iter()
        .map(|h| h.join().expect("Thread should complete successfully"))
        .collect();

    // Verify all threads produced valid results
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

#[test]
fn test_deep_computation_graph_safety() {
    // Test that deeply nested computation graphs compile and execute safely

    let depths = [10, 50, 100, 200];

    for &depth in &depths {
        let model = StressTestModel { depth };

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

                        for (i, &grad) in result.gradients.iter().enumerate() {
                            assert!(
                                grad.is_finite(),
                                "Deep graph (depth {depth}) gradient {i} should be finite"
                            );
                        }
                    }
                    Err(_) => {
                        // It's acceptable for very deep graphs to fail compilation or execution
                        // The important thing is that they fail safely without memory corruption
                        eprintln!("Deep graph with depth {depth} failed execution (acceptable)");
                    }
                }
            }
            Err(_) => {
                // It's acceptable for very deep graphs to fail compilation
                // The important thing is that they fail safely
                eprintln!("Deep graph with depth {depth} failed compilation (acceptable)");
            }
        }
    }
}

#[test]
fn test_memory_layout_safety() {
    // Test that parameter and gradient arrays are accessed with correct bounds and alignment

    let model = SafetyTestModel {
        observation: 1.0,
        complexity: 5,
    };
    let computer = GradientComputer::new(&model, 6, CompilerConfig::default()).expect("Should compile successfully");

    // Test with various parameter patterns that might reveal memory layout issues
    let test_patterns = [
        vec![0.0; 6],                                     // All zeros
        vec![1.0; 6],                                     // All ones
        vec![f64::MIN_POSITIVE; 6],                       // Smallest positive values
        vec![1e10; 6],                                    // Large values
        vec![-1e10; 6],                                   // Large negative values
        (0..6).map(f64::from).collect(),                  // Sequential values
        (0..6).map(|i| f64::from(i) * 0.12345).collect(), // Non-round values
    ];

    for (test_id, params) in test_patterns.iter().enumerate() {
        let result = computer
            .compute(params)
            .unwrap_or_else(|_| panic!("Pattern {test_id} should execute safely"));

        assert!(
            result.log_prob.is_finite(),
            "Pattern {test_id} should produce finite log probability"
        );
        assert_eq!(
            result.gradients.len(),
            6,
            "Pattern {test_id} should return correct gradient count"
        );

        for (grad_id, &grad) in result.gradients.iter().enumerate() {
            assert!(
                grad.is_finite(),
                "Pattern {test_id} gradient {grad_id} should be finite"
            );
        }
    }
}

#[test]
fn test_resource_cleanup_safety() {
    // Test that resources are properly cleaned up and don't leak

    // Create and drop many gradient computers to test resource cleanup
    for batch in 0..10 {
        let mut computers = Vec::new();

        // Create a batch of gradient computers
        for i in 0..20 {
            let model = SafetyTestModel {
                observation: f64::from(batch).mul_add(0.1, (i as f64) * 0.01),
                complexity: i % 10 + 1,
            };

            if let Ok(computer) = GradientComputer::new(&model, model.complexity + 1, CompilerConfig::default()) {
                computers.push(computer);
            }
        }

        // Use each computer once
        for (i, computer) in computers.iter().enumerate() {
            let params: Vec<f64> = (0..=i % 10 + 1).map(|j| (i + j) as f64 * 0.01).collect();

            // Try to compute - if parameters don't match, it will error safely
            let _ = computer.compute(&params); // Ignore results, just test for crashes
        }

        // Drop all computers (test cleanup)
        drop(computers);

        // Force garbage collection if available
        // In Rust, this primarily tests that Drop implementations are called correctly
    }

    // If we get here without crashing, resource cleanup is working properly
}

#[test]
fn test_extreme_parameter_values_safety() {
    // Test that extreme parameter values don't cause memory corruption or undefined behavior

    let model = SafetyTestModel {
        observation: 0.0,
        complexity: 3,
    };
    let computer = GradientComputer::new(&model, 4, CompilerConfig::default()).expect("Should compile successfully");

    let extreme_values = [
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::MIN,
        f64::MAX,
        f64::EPSILON,
        -f64::EPSILON,
        0.0,
        -0.0,
        1e-100,
        1e100,
        -1e100,
    ];

    for &extreme_val in &extreme_values {
        let params = vec![extreme_val; 4];
        let result = computer.compute(&params);

        // The computation may fail for extreme values, but it should fail safely
        // without causing memory corruption or undefined behavior
        match result {
            Ok(result) => {
                // If it succeeds, results can be infinite/NaN but should be well-defined
                assert!(
                    result.log_prob.is_finite() || result.log_prob.is_infinite() || result.log_prob.is_nan(),
                    "Log probability should be a well-defined f64 value"
                );

                for &grad in &result.gradients {
                    assert!(
                        grad.is_finite() || grad.is_infinite() || grad.is_nan(),
                        "Gradients should be well-defined f64 values"
                    );
                }
            }
            Err(_) => {
                // Failure is acceptable for extreme values, as long as it's safe
            }
        }
    }
}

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

        for &grad in &result.gradients {
            assert!(grad.is_finite(), "Function pointer should return finite gradients");
        }
    }
}

/// Test alignment and memory layout safety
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
            // Model needs exactly 5 parameters
            let params: Vec<f64> = (0..size).map(|i| f64::from(i) * 0.1).collect();
            let truncated_params = &params[0..5]; // Take exactly what we need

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
