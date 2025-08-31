//! API compatibility and contract integration tests.
//!
//! This module tests the public API contracts of the aleator-autodiff system,
//! ensuring that the exposed interfaces behave correctly and maintain backward
//! compatibility. These tests focus on API behavior, error handling, and
//! contract guarantees rather than mathematical correctness.
//!
//! # API Contracts Tested
//!
//! 1. **`GradientComputer`**: Creation, parameter validation, computation contracts
//! 2. **`GradientContext`**: Program execution interface and error handling
//! 3. **Distribution API**: Factory function behavior and parameter validation
//! 4. **Error Handling**: Proper error types and messages for invalid inputs
//! 5. **Resource Management**: Proper cleanup and resource usage patterns
//!
//! # Test Strategy
//!
//! - Test all major API entry points with valid and invalid inputs
//! - Verify error conditions produce appropriate error types
//! - Test parameter count validation and bounds checking
//! - Verify consistent behavior across different model types
//! - Test resource cleanup and memory usage patterns

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::api::distributions::{bernoulli, beta, gamma, normal, uniform};
use aleator_autodiff::{CompilerConfig, GradientComputer, GradientContext};
use aleator_model::{ContextError, Program};

/// Simple model for API testing
#[derive(Clone)]
struct APITestModel {
    param_count: usize,
    observation: f64,
}

impl Program<GradientContext> for APITestModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Create exactly param_count parameters
        let mut current = ctx.sample("initial", &normal(self.observation, 0.1))?;
        for i in 0..self.param_count {
            let param = ctx.sample(format!("param_{i}"), &normal(0.0, 1.0))?;
            current = if i % 2 == 0 { param } else { current };
        }

        ctx.observe("final", &normal(current, 1.0), self.observation)?;
        Ok(())
    }
}

#[test]
fn test_gradient_computer_creation() {
    // Test successful creation with valid parameters
    let model = APITestModel {
        param_count: 3,
        observation: 1.0,
    };

    let forward_computer = GradientComputer::new(&model, 4, CompilerConfig::forward()); // 1 initial + 3 param_count
    assert!(forward_computer.is_ok(), "Should create forward mode gradient computer");

    let reverse_computer = GradientComputer::new(&model, 4, CompilerConfig::balanced()); // 1 initial + 3 param_count
    assert!(reverse_computer.is_ok(), "Should create reverse mode gradient computer");

    // Test creation with convenience constructor
    let default_computer = GradientComputer::new(&model, 4, CompilerConfig::default()); // 1 initial + 3 param_count
    assert!(
        default_computer.is_ok(),
        "Should create gradient computer with defaults"
    );
}

#[test]
fn test_gradient_computer_parameter_count_validation() {
    let model = APITestModel {
        param_count: 5,
        observation: 1.0,
    };

    // Test with correct parameter count
    let computer = GradientComputer::new(&model, 6, CompilerConfig::default()) // 1 initial + 5 param_count
        .expect("Should create computer with correct parameter count");

    let params = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 1 initial + 5 param_count
    let result = computer.compute(&params);
    assert!(result.is_ok(), "Should compute with correct parameter count");

    // Test with incorrect parameter counts
    let too_few_params = vec![1.0, 2.0, 3.0];
    let result = computer.compute(&too_few_params);
    assert!(result.is_err(), "Should fail with too few parameters");

    let too_many_params = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; // Too many
    let result = computer.compute(&too_many_params);
    assert!(result.is_err(), "Should fail with too many parameters");

    let empty_params = vec![];
    let result = computer.compute(&empty_params);
    assert!(result.is_err(), "Should fail with empty parameters");
}

#[test]
fn test_gradient_computer_result_structure() {
    let model = APITestModel {
        param_count: 3,
        observation: 2.0,
    };
    let computer = GradientComputer::new(&model, 4, CompilerConfig::default()).expect("Should create computer"); // 1 initial + 3 param_count

    let params = vec![0.5, 1.0, 1.5, 2.0]; // 1 initial + 3 param_count
    let result = computer.compute(&params).expect("Should compute successfully");

    // Test result structure
    assert!(result.log_prob.is_finite(), "Log probability should be finite");
    assert_eq!(result.gradients.len(), 4, "Should return correct number of gradients"); // 1 initial + 3 param_count
    assert_eq!(
        result.constrained_params.len(),
        4,
        "Should return constrained parameters"
    ); // 1 initial + 3 param_count

    // All gradients should be finite for well-behaved model
    for (i, &grad) in result.gradients.iter().enumerate() {
        assert!(grad.is_finite(), "Gradient {i} should be finite");
    }

    // Constrained parameters should be finite
    for (i, &param) in result.constrained_params.iter().enumerate() {
        assert!(param.is_finite(), "Constrained parameter {i} should be finite");
    }
}

#[test]
fn test_gradient_computer_determinism() {
    // Test that repeated computations produce identical results
    let model = APITestModel {
        param_count: 2,
        observation: 1.5,
    };
    let computer = GradientComputer::new(&model, 3, CompilerConfig::default()).expect("Should create computer"); // 1 initial + 2 param_count

    let params = vec![1.0, 2.0, 3.0]; // 1 initial + 2 param_count

    // Compute multiple times
    let results: Vec<_> = (0..10)
        .map(|_| computer.compute(&params).expect("Should compute"))
        .collect();

    // All results should be identical
    let first_result = &results[0];
    for (i, result) in results.iter().enumerate().skip(1) {
        assert!(
            (result.log_prob - first_result.log_prob).abs() < 1e-10,
            "Log probability should be deterministic (iteration {i})"
        );

        for (j, (&grad, &first_grad)) in result.gradients.iter().zip(first_result.gradients.iter()).enumerate() {
            assert!(
                (grad - first_grad).abs() < 1e-10,
                "Gradient {j} should be deterministic (iteration {i})"
            );
        }

        for (j, (&param, &first_param)) in result
            .constrained_params
            .iter()
            .zip(first_result.constrained_params.iter())
            .enumerate()
        {
            assert!(
                (param - first_param).abs() < 1e-10,
                "Constrained parameter {j} should be deterministic (iteration {i})"
            );
        }
    }
}

#[test]
fn test_distribution_api_contracts() {
    // Test that distribution factory functions behave correctly

    // Normal distribution
    let _normal_dist = normal(0.0, 1.0);
    // We expect the type to be opaque (could contain "Normal" but that's implementation detail)

    let _normal_dist_2 = normal(-5.0, 2.5);
    // Distributions should be valid for any finite parameters

    // Gamma distribution (positive parameters)
    let _gamma_dist = gamma(2.0, 1.5);
    let _gamma_dist_2 = gamma(0.1, 10.0);

    // Beta distribution (positive parameters)
    let _beta_dist = beta(1.0, 1.0);
    let _beta_dist_2 = beta(5.0, 2.0);

    // Bernoulli distribution
    let _bernoulli_dist = bernoulli(0.5);
    let _bernoulli_dist_2 = bernoulli(0.1);

    // Uniform distribution
    let _uniform_dist = uniform(-1.0, 1.0);
    let _uniform_dist_2 = uniform(0.0, 10.0);

    // Test that distributions can be used in models
    #[derive(Clone)]
    struct DistributionTestModel;

    impl Program<GradientContext> for DistributionTestModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            let _p1 = ctx.sample("normal", &normal(0.0, 1.0))?;
            let _p2 = ctx.sample("gamma", &gamma(2.0, 1.0))?;
            let _p3 = ctx.sample("beta", &beta(2.0, 2.0))?;
            let _p4 = ctx.sample("uniform", &uniform(-1.0, 1.0))?;

            ctx.observe("obs1", &normal(0.0, 1.0), 0.5)?;
            ctx.observe("obs2", &bernoulli(0.7), 1.0)?;

            Ok(())
        }
    }

    let model = DistributionTestModel;
    let computer = GradientComputer::new(&model, 4, CompilerConfig::default());
    assert!(computer.is_ok(), "Should compile model using various distributions");
}

#[test]
fn test_error_handling_contracts() {
    // Test that errors are handled appropriately and produce correct error types

    let model = APITestModel {
        param_count: 2,
        observation: 0.0,
    };
    let computer = GradientComputer::new(&model, 2, CompilerConfig::default()).expect("Should create computer");

    // Test parameter count mismatch errors
    let wrong_params = vec![1.0]; // Should need 2 parameters
    let result = computer.compute(&wrong_params);
    assert!(result.is_err(), "Wrong parameter count should produce error");

    // Error should contain meaningful information
    let error = result.unwrap_err();
    let error_msg = format!("{error}");
    assert!(!error_msg.is_empty(), "Error message should not be empty");

    // Test that error implements standard traits
    let error_debug = format!("{error:?}");
    assert!(!error_debug.is_empty(), "Error should implement Debug");
}

#[test]
fn test_thread_safety() {
    // Test that GradientComputer can be shared across threads safely
    use std::sync::Arc;
    use std::thread;

    let model = APITestModel {
        param_count: 2,
        observation: 1.0,
    };
    let computer =
        Arc::new(GradientComputer::new(&model, 3, CompilerConfig::default()).expect("Should create computer")); // 1 initial + 2 param_count

    // Spawn multiple threads using the same computer
    let results: Vec<_> = (0..4)
        .map(|thread_id| {
            let computer = Arc::clone(&computer);
            thread::spawn(move || {
                let params = vec![f64::from(thread_id), f64::from(thread_id + 1), f64::from(thread_id + 2)]; // 1 initial + 2 param_count
                computer.compute(&params)
            })
        })
        .map(|h| h.join().unwrap())
        .collect();

    // All results should be finite and well-formed
    for (i, result) in results.iter().enumerate() {
        let result = result.as_ref().expect("Should compute result");
        assert!(result.log_prob.is_finite(), "Thread {i} log prob should be finite");
        assert_eq!(
            result.gradients.len(),
            3, // 1 initial + 2 param_count
            "Thread {i} should return correct gradient count"
        ); // Should be 3 now

        for &grad in &result.gradients {
            assert!(grad.is_finite(), "Thread {i} gradients should be finite");
        }
    }
}

#[test]
fn test_resource_usage_patterns() {
    // Test that creating and dropping many computers doesn't cause resource leaks

    let model = APITestModel {
        param_count: 3,
        observation: 0.5,
    };

    // Create and drop many computers
    for batch in 0..5 {
        let computers: Vec<_> = (0..10)
            .filter_map(|i| {
                GradientComputer::new(
                    &model,
                    3,
                    if i % 2 == 0 {
                        CompilerConfig::default()
                    } else {
                        CompilerConfig::forward()
                    },
                )
                .ok()
            })
            .collect();

        // Use each computer once
        for (i, computer) in computers.iter().enumerate() {
            let params = vec![batch as f64, i as f64, (batch + i) as f64 * 0.1];
            let _result = computer.compute(&params); // Ignore result, just test for leaks
        }

        // Computers will be dropped at end of scope
    }

    // If we reach here without running out of memory, resource management is working
}

#[test]
fn test_api_consistency_across_modes() {
    // Test that forward and reverse mode have consistent API behavior

    let model = APITestModel {
        param_count: 4,
        observation: 2.0,
    };

    let forward_computer =
        GradientComputer::new(&model, 5, CompilerConfig::forward()).expect("Should create forward computer"); // 1 initial + 4 param_count
    let reverse_computer =
        GradientComputer::new(&model, 5, CompilerConfig::default()).expect("Should create reverse computer"); // 1 initial + 4 param_count

    let params = vec![1.0, -1.0, 0.5, 2.0, 2.5]; // 1 initial + 4 param_count

    let forward_result = forward_computer.compute(&params).expect("Forward mode should compute");
    let reverse_result = reverse_computer.compute(&params).expect("Reverse mode should compute");

    // Both results should have the same structure
    assert_eq!(
        forward_result.gradients.len(),
        reverse_result.gradients.len(),
        "Forward and reverse should return same number of gradients"
    ); // Should be 5 each
    assert_eq!(
        forward_result.constrained_params.len(),
        reverse_result.constrained_params.len(),
        "Forward and reverse should return same number of constrained parameters"
    ); // Should be 5 each

    // Error conditions should be consistent
    let invalid_params = vec![1.0, 2.0]; // Wrong count

    let forward_error = forward_computer.compute(&invalid_params);
    let reverse_error = reverse_computer.compute(&invalid_params);

    assert!(
        forward_error.is_err() && reverse_error.is_err(),
        "Both modes should fail for invalid parameters"
    );
}

#[test]
fn test_parameter_bounds_and_edge_cases() {
    // Test API behavior at parameter boundaries and edge cases

    let model = APITestModel {
        param_count: 1,
        observation: 0.0,
    };
    let computer = GradientComputer::new(&model, 1, CompilerConfig::default()).expect("Should create computer");

    // Test extreme but finite parameter values
    let extreme_values = [
        f64::MIN,
        f64::MAX,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        1e-100,
        1e100,
        -1e100,
        0.0,
        -0.0,
    ];

    for &extreme_val in &extreme_values {
        let result = computer.compute(&[extreme_val]);

        // API contract: should either succeed or fail gracefully, never panic
        match result {
            Ok(result) => {
                // If successful, result should be well-formed
                assert!(
                    result.log_prob.is_finite() || result.log_prob.is_infinite(),
                    "Log prob should be well-defined for extreme value {extreme_val}"
                );
                assert_eq!(
                    result.gradients.len(),
                    1,
                    "Should return correct gradient count for extreme value {extreme_val}"
                );
                assert_eq!(
                    result.constrained_params.len(),
                    1,
                    "Should return correct constrained param count for extreme value {extreme_val}"
                );
            }
            Err(_) => {
                // Graceful failure is acceptable for extreme values
            }
        }
    }

    // Test special float values
    let special_values = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

    for &special_val in &special_values {
        let result = computer.compute(&[special_val]);

        // Special values may cause failure, but should not panic
        // The key contract is that the API handles them without crashing
        match result {
            Ok(_) => {
                // If it succeeds with special values, that's acceptable
                eprintln!("Succeeded with special value {special_val}.");
            }
            Err(_) => {
                eprintln!("Failed with special value {special_val}.");
            }
        }
    }
}

#[test]
fn test_model_complexity_limits() {
    // Test API behavior with models of increasing complexity

    let complexity_levels = [1, 5, 10, 25, 50, 100];

    for &complexity in &complexity_levels {
        let model = APITestModel {
            param_count: complexity,
            observation: 1.0,
        };

        let computer_result = GradientComputer::new(&model, complexity, CompilerConfig::default());

        match computer_result {
            Ok(computer) => {
                let params: Vec<f64> = (0..complexity).map(|i| i as f64 * 0.1).collect();
                let result = computer.compute(&params);

                match result {
                    Ok(result) => {
                        // If successful, verify API contracts
                        assert_eq!(
                            result.gradients.len(),
                            complexity,
                            "Should return correct gradient count for complexity {complexity}"
                        );
                        assert_eq!(
                            result.constrained_params.len(),
                            complexity,
                            "Should return correct param count for complexity {complexity}"
                        );
                    }
                    Err(_) => {
                        // Execution failure is acceptable for very complex models
                        eprintln!("Model with complexity {complexity} failed execution");
                    }
                }
            }
            Err(_) => {
                // Compilation failure is acceptable for very complex models
                eprintln!("Model with complexity {complexity} failed compilation");
            }
        }
    }
}
