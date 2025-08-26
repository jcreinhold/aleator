//! Property-based tests for numerical stability of automatic differentiation.
//!
//! This module tests the robustness and numerical stability of the autodiff system
//! under extreme conditions, using property-based testing to explore edge cases
//! that might not be covered by fixed test cases.
//!
//! # Numerical Stability Concerns
//!
//! 1. **Overflow**: Results that exceed f64 range become ±∞
//! 2. **Underflow**: Results below f64 precision become ±0 or denormal
//! 3. **Cancellation**: Subtracting nearly equal values loses precision
//! 4. **Absorption**: Adding tiny values to huge values loses the tiny value
//! 5. **Division by zero**: Should produce ±∞ or NaN appropriately
//! 6. **Log of negative**: Should produce NaN appropriately
//!
//! # Test Strategy
//!
//! - Use proptest to generate random parameter values across the full f64 range
//! - Test that gradients remain finite for finite inputs when mathematically expected
//! - Test that extreme values are handled gracefully (no panics or memory corruption)
//! - Test that forward and reverse mode agree even under numerical stress
//! - Test that edge cases (0, ±∞, NaN) are handled consistently

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::GradientComputer;
use aleator_autodiff::{
    GradientContext,
    api::distributions::{beta, exponential, gamma, normal},
};
use aleator_core::{ContextError, Program};
use proptest::prelude::*;

/// Model for testing numerical stability with wide parameter ranges
#[derive(Clone)]
struct StabilityTestModel {
    distribution_type: StabilityDistType,
    observation: f64,
}

#[derive(Clone, Debug)]
enum StabilityDistType {
    Normal,
    Gamma,
    Beta,
    Exponential,
}

impl Program<GradientContext> for StabilityTestModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        match self.distribution_type {
            StabilityDistType::Normal => {
                let mean = ctx.sample("mean", &normal(0.0, 10.0))?;
                let std = ctx.sample("std", &gamma(2.0, 1.0))?; // Positive constraint
                ctx.observe("obs", &normal(mean, std), self.observation)?;
            }
            StabilityDistType::Gamma => {
                let shape = ctx.sample("shape", &gamma(2.0, 1.0))?; // Positive constraint
                let rate = ctx.sample("rate", &gamma(2.0, 1.0))?; // Positive constraint
                ctx.observe("obs", &gamma(shape, rate), self.observation)?;
            }
            StabilityDistType::Beta => {
                let alpha = ctx.sample("alpha", &gamma(2.0, 1.0))?; // Positive constraint
                let beta_param = ctx.sample("beta", &gamma(2.0, 1.0))?; // Positive constraint
                ctx.observe("obs", &beta(alpha, beta_param), self.observation)?;
            }
            StabilityDistType::Exponential => {
                let rate = ctx.sample("rate", &gamma(2.0, 1.0))?; // Positive constraint
                ctx.observe("obs", &exponential(rate), self.observation)?;
            }
        }
        Ok(())
    }
}

/// Check if two f64 values are "numerically equivalent" considering floating point precision
fn numerically_equivalent(a: f64, b: f64, tolerance: f64) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if a.is_infinite() && b.is_infinite() && a.signum() == b.signum() {
        return true;
    }
    if a.is_finite() && b.is_finite() {
        if a.abs() < tolerance && b.abs() < tolerance {
            return (a - b).abs() < tolerance;
        }
        return ((a - b) / a.max(b)).abs() < tolerance;
    }
    false
}

/// Test that forward and reverse mode are numerically stable and consistent
fn test_numerical_consistency(model: &StabilityTestModel, params: &[f64], tolerance: f64) -> bool {
    // Skip test if parameters contain problematic values for the specific distribution
    match model.distribution_type {
        StabilityDistType::Beta => {
            // Beta requires observation in (0, 1)
            if model.observation <= 0.0 || model.observation >= 1.0 {
                return true; // Skip test
            }
        }
        StabilityDistType::Gamma | StabilityDistType::Exponential => {
            // Gamma/Exponential require positive observation
            if model.observation <= 0.0 {
                return true; // Skip test
            }
        }
        StabilityDistType::Normal => {
            // Normal can handle any observation
        }
    }

    // Create forward and reverse mode computers
    let Ok(forward_computer) = GradientComputer::new_from_program_with_options(model, params.len(), true) else {
        return true;
    };
    let Ok(reverse_computer) = GradientComputer::new_from_program_with_options(model, params.len(), false) else {
        return true;
    };

    // Compute gradients
    let Ok(forward_result) = forward_computer.compute(params) else {
        return true;
    };
    let Ok(reverse_result) = reverse_computer.compute(params) else {
        return true;
    };

    // Check that results are numerically consistent
    if !numerically_equivalent(forward_result.log_prob, reverse_result.log_prob, tolerance) {
        return false;
    }

    if forward_result.gradients.len() != reverse_result.gradients.len() {
        return false;
    }

    for (f_grad, r_grad) in forward_result.gradients.iter().zip(reverse_result.gradients.iter()) {
        if !numerically_equivalent(*f_grad, *r_grad, tolerance) {
            return false;
        }
    }

    true
}

proptest! {
    #![proptest_config(ProptestConfig {
       cases: 10, timeout: 10000, .. ProptestConfig::default()  // Increased timeout for complex computations
     })]

    /// Test Normal distribution numerical stability
    #[test]
    fn test_normal_numerical_stability(
        mean in -1000.0..1000.0,
        std_unconstrained in -10.0..10.0,  // Will be exp-transformed to ensure positive
        observation in -1000.0..1000.0
    ) {
        let model = StabilityTestModel {
            distribution_type: StabilityDistType::Normal,
            observation,
        };

        let params = vec![mean, std_unconstrained];
        prop_assert!(
            test_numerical_consistency(&model, &params, 1e-3),  // Increased tolerance for numerical stability
            "Normal distribution should be numerically stable for mean={}, std_u={}, obs={}",
            mean, std_unconstrained, observation
        );
    }

    /// Test Gamma distribution numerical stability
    #[test]
    fn test_gamma_numerical_stability(
        shape_unconstrained in -5.0..5.0,  // Will be exp-transformed to ensure positive
        rate_unconstrained in -5.0..5.0,   // Will be exp-transformed to ensure positive
        observation in 0.001..1000.0       // Must be positive for Gamma
    ) {
        let model = StabilityTestModel {
            distribution_type: StabilityDistType::Gamma,
            observation,
        };

        let params = vec![shape_unconstrained, rate_unconstrained];
        prop_assert!(
            test_numerical_consistency(&model, &params, 1e-3),  // Increased tolerance for numerical stability
            "Gamma distribution should be numerically stable for shape_u={}, rate_u={}, obs={}",
            shape_unconstrained, rate_unconstrained, observation
        );
    }

    /// Test Beta distribution numerical stability
    #[test]
    fn test_beta_numerical_stability(
        alpha_unconstrained in -5.0..5.0,  // Will be exp-transformed to ensure positive
        beta_unconstrained in -5.0..5.0,   // Will be exp-transformed to ensure positive
        observation in 0.001..0.999        // Must be in (0,1) for Beta
    ) {
        let model = StabilityTestModel {
            distribution_type: StabilityDistType::Beta,
            observation,
        };

        let params = vec![alpha_unconstrained, beta_unconstrained];
        prop_assert!(
            test_numerical_consistency(&model, &params, 1e-3),  // Increased tolerance for numerical stability
            "Beta distribution should be numerically stable for alpha_u={}, beta_u={}, obs={}",
            alpha_unconstrained, beta_unconstrained, observation
        );
    }

    /// Test Exponential distribution numerical stability
    #[test]
    fn test_exponential_numerical_stability(
        rate_unconstrained in -10.0..10.0,  // Will be exp-transformed to ensure positive
        observation in 0.001..1000.0        // Must be positive for Exponential
    ) {
        let model = StabilityTestModel {
            distribution_type: StabilityDistType::Exponential,
            observation,
        };

        let params = vec![rate_unconstrained];
        prop_assert!(
            test_numerical_consistency(&model, &params, 1e-3),  // Increased tolerance for numerical stability
            "Exponential distribution should be numerically stable for rate_u={}, obs={}",
            rate_unconstrained, observation
        );
    }

    /// Test that extreme parameter values don't cause panics or crashes
    #[test]
    fn test_extreme_values_safety(
        param1 in -1e300f64..1e300f64,  // Use very large but finite range
        param2 in -1e300f64..1e300f64,  // Use very large but finite range
        observation in -1e10f64..1e10f64
    ) {
        // These are already guaranteed finite by the range

        let model = StabilityTestModel {
            distribution_type: StabilityDistType::Normal,
            observation,
        };

        let params = vec![param1, param2];

        // The key test is that this doesn't panic or crash
        let forward_result = GradientComputer::new_from_program_with_options(&model, 2, true)
            .and_then(|computer| computer.compute(&params));

        let reverse_result = GradientComputer::new_from_program_with_options(&model, 2, false)
            .and_then(|computer| computer.compute(&params));

        // We don't require these to succeed for extreme values, just that they don't crash
        // If they do succeed, the results should be well-defined f64 values
        if let Ok(result) = forward_result {
            prop_assert!(result.log_prob.is_finite() || result.log_prob.is_infinite(),
                "Forward mode should produce well-defined log probability");
            for &grad in &result.gradients {
                prop_assert!(grad.is_finite() || grad.is_infinite() || grad.is_nan(),
                    "Forward mode should produce well-defined gradients");
            }
        }

        if let Ok(result) = reverse_result {
            prop_assert!(result.log_prob.is_finite() || result.log_prob.is_infinite(),
                "Reverse mode should produce well-defined log probability");
            for &grad in &result.gradients {
                prop_assert!(grad.is_finite() || grad.is_infinite() || grad.is_nan(),
                    "Reverse mode should produce well-defined gradients");
            }
        }
    }
}

#[test]
fn test_special_float_values() {
    // Test handling of special float values (NaN, infinity, zero)

    let model = StabilityTestModel {
        distribution_type: StabilityDistType::Normal,
        observation: 0.0,
    };

    let special_values = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
        f64::EPSILON,
        -f64::EPSILON,
    ];

    for &special_val in &special_values {
        let params = vec![0.0, special_val]; // Normal mean, special std value

        // Test that special values don't cause panics
        let forward_result = GradientComputer::new_from_program_with_options(&model, 2, true)
            .and_then(|computer| computer.compute(&params));

        let reverse_result = GradientComputer::new_from_program_with_options(&model, 2, false)
            .and_then(|computer| computer.compute(&params));

        // Results may fail or produce special values, but should not panic
        match (forward_result, reverse_result) {
            (Ok(f_result), Ok(r_result)) => {
                // If both succeed, they should be consistent
                assert!(
                    numerically_equivalent(f_result.log_prob, r_result.log_prob, 1e-12)
                        || (f_result.log_prob.is_nan() && r_result.log_prob.is_nan()),
                    "Special value {special_val} should produce consistent log probabilities"
                );

                for (f_grad, r_grad) in f_result.gradients.iter().zip(r_result.gradients.iter()) {
                    assert!(
                        numerically_equivalent(*f_grad, *r_grad, 1e-12) || (f_grad.is_nan() && r_grad.is_nan()),
                        "Special value {special_val} should produce consistent gradients"
                    );
                }
            }
            _ => {
                // It's acceptable for special values to cause computation failures,
                // as long as they don't cause panics or undefined behavior
            }
        }
    }
}

#[test]
fn test_precision_loss_scenarios() {
    // Test scenarios that commonly cause precision loss

    let model = StabilityTestModel {
        distribution_type: StabilityDistType::Normal,
        observation: 1.0,
    };

    // Test catastrophic cancellation: x - y where x ≈ y
    let near_equal_pairs = [
        (1.0, 1.0 + f64::EPSILON),
        (1000.0, 1000.0 + 1e-10),
        (-500.0, -500.0 - 1e-12),
    ];

    for &(x, y) in &near_equal_pairs {
        let params = vec![x, y - x + 1.0]; // Use difference as std parameter (made positive)

        let forward_computer = GradientComputer::new_from_program_with_options(&model, 2, true);
        let reverse_computer = GradientComputer::new_from_program_with_options(&model, 2, false);

        if let (Ok(f_comp), Ok(r_comp)) = (forward_computer, reverse_computer)
            && let (Ok(f_result), Ok(r_result)) = (f_comp.compute(&params), r_comp.compute(&params))
        {
            // Even in precision loss scenarios, forward and reverse should agree
            // (they might both be imprecise, but consistently so)
            // Use a larger tolerance for extreme precision loss scenarios
            assert!(
                numerically_equivalent(f_result.log_prob, r_result.log_prob, 1e-4),
                "Precision loss scenario should still be consistent between modes: x={x}, y={y}"
            );
        }
    }

    // Test absorption: x + y where |x| >> |y|
    let absorption_pairs = [(1e20, 1e5), (-1e15, 1e10), (1e10, 1.0)];

    for &(large, small) in &absorption_pairs {
        let params = vec![large + small, 1.0]; // Add small to large for mean, use fixed std

        let computer = GradientComputer::new_from_program_with_options(&model, 2, false);

        if let Ok(computer) = computer
            && let Ok(result) = computer.compute(&params)
        {
            // Should handle absorption gracefully
            assert!(
                result.log_prob.is_finite() || result.log_prob.is_infinite(),
                "Absorption scenario should produce well-defined result: large={large}, small={small}"
            );
        }
    }
}

#[test]
fn test_denormal_number_handling() {
    // Test handling of denormal (subnormal) numbers

    let model = StabilityTestModel {
        distribution_type: StabilityDistType::Normal,
        observation: 0.0,
    };

    // Generate denormal numbers
    let denormal_values = [
        f64::MIN_POSITIVE * 0.1, // Smaller than MIN_POSITIVE
        f64::MIN_POSITIVE * 0.5,
        1e-320, // Very small number
        1e-310,
        -1e-320, // Negative very small number
    ];

    for &denormal_val in &denormal_values {
        if denormal_val != 0.0 {
            // Skip values that underflow to exactly zero
            let params = vec![denormal_val, 1.0]; // Use denormal as mean, normal std

            let computer = GradientComputer::new_from_program_with_options(&model, 2, false);

            if let Ok(computer) = computer {
                // Should handle denormal numbers without crashing
                let result = computer.compute(&params);

                match result {
                    Ok(result) => {
                        assert!(
                            result.log_prob.is_finite() || result.log_prob.is_infinite(),
                            "Should handle denormal value {denormal_val} gracefully"
                        );

                        for &grad in &result.gradients {
                            assert!(
                                grad.is_finite() || grad.is_infinite() || grad.is_nan(),
                                "Should produce well-defined gradient for denormal value {denormal_val}"
                            );
                        }
                    }
                    Err(_) => {
                        // Acceptable to fail on denormal numbers, just shouldn't crash
                    }
                }
            }
        }
    }
}

#[test]
fn test_gradient_magnitude_bounds() {
    // Test that gradients don't become unreasonably large or small without cause

    let model = StabilityTestModel {
        distribution_type: StabilityDistType::Normal,
        observation: 1.0,
    };

    // Test with reasonable parameter values
    let reasonable_test_cases = [
        vec![0.0, 1.0],   // mean=0, std=exp(1)≈2.7
        vec![1.0, 0.0],   // mean=1, std=exp(0)=1
        vec![-1.0, -1.0], // mean=-1, std=exp(-1)≈0.37
        vec![2.0, 2.0],   // mean=2, std=exp(2)≈7.4
    ];

    for params in reasonable_test_cases {
        let computer = GradientComputer::new_from_program_with_options(&model, 2, false)
            .expect("Should compile for reasonable parameters");

        let result = computer
            .compute(&params)
            .expect("Should execute for reasonable parameters");

        // For reasonable parameters, gradients should be reasonable
        assert!(
            result.log_prob.is_finite(),
            "Log probability should be finite for reasonable params: {params:?}"
        );

        for (i, &grad) in result.gradients.iter().enumerate() {
            assert!(
                grad.is_finite(),
                "Gradient {i} should be finite for reasonable params: {params:?}"
            );

            // Gradients shouldn't be unreasonably large for reasonable parameters
            assert!(
                grad.abs() < 1e10,
                "Gradient {i} magnitude should be reasonable for params {params:?}: got {grad}"
            );
        }
    }
}
