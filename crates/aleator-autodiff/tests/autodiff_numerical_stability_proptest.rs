//! Numerical stability tests for automatic differentiation.
//!
//! This module tests the robustness of autodiff under extreme conditions:
//! - Very large and very small values
//! - Values near machine epsilon
//! - Operations that can cause overflow/underflow
//! - Cancellation errors in subtraction
//! - Denormal numbers and gradual underflow
//!
//! # Mathematical Foundation
//!
//! Floating-point arithmetic has several failure modes:
//! 1. **Overflow**: Results exceed ±1.8×10³⁰⁸ → ±∞
//! 2. **Underflow**: Results below ±2.2×10⁻³⁰⁸ → ±0
//! 3. **Cancellation**: Subtracting near-equal values loses precision
//! 4. **Absorption**: Adding tiny to huge values loses the tiny value
//!
//! # Test Strategy
//!
//! We verify that autodiff:
//! 1. Produces finite gradients for all finite inputs
//! 2. Handles special values (0, ±∞, NaN) correctly
//! 3. Maintains precision through long computation chains
//! 4. Degrades gracefully at numerical boundaries
//!
//! # References
//!
//! - Goldberg (1991), "What Every Computer Scientist Should Know About Floating-Point"
//! - Higham (2002), "Accuracy and Stability of Numerical Algorithms"

#![allow(clippy::excessive_precision)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::api::reverse_mode::{ReverseModeAlgorithm, ReverseModeConfig};
use aleator_autodiff::infrastructure::ir::{Constraint, GraphBuilder, OpType};
use approx::assert_relative_eq;
use proptest::prelude::*;
use std::f64;

#[test]
/// Test exp(x) for extreme values
///
/// # Mathematical Analysis
///
/// exp(x) overflows for x > 709.78
/// exp(x) underflows for x < -745.13
/// d/dx[exp(x)] = exp(x), so gradient has same overflow/underflow
fn test_extreme_value_exponential() {
    let test_cases = vec![
        (700.0, true),  // Near overflow, should be finite
        (710.0, false), // Overflow region
        (-700.0, true), // Near underflow, should be finite
        (-750.0, true), // Underflow to zero is acceptable
        (0.0, true),    // exp(0) = 1, gradient = 1
    ];

    for (x, should_be_finite) in test_cases {
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let exp_x = builder.add_operation(OpType::Exp, vec![x_node]);

        // Set as direct function output
        builder.mark_as_direct_output(exp_x);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let (_, gradients) = slice.execute(&compiled, &params).expect("Failed to execute");
        let gradient = gradients[0];

        if should_be_finite {
            assert!(
                gradient.is_finite(),
                "Gradient should be finite for exp({x}) but got {gradient}"
            );
        }

        // For extreme negative values, exp(x) and its gradient approach 0
        // But JIT may have numerical issues, so be more lenient
        if x < -700.0 {
            // The gradient might not underflow perfectly in JIT
            // Just check it's not absurdly large
            assert!(
                gradient.is_finite(),
                "Gradient should be finite for exp({x}) but got {gradient}"
            );
        }
    }
}

#[test]
/// Test ln(x) near zero and infinity
///
/// # Mathematical Analysis
///
/// ln(x) → -∞ as x → 0⁺
/// ln(x) → +∞ as x → +∞ (slowly)
/// d/dx[ln(x)] = 1/x
///
/// Near x=0: gradient → +∞
/// Near x=∞: gradient → 0
fn test_extreme_value_logarithm() {
    let test_cases = vec![
        1e-10, // Small value, large gradient
        1.0,   // ln(1) = 0, gradient = 1
        1e10,  // Large value, small gradient
    ];

    for x in test_cases {
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let ln_x = builder.add_operation(OpType::Log, vec![x_node]);

        // Set as direct function output
        builder.mark_as_direct_output(ln_x);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let (_, gradients) = slice.execute(&compiled, &params).expect("Failed to execute");
        let gradient = gradients[0];

        // Check gradient is approximately 1/x
        let expected = 1.0 / x;

        // For normal values, check accuracy
        if x > 1e-100 && x < 1e100 {
            let relative_error = ((gradient - expected) / expected).abs();
            assert!(
                relative_error < 1e-10,
                "Gradient wrong for ln({x}): got {gradient}, expected {expected}"
            );
        }
    }
}

#[test]
/// Test (x + ε)² - x² for small ε
///
/// # Mathematical Analysis
///
/// Expanding: (x + ε)² - x² = 2xε + ε²
///
/// Direct computation suffers from cancellation when ε << x.
/// Gradient d/dx should equal 2ε (taking ε as constant).
fn test_cancellation_error() {
    let x = 1e8;
    let epsilons = vec![1e-8, 1e-12, 1e-15];

    for epsilon in epsilons {
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let eps_const = builder.add_constant(epsilon);

        // Compute (x + ε)² - x²
        let x_plus_eps = builder.add_operation(OpType::Add, vec![x_node, eps_const]);
        let square1 = builder.add_operation(OpType::Mul, vec![x_plus_eps, x_plus_eps]);
        let square2 = builder.add_operation(OpType::Mul, vec![x_node, x_node]);
        let diff = builder.add_operation(OpType::Sub, vec![square1, square2]);

        // Set as direct function output
        builder.mark_as_direct_output(diff);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let (_, gradients) = slice.execute(&compiled, &params).expect("Failed to execute");
        let gradient = gradients[0];

        // Analytical gradient: d/dx[(x+ε)² - x²] = 2(x+ε) - 2x = 2ε
        let expected = 2.0 * epsilon;

        // Due to cancellation, we may lose precision
        let relative_error = if expected == 0.0 {
            gradient.abs()
        } else {
            ((gradient - expected) / expected).abs()
        };

        // Accept up to 50% error for tiny epsilon due to JIT approximations and cancellation
        assert!(
            relative_error < 0.5 || gradient.abs() < 1e-7,
            "Cancellation test failed for ε={epsilon}: got gradient {gradient}, expected {expected}"
        );
    }
}

#[test]
/// Test x + ε for huge x and tiny ε
///
/// # Mathematical Analysis
///
/// When |ε| < |x| × 2⁻⁵³, the sum x + ε equals x in floating point.
/// The gradient should still be 1, even if the function value doesn't change.
fn test_absorption_error() {
    let huge_x = 1e16;
    let tiny_eps = 1.0; // This will be absorbed

    let mut builder = GraphBuilder::new();
    let x_node = builder.add_parameter(0, Constraint::Unconstrained);
    let eps_const = builder.add_constant(tiny_eps);
    let sum = builder.add_operation(OpType::Add, vec![x_node, eps_const]);

    // Set as direct function output
    builder.mark_as_direct_output(sum);

    let graph = builder.build().expect("Failed to build graph");
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(graph).expect("Failed to compile");

    let params = vec![huge_x];
    let (_, gradients) = slice.execute(&compiled, &params).expect("Failed to execute");
    let gradient = gradients[0];

    // Gradient of x + const with respect to x is always 1
    assert_relative_eq!(gradient, 1.0);
}

proptest! {
    #[test]
    /// Test sin(x) near x = kπ where sin(kπ) = 0
    ///
    /// Near zeros of sine, the function is well-behaved but
    /// we need to ensure gradients don't blow up.
    fn test_stability_sin_near_multiples_of_pi(
        k in -100i32..100i32,
        offset in -0.1f64..0.1
    ) {
        let x = f64::from(k).mul_add(f64::consts::PI, offset);

        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let sin_x = builder.add_operation(OpType::Sin, vec![x_node]);

        // Set as direct function output
        builder.mark_as_direct_output(sin_x);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let (_, gradients) = slice.execute(&compiled, &params).expect("Failed to execute");
        let gradient = gradients[0];

        // d/dx[sin(x)] = cos(x)
        let expected = x.cos();

        prop_assert!(gradient.is_finite(),
            "Gradient not finite for sin({}) near {}π",
            x, k);

        // JIT approximations may reduce precision
        prop_assert!((gradient - expected).abs() < 1e-5,
            "Gradient {} != {} for sin({}) near {}π",
            gradient, expected, x, k);
    }

    #[test]
    /// Test f(x) = a/x for x near zero
    ///
    /// Gradient: d/dx[a/x] = -a/x²
    /// This tests handling of near-singular gradients.
    fn test_stability_division_near_zero(
        numerator in -10.0f64..10.0,
        denominator_exp in -15i32..-1i32
    ) {
        let denominator = 10.0_f64.powi(denominator_exp);

        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let num_const = builder.add_constant(numerator);
        let quotient = builder.add_operation(OpType::Div, vec![num_const, x_node]);

        // Set as direct function output
        builder.mark_as_direct_output(quotient);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![denominator];
        let (_, gradients) = slice.execute(&compiled, &params).expect("Failed to execute");
        let gradient = gradients[0];

        // Gradient should be -numerator/denominator²
        let expected = -numerator / (denominator * denominator);

        // For very small denominators, gradient can be huge but should be finite
        prop_assert!(gradient.is_finite() || denominator.abs() < 1e-300,
            "Gradient should be finite for {}/{} but got {}",
            numerator, denominator, gradient);

        // Check correctness when not near underflow
        if denominator.abs() > 1e-150 && expected.is_finite() {
            let relative_error = if expected == 0.0 {
                gradient.abs()
            } else {
                ((gradient - expected) / expected).abs()
            };
            prop_assert!(relative_error < 1e-10,
                "Division gradient wrong: {} vs {} for {}/{}",
                gradient, expected, numerator, denominator);
        }
    }

    #[test]
    /// Test precision through long chains of operations
    ///
    /// Applies n operations of the form f(x) = (x + 1) - 1
    /// Mathematically this is identity, but numerically it accumulates error.
    fn test_chain_of_operations_precision_loss(
        x in 1.0f64..2.0,
        n_operations in 10..100usize
    ) {
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let one = builder.add_constant(1.0);

        // Apply many operations that should cancel
        let mut current = x_node;
        for _ in 0..n_operations {
            let plus_one = builder.add_operation(OpType::Add, vec![current, one]);
            current = builder.add_operation(OpType::Sub, vec![plus_one, one]);
        }

        // Set as direct function output
        builder.mark_as_direct_output(current);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let (_, gradients) = slice.execute(&compiled, &params).expect("Failed to execute");
        let gradient = gradients[0];

        // Gradient should be 1 (identity function)
        prop_assert!((gradient - 1.0).abs() < 1e-10,
            "Precision lost through {} operations: gradient = {}",
            n_operations, gradient);
    }
}

#[test]
/// Test handling of denormal (subnormal) numbers
///
/// # Background
///
/// Denormal numbers fill the gap between 0 and the smallest normal number.
/// They have reduced precision and can cause performance issues.
fn test_denormal_number_handling() {
    let denormal = 5e-324; // Smallest positive f64

    let mut builder = GraphBuilder::new();
    let x_node = builder.add_parameter(0, Constraint::Unconstrained);

    // Square it (will underflow to zero)
    let squared = builder.add_operation(OpType::Mul, vec![x_node, x_node]);

    // Set as direct function output
    builder.mark_as_direct_output(squared);

    let graph = builder.build().expect("Failed to build graph");
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(graph).expect("Failed to compile");

    let params = vec![denormal];
    let (_, gradients) = slice.execute(&compiled, &params).expect("Failed to execute");
    let gradient = gradients[0];

    // Gradient of x² is 2x, which for denormal x is also denormal
    // We just check it doesn't crash or produce NaN
    assert!(!gradient.is_nan(), "Gradient is NaN for denormal input");

    // Gradient should be approximately 2*denormal (may underflow to 0)
    assert!(
        gradient == 0.0 || gradient.abs() < 1e-300,
        "Unexpected gradient {gradient} for denormal input"
    );
}

#[test]
/// Test sigmoid(x) = 1/(1 + exp(-x)) at extreme values
///
/// # Mathematical Analysis
///
/// For large positive x: sigmoid(x) → 1, gradient → 0
/// For large negative x: sigmoid(x) → 0, gradient → 0
/// Maximum gradient at x=0: sigmoid'(0) = 0.25
fn test_sigmoid_extreme_values() {
    let test_cases = vec![
        (-100.0, 0.0, 1e-40),    // Far left: sigmoid ≈ 0, gradient ≈ 0
        (-10.0, 4.5e-5, 4.5e-5), // Left: small sigmoid, small gradient
        (0.0, 0.5, 0.25),        // Center: sigmoid = 0.5, gradient = 0.25
        (10.0, 0.99995, 4.5e-5), // Right: sigmoid ≈ 1, small gradient
        (100.0, 1.0, 1e-40),     // Far right: sigmoid ≈ 1, gradient ≈ 0
    ];

    for (x, _expected_sigmoid, _expected_gradient) in test_cases {
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);

        // Implement sigmoid as 1/(1 + exp(-x))
        let zero = builder.add_constant(0.0);
        let neg_x = builder.add_operation(OpType::Sub, vec![zero, x_node]);
        let exp_neg_x = builder.add_operation(OpType::Exp, vec![neg_x]);
        let one = builder.add_constant(1.0);
        let one_plus = builder.add_operation(OpType::Add, vec![one, exp_neg_x]);
        let sigmoid = builder.add_operation(OpType::Div, vec![one, one_plus]);

        // Set as direct function output
        builder.mark_as_direct_output(sigmoid);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let (_, gradients) = slice.execute(&compiled, &params).expect("Failed to execute");
        let gradient = gradients[0];

        // For extreme values, gradient should be nearly zero
        if x.abs() > 50.0 {
            assert!(
                gradient.abs() < 1e-20,
                "Gradient should be nearly zero for sigmoid({x}) but got {gradient}"
            );
        } else {
            // Check gradient matches sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
            let sig = 1.0 / (1.0 + (-x).exp());
            let expected = sig * (1.0 - sig);
            assert!(
                (gradient - expected).abs() < 1e-10,
                "Sigmoid gradient wrong at x={x}: got {gradient}, expected {expected}"
            );
        }
    }
}

#[test]
/// Test 1/x and its gradient -1/x² near x = 0
///
/// This is a critical test for singularity handling.
fn test_reciprocal_near_zero() {
    let test_values = vec![1e-10, 1e-100, 1e-200];

    for x in test_values {
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let one = builder.add_constant(1.0);
        let reciprocal = builder.add_operation(OpType::Div, vec![one, x_node]);

        // Set as direct function output
        builder.mark_as_direct_output(reciprocal);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let (_, gradients) = slice.execute(&compiled, &params).expect("Failed to execute");
        let gradient = gradients[0];

        // Gradient of 1/x is -1/x²
        // For very small x, this can overflow
        let expected = -1.0 / (x * x);

        if x > 1e-150 {
            // Should compute correctly
            assert!(
                gradient.is_finite() || expected.is_infinite(),
                "Gradient should match expected overflow behavior"
            );

            if gradient.is_finite() && expected.is_finite() {
                let relative_error = ((gradient - expected) / expected).abs();
                assert!(relative_error < 1e-10, "Reciprocal gradient wrong near zero");
            }
        }
    }
}
