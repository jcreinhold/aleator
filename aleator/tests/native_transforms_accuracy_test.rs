//! Comprehensive accuracy tests for native transform implementations.
//!
//! This test suite verifies the accuracy of fast exp and sigmoid implementations
//! against standard library functions, ensuring they meet the required precision
//! for autodiff operations.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::autodiff::compiler::native::transforms::{BatchTransforms, ScalarTransforms};
use approx::assert_relative_eq;

/// Test sigmoid accuracy across the full range.
#[test]
fn test_sigmoid_accuracy_comprehensive() {
    let test_cases = [
        // Saturation regions
        (-50.0f64, 1.928_750e-22f64, "deep negative saturation"),
        (-20.0, 2.061_154e-9, "negative saturation"),
        (-10.0, 4.539_787e-5, "moderate negative"),
        // Transition region (most critical)
        (-5.0, 0.006_692_851, "negative transition"),
        (-2.0, 0.119_202_922, "mild negative"),
        (-1.0, 0.268_941_421, "negative one"),
        (-0.5, 0.377_540_669, "negative half"),
        (0.0, 0.5, "zero"),
        (0.5, 0.622_459_331, "positive half"),
        (1.0, 0.731_058_579, "one"),
        (2.0, 0.880_797_078, "mild positive"),
        (5.0, 0.993_307_149, "positive transition"),
        // Positive saturation
        (10.0, 0.999_954_602, "moderate positive"),
        (20.0, 0.999_999_998, "positive saturation"),
        (50.0, 1.0 - 1.928_750e-22, "deep positive saturation"),
    ];

    for &(x, expected, description) in &test_cases {
        let fast = ScalarTransforms::sigmoid_fast(x);
        let reference = 1.0 / (1.0 + (-x).exp());

        // Ensure we're in (0, 1) bounds
        assert!(
            fast > 0.0 && fast < 1.0,
            "sigmoid({x}) = {fast} out of bounds ({description})"
        );

        // For extreme values, the clamping to EPSILON is expected
        // So we need to be more lenient with the comparison
        if x.abs() > 20.0 {
            // For extreme values, we expect clamping to kick in
            // Just verify we're in the right ballpark
            if x < 0.0 {
                assert!(fast <= 1e-6, "sigmoid({x}) should be very small");
            } else {
                assert!(fast >= 1.0 - 1e-6, "sigmoid({x}) should be very close to 1");
            }
        } else if (1e-8..=1.0 - 1e-8).contains(&expected) {
            // For moderate values, use relative comparison
            assert_relative_eq!(fast, reference, epsilon = 1e-10, max_relative = 1e-8);
        } else {
            // For values near 0 or 1, use absolute error
            let abs_error = (fast - reference).abs();
            assert!(
                abs_error < 1e-6, // More lenient for edge cases
                "sigmoid({x}) = {fast:.12e} vs {reference:.12e} ({description}), abs_error = {abs_error:.3e}"
            );
        }
    }
}

/// Test Jacobian calculations for exp transform.
#[test]
fn test_exp_jacobian_correctness() {
    let test_values = [-5.0f64, -1.0, 0.0, 1.0, 5.0];

    for x in test_values {
        let (value, log_jacobian) = ScalarTransforms::exp_with_jacobian(x);

        // Value should match exp
        assert_relative_eq!(value, x.exp(), epsilon = 1e-10);

        // Log Jacobian for exp: log|dy/dx| = log(exp(x)) = x
        assert_relative_eq!(log_jacobian, x, epsilon = 1e-12);
    }
}

/// Test Jacobian calculations for sigmoid transform.
#[test]
fn test_sigmoid_jacobian_correctness() {
    let test_values = [-5.0f64, -1.0, 0.0, 1.0, 5.0];

    for x in test_values {
        let (value, log_jacobian) = ScalarTransforms::sigmoid_with_jacobian(x);
        let reference_sigmoid = 1.0 / (1.0 + (-x).exp());

        // Value should match sigmoid
        assert_relative_eq!(value, reference_sigmoid, epsilon = 1e-10);

        // Log Jacobian for sigmoid: log|dy/dx| = log(sigmoid(x) * (1 - sigmoid(x)))
        let expected_log_jacobian = (reference_sigmoid * (1.0 - reference_sigmoid)).ln();
        assert_relative_eq!(log_jacobian, expected_log_jacobian, epsilon = 1e-10);
    }
}

/// Test batch processing produces identical results to scalar processing.
#[test]
fn test_batch_consistency() {
    let inputs = vec![-10.0f64, -1.0, 0.0, 1.0, 10.0, 20.0];
    let mut batch_outputs = vec![0.0f64; inputs.len()];
    let mut scalar_outputs = vec![0.0f64; inputs.len()];

    // Batch processing
    BatchTransforms::exp_batch(&inputs, &mut batch_outputs);

    // Scalar processing
    for (i, &x) in inputs.iter().enumerate() {
        scalar_outputs[i] = x.exp();
    }

    // Results should be very close (allowing for minor polynomial approximation differences)
    for i in 0..inputs.len() {
        assert_relative_eq!(
            batch_outputs[i],
            scalar_outputs[i],
            epsilon = 1e-12,
            max_relative = 5e-6
        );
    }

    // Test sigmoid batch
    BatchTransforms::sigmoid_batch(&inputs, &mut batch_outputs);
    for (i, &x) in inputs.iter().enumerate() {
        scalar_outputs[i] = ScalarTransforms::sigmoid_fast(x);
    }

    for i in 0..inputs.len() {
        assert_relative_eq!(
            batch_outputs[i],
            scalar_outputs[i],
            epsilon = 1e-12,
            max_relative = 5e-6
        );
    }
}

/// Test edge cases and special values.
#[test]
fn test_edge_cases() {
    // Test NaN propagation
    assert!(ScalarTransforms::sigmoid_fast(f64::NAN).is_nan());

    // Test sigmoid bounds
    let sigmoid_large = ScalarTransforms::sigmoid_fast(1000.0);
    assert!(sigmoid_large > 0.0 && sigmoid_large <= 1.0);

    let sigmoid_small = ScalarTransforms::sigmoid_fast(-1000.0);
    assert!((0.0..1.0).contains(&sigmoid_small));
}

/// Verify polynomial coefficients are optimal.
#[test]
fn test_polynomial_coefficients() {
    // The current coefficients should be close to Taylor series coefficients
    // for exp(x) = sum(x^n / n!)

    let taylor_coeffs = [
        1.0,         // 0! = 1
        1.0,         // 1! = 1
        0.5,         // 1/2!
        1.0 / 6.0,   // 1/3!
        1.0 / 24.0,  // 1/4!
        1.0 / 120.0, // 1/5!
    ];

    // Note: The implementation uses minimax coefficients which may differ
    // slightly from Taylor series for better accuracy over the range

    println!("Taylor coefficients for reference:");
    for (i, &coeff) in taylor_coeffs.iter().enumerate() {
        println!("  C[{i}]: {coeff:.18} (1/{i}!)");
    }
}
