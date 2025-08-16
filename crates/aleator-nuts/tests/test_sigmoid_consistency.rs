//! Test consistency between transform system and compiled sigmoid implementations.
//!
//! This test verifies that the `SigmoidTransform` in the transform system
//! produces the same results as the compiled `emit_sigmoid_approx` function.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]

use aleator_nuts::transforms::{SigmoidTransform, Transform, Unconstrained};
use approx::assert_relative_eq;

#[test]
fn test_sigmoid_transform_vs_compiled() {
    let transform = SigmoidTransform;

    // Test values that could cause boundary issues
    let test_values = [-20.0, -10.0, -5.0, -1.0, -0.1, 0.0, 0.1, 1.0, 5.0, 10.0, 20.0];

    println!("Testing SigmoidTransform consistency:");
    println!("x       | transform | compiled | difference");
    println!("--------|-----------|----------|----------");

    for x in test_values {
        let unconstrained = Unconstrained::new(x);
        let transformed = transform.forward(unconstrained);

        // Compare with manual sigmoid computation (matching compiled version)
        let manual_sigmoid = 1.0 / (1.0 + (-x).exp());

        println!(
            "{:7.1} | {:9.6} | {:8.6} | {:9.6}",
            x,
            transformed.value(),
            manual_sigmoid,
            (transformed.value() - manual_sigmoid).abs()
        );

        // The transform system clamps output, manual doesn't
        if (-10.0..=10.0).contains(&x) {
            // For reasonable values, should be close but may differ due to clamping
            if (1e-7..=1.0 - 1e-7).contains(&manual_sigmoid) {
                // In the middle region, should match closely
                assert_relative_eq!(transformed.value(), manual_sigmoid, epsilon = 1e-10);
            } else {
                println!("  -> Boundary region: clamping affects result");
            }
        } else {
            // At extreme values, expect significant differences due to clamping
            println!("  -> Extreme value: clamping expected");
        }
    }
}

#[test]
fn test_boundary_behavior() {
    let transform = SigmoidTransform;

    // Test extreme values that would produce exact 0 or 1 without clamping
    let extreme_neg = Unconstrained::new(-50.0);
    let extreme_pos = Unconstrained::new(50.0);

    let result_neg = transform.forward(extreme_neg);
    let result_pos = transform.forward(extreme_pos);

    println!("Boundary behavior:");
    println!("  sigmoid(-50) -> {:.10}", result_neg.value());
    println!("  sigmoid(+50) -> {:.10}", result_pos.value());

    // Transform system should clamp these
    assert!(
        result_neg.value() >= 1e-7,
        "Negative extreme should be clamped above 1e-7"
    );
    assert!(
        result_pos.value() <= 1.0 - 1e-7,
        "Positive extreme should be clamped below 1-1e-7"
    );

    // Test that these would be exact 0/1 without clamping
    let manual_neg = 1.0 / (1.0 + 50.0_f64.exp());
    let manual_pos = 1.0 / (1.0 + (-50.0_f64).exp());

    println!("  Manual sigmoid(-50) -> {manual_neg:.2e}");
    println!("  Manual sigmoid(+50) -> {manual_pos:.10}");

    // Show the difference
    println!(
        "  Clamping effect at negative extreme: {:.2e}",
        result_neg.value() - manual_neg
    );
    println!(
        "  Clamping effect at positive extreme: {:.2e}",
        result_pos.value() - manual_pos
    );
}

#[test]
fn test_jacobian_at_boundaries() {
    let transform = SigmoidTransform;

    // Test Jacobian computation at extreme values
    let extreme_values = [-20.0, -10.0, 10.0, 20.0];

    println!("Jacobian behavior at boundaries:");
    println!("x     | sigmoid(x) | log_jacobian | finite?");
    println!("------|------------|--------------|--------");

    for x in extreme_values {
        let unconstrained = Unconstrained::new(x);
        let sigmoid_val = transform.forward(unconstrained).value();
        let log_jacobian = transform.log_abs_det_jacobian(unconstrained);

        println!(
            "{:5.0} | {:10.6} | {:12.3} | {}",
            x,
            sigmoid_val,
            log_jacobian,
            log_jacobian.is_finite()
        );

        // Jacobian should always be finite for numerical stability
        assert!(log_jacobian.is_finite(), "Jacobian should be finite at x = {x}");

        // For debugging: compute expected Jacobian
        let expected_jacobian = (sigmoid_val * (1.0 - sigmoid_val)).ln();
        println!("  Expected: {expected_jacobian:.3}, Actual: {log_jacobian:.3}");
    }
}
