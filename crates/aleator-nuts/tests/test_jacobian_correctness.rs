//! Test Jacobian computation correctness for parameter transforms.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]

use aleator_nuts::transforms::{SigmoidTransform, Transform, Unconstrained};
use approx::assert_relative_eq;

#[test]
fn test_sigmoid_jacobian_analytical() {
    let transform = SigmoidTransform;

    println!("Testing Sigmoid Transform Jacobian Correctness:");
    println!("x      | y=sigmoid(x) | dy/dx      | log|dy/dx| | computed   | difference");
    println!("-------|--------------|------------|-----------|------------|----------");

    let test_points = [-5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0];

    for x in test_points {
        let unconstrained = Unconstrained::new(x);
        let y = transform.forward(unconstrained).value();

        // Analytical derivative: dy/dx = y(1-y)
        let dy_dx = y * (1.0 - y);
        let analytical_log_jacobian = dy_dx.ln();

        // Computed log jacobian from transform
        let computed_log_jacobian = transform.log_abs_det_jacobian(unconstrained);

        let difference = (analytical_log_jacobian - computed_log_jacobian).abs();

        println!(
            "{x:6.1} | {y:12.6} | {dy_dx:10.6} | {analytical_log_jacobian:9.4} | {computed_log_jacobian:10.4} | {difference:10.6}"
        );

        // They should match closely
        assert_relative_eq!(analytical_log_jacobian, computed_log_jacobian, epsilon = 1e-10);
    }
}

#[test]
fn test_jacobian_numerical_stability() {
    let transform = SigmoidTransform;

    // Test extreme values where numerical issues might occur
    let extreme_values = [-20.0, -10.0, 10.0, 20.0];

    println!("\nTesting Jacobian numerical stability:");
    println!("x     | y         | log|J|    | finite?");
    println!("------|-----------|-----------|--------");

    for x in extreme_values {
        let unconstrained = Unconstrained::new(x);
        let y = transform.forward(unconstrained).value();
        let log_jacobian = transform.log_abs_det_jacobian(unconstrained);

        println!(
            "{:5.0} | {:9.6} | {:9.3} | {}",
            x,
            y,
            log_jacobian,
            log_jacobian.is_finite()
        );

        // Jacobian should always be finite for numerical stability
        assert!(log_jacobian.is_finite(), "Jacobian should be finite at x = {x}");

        // For extreme values, check if clamping affects the result properly
        if x <= -10.0 {
            // y should be close to but not exactly 0
            assert!(y > 0.0, "y should be > 0 at x = {x}");
            assert!(y < 0.1, "y should be small at x = {x}");
        } else if x >= 10.0 {
            // y should be close to but not exactly 1
            assert!(y < 1.0, "y should be < 1 at x = {x}");
            assert!(y > 0.9, "y should be large at x = {x}");
        }
    }
}

#[test]
fn test_jacobian_sign_convention() {
    // Test that we're using the correct sign convention for NUTS
    // NUTS typically needs log|∂constrained/∂unconstrained| for the forward transform

    let transform = SigmoidTransform;

    // At x = 0, sigmoid(0) = 0.5, and derivative = 0.5 * 0.5 = 0.25
    let x = 0.0;
    let unconstrained = Unconstrained::new(x);
    let y = transform.forward(unconstrained).value();
    let log_jacobian = transform.log_abs_det_jacobian(unconstrained);

    // Expected: y = 0.5, dy/dx = 0.25, log(0.25) = log(1/4) ≈ -1.386
    let expected_y = 0.5_f64;
    let expected_derivative = 0.25_f64;
    let expected_log_jacobian = expected_derivative.ln();

    println!("\nJacobian sign convention test:");
    println!("  x = {x}");
    println!("  y = sigmoid(x) = {y:.6}");
    println!("  dy/dx = y(1-y) = {:.6}", y * (1.0 - y));
    println!("  log|dy/dx| = {log_jacobian:.6}");
    println!("  expected log|dy/dx| = {expected_log_jacobian:.6}");

    assert_relative_eq!(y, expected_y, epsilon = 1e-10);
    assert_relative_eq!(log_jacobian, expected_log_jacobian, epsilon = 1e-10);

    // Jacobian should be negative at x=0 since dy/dx = 0.25 < 1
    assert!(
        log_jacobian < 0.0,
        "log jacobian should be negative when derivative < 1"
    );
}

#[test]
fn test_beta_posterior_bias_investigation() {
    // Investigate if Jacobian computation could cause the bias we observed
    // Beta(9,5) should have mean = 9/14 ≈ 0.6429
    // But we're getting empirical mean ≈ 0.7969

    println!("\nInvestigating Beta posterior bias:");

    // Test a range of values around the expected posterior mean
    let test_range = [0.5, 0.55, 0.6, 0.6429, 0.65, 0.7, 0.75, 0.8];

    println!("constrained | unconstrained | log_jacobian | bias_effect");
    println!("------------|---------------|--------------|------------");

    let transform = SigmoidTransform;

    for theta in test_range {
        // Transform to unconstrained space
        let constrained = aleator_nuts::transforms::Constrained::new(theta);
        let unconstrained = transform.inverse(constrained);

        // Get jacobian adjustment
        let log_jacobian = transform.log_abs_det_jacobian(unconstrained);

        // The bias effect: larger jacobian means higher density in this region
        println!(
            "{:11.4} | {:13.4} | {:12.4} | {:11.4}",
            theta,
            unconstrained.value(),
            log_jacobian,
            log_jacobian.exp()
        );
    }

    println!("\nNote: Higher exp(log_jacobian) means NUTS spends more time in that region");
    println!("This could explain bias toward higher values if jacobian is larger there");
}
