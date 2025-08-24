//! Test that Jacobian adjustments are correctly applied for constrained distributions.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::{beta, normal};
use aleator_autodiff::api::values::TrackedValue;
use aleator_core::{ContextError, Program, auto};
use aleator_linalg::ParameterVector;
use aleator_nuts::LogProbabilityModel;
use aleator_nuts::NUTSAutodiffAdapter;
use aleator_nuts::dynamics::{SigmoidTransform, Transform, Unconstrained};

/// Simple Beta model for testing Jacobian adjustment.
#[derive(Clone)]
struct SimpleBetaModel;

impl Program<GradientContext> for SimpleBetaModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Just a Beta(2, 2) prior
        let theta = ctx.sample(auto(), &beta(2.0, 2.0))?;
        Ok(theta)
    }
}

/// Simple Normal model for comparison (no adjustment needed).
#[derive(Clone)]
struct SimpleNormalModel;

impl Program<GradientContext> for SimpleNormalModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Just a Normal(0, 1) prior
        let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;
        Ok(mu)
    }
}

#[test]
fn test_jacobian_adjustment_applied() {
    println!("\n=== Testing Jacobian Adjustment for Constrained Distributions ===\n");

    // Test Beta model
    let beta_model = SimpleBetaModel;
    let beta_adapter = NUTSAutodiffAdapter::new(beta_model, 1);

    // Test Normal model
    let normal_model = SimpleNormalModel;
    let normal_adapter = NUTSAutodiffAdapter::new(normal_model, 1);

    // Test at x = 0 (transformed to y = 0.5 for Beta)
    let x = 0.0f64;
    let params = ParameterVector::from_slice(&[x]);

    println!("Testing at unconstrained value x = {x}");

    // Beta model evaluation
    let (beta_log_prob, beta_gradient) = beta_adapter
        .log_prob_and_gradient(&params)
        .expect("Beta evaluation should succeed");

    println!("Beta model:");
    println!(
        "  Constrained value: {}",
        SigmoidTransform.forward(Unconstrained::new(x)).value()
    );
    println!("  Log probability: {beta_log_prob:.6}");
    println!("  Gradient: {:.6}", beta_gradient.as_slice()[0]);

    // Normal model evaluation
    let (normal_log_prob, normal_gradient) = normal_adapter
        .log_prob_and_gradient(&params)
        .expect("Normal evaluation should succeed");

    println!("\nNormal model:");
    println!("  Log probability: {normal_log_prob:.6}");
    println!("  Gradient: {:.6}", normal_gradient.as_slice()[0]);

    // Manually compute expected Beta log probability with Jacobian
    let sigmoid = SigmoidTransform;
    let y = sigmoid.forward(Unconstrained::new(x)).value();

    // Beta(2,2) log PDF: log(y) + log(1-y) + const
    let log_beta_fn = |y: f64| (2.0f64 - 1.0f64).mul_add(y.ln(), (2.0f64 - 1.0f64) * (1.0f64 - y).ln());
    let log_beta_const = -aleator_core::math::log_beta(2.0, 2.0);
    let expected_log_prob_constrained = log_beta_fn(y) + log_beta_const;

    // Add Jacobian adjustment: log|dy/dx| = log(y) + log(1-y)
    let log_jacobian = sigmoid.log_abs_det_jacobian(Unconstrained::new(x));
    let expected_log_prob_with_jacobian = expected_log_prob_constrained + log_jacobian;

    println!("\nManual calculation for Beta:");
    println!("  Log PDF in constrained space: {expected_log_prob_constrained:.6}");
    println!("  Log Jacobian adjustment: {log_jacobian:.6}");
    println!("  Total expected log prob: {expected_log_prob_with_jacobian:.6}");

    // Verify that the autodiff system is applying the Jacobian adjustment
    let error = (beta_log_prob - expected_log_prob_with_jacobian).abs();
    println!("  Error from expected: {error:.2e}");

    // The error should be small (accounting for JIT approximations)
    assert!(
        error < 1e-3,
        "Jacobian adjustment not correctly applied! Error: {error}"
    );

    // Test gradient at different points
    println!("\n--- Gradient Tests at Multiple Points ---");

    for test_x in [-2.0f64, -1.0, 0.0, 1.0, 2.0] {
        let test_params = ParameterVector::from_slice(&[test_x]);
        let (_, grad) = beta_adapter
            .log_prob_and_gradient(&test_params)
            .expect("Evaluation should succeed");

        let y = sigmoid.forward(Unconstrained::new(test_x)).value();

        // Numerical gradient check
        let h = 1e-8f64;
        let params_plus = ParameterVector::from_slice(&[test_x + h]);
        let params_minus = ParameterVector::from_slice(&[test_x - h]);
        let (log_p_plus, _) = beta_adapter.log_prob_and_gradient(&params_plus).unwrap();
        let (log_p_minus, _) = beta_adapter.log_prob_and_gradient(&params_minus).unwrap();
        let numerical_grad = (log_p_plus - log_p_minus) / (2.0 * h);

        println!("\nx = {test_x:5.2} → y = {y:.4}:");
        println!("  Analytical gradient: {:8.4}", grad.as_slice()[0]);
        println!("  Numerical gradient:  {numerical_grad:8.4}");
        println!("  Error: {:.2e}", (grad.as_slice()[0] - numerical_grad).abs());

        // Gradient should match numerical gradient
        assert!(
            (grad.as_slice()[0] - numerical_grad).abs() < 1e-3,
            "Gradient mismatch at x={test_x}"
        );
    }

    println!("\n✓ All Jacobian adjustment tests passed!");
}

#[test]
fn test_gamma_jacobian_adjustment() {
    use aleator_autodiff::api::distributions::gamma;

    println!("\n=== Testing Jacobian Adjustment for Gamma Distribution ===\n");

    #[derive(Clone)]
    struct SimpleGammaModel;

    impl Program<GradientContext> for SimpleGammaModel {
        type Output = TrackedValue;

        fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
            // Gamma(2, 1) prior
            let x = ctx.sample(auto(), &gamma(2.0, 1.0))?;
            Ok(x)
        }
    }

    let gamma_model = SimpleGammaModel;
    let gamma_adapter = NUTSAutodiffAdapter::new(gamma_model, 1);

    // Test at different unconstrained values
    for unconstrained_x in [-2.0f64, -1.0, 0.0, 1.0, 2.0] {
        let params = ParameterVector::from_slice(&[unconstrained_x]);
        let (log_prob, gradient) = gamma_adapter
            .log_prob_and_gradient(&params)
            .expect("Gamma evaluation should succeed");

        // Transform to constrained space: y = exp(x)
        let constrained_y = unconstrained_x.exp();

        println!("x = {unconstrained_x:5.2} → y = {constrained_y:.4}:");
        println!("  Log probability: {log_prob:.6}");
        println!("  Gradient: {:.6}", gradient.as_slice()[0]);

        // Numerical gradient check
        let h = 1e-8f64;
        let params_plus = ParameterVector::from_slice(&[unconstrained_x + h]);
        let params_minus = ParameterVector::from_slice(&[unconstrained_x - h]);
        let (log_p_plus, _) = gamma_adapter.log_prob_and_gradient(&params_plus).unwrap();
        let (log_p_minus, _) = gamma_adapter.log_prob_and_gradient(&params_minus).unwrap();
        let numerical_grad = (log_p_plus - log_p_minus) / (2.0 * h);

        println!("  Numerical gradient: {numerical_grad:.6}");
        println!("  Error: {:.2e}", (gradient.as_slice()[0] - numerical_grad).abs());

        // Gradient should match numerical gradient
        assert!(
            (gradient.as_slice()[0] - numerical_grad).abs() < 1e-3,
            "Gamma gradient mismatch at x={unconstrained_x}"
        );
    }

    println!("\n✓ Gamma Jacobian adjustment tests passed!");
}
