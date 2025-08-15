//! Test log-gamma function accuracy for mathematical correctness.
//!
//! This test validates that our custom log-gamma implementation produces
//! mathematically correct results for the values used in Beta and Gamma distributions.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::gamma;
use aleator::autodiff::api::values::Value;
use aleator::linalg::ParameterVector;
use aleator::nuts::LogProbabilityModel;
use aleator::nuts::NUTSAutodiffAdapter;
use aleator_core::{ContextError, Program, auto};

/// Test program that just computes log(Γ(x)) for different values
#[derive(Clone)]
struct LogGammaTest {
    x: f64,
}

impl Program<GradientContext> for LogGammaTest {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Value, ContextError> {
        // Use Gamma(x, 1) which has log PDF: (x-1)*log(y) - y - log(Γ(x))
        // To isolate log(Γ(x)), we set y=1 and extract from log PDF
        let y = ctx.sample(auto(), &gamma(self.x, 1.0))?;
        Ok(y)
    }
}

#[test]
fn test_log_gamma_known_values() {
    println!("\n=== Testing Log-Gamma Function Accuracy ===\n");

    // Test known values: log(Γ(n)) = log((n-1)!) for positive integers
    let test_cases = vec![
        (1.0, 0.0),                    // log(Γ(1)) = log(0!) = log(1) = 0
        (2.0, 0.0),                    // log(Γ(2)) = log(1!) = log(1) = 0
        (3.0, std::f64::consts::LN_2), // log(Γ(3)) = log(2!) = log(2) ≈ 0.693147
        (4.0, 1.791_759_469_228_055),  // log(Γ(4)) = log(3!) = log(6) ≈ 1.791759
        (5.0, 3.178_053_830_347_945),  // log(Γ(5)) = log(4!) = log(24) ≈ 3.178054
        (6.0, 4.787_491_742_782_046),  // log(Γ(6)) = log(5!) = log(120) ≈ 4.787492
    ];

    for (x, expected_log_gamma) in test_cases {
        println!("Testing log(Γ({x:.1})) should be {expected_log_gamma:.6}");

        // Use the compiled log-gamma by testing Gamma(x, 1) at y = 1
        // Gamma(x, 1) log PDF at y=1: (x-1)*log(1) - 1 - log(Γ(x)) = -1 - log(Γ(x))
        // So log(Γ(x)) = -1 - log_pdf

        let model = LogGammaTest { x };
        let adapter = NUTSAutodiffAdapter::new(model, 1);

        // Test at unconstrained value 0 (which maps to constrained value 1)
        let params = ParameterVector::from_slice(&[0.0]);
        let (log_prob, _gradient) = adapter
            .log_prob_and_gradient(&params)
            .expect("Evaluation should succeed");

        // For Gamma(x, 1) prior at y=1: log_prob = (x-1)*0 - 1 - log(Γ(x)) = -1 - log(Γ(x))
        let computed_log_gamma = -1.0 - log_prob;
        let error = (computed_log_gamma - expected_log_gamma).abs();

        println!("  Computed log(Γ({x:.1})) = {computed_log_gamma:.6}");
        println!("  Expected log(Γ({x:.1})) = {expected_log_gamma:.6}");
        println!("  Error: {error:.2e}");

        // Should be accurate to within 1e-6 for our use case
        assert!(error < 1e-6, "log(Γ({x:.1})) accuracy too low! Error: {error:.2e}");

        println!("  ✓ log(Γ({x:.1})) test passed\n");
    }

    println!("✓ All log-gamma accuracy tests passed!");
}

#[test]
fn test_gamma_distribution_mathematical_correctness() {
    println!("\n=== Testing Gamma Distribution Mathematical Correctness ===\n");

    // Test Gamma(2, 1) at various points to ensure our log-gamma is working
    // correctly in the context of actual distributions

    #[derive(Clone)]
    struct GammaModel;

    impl Program<GradientContext> for GammaModel {
        type Output = Value;

        fn run(&self, ctx: &mut GradientContext) -> Result<Value, ContextError> {
            let x = ctx.sample(auto(), &gamma(2.0, 1.0))?;
            Ok(x)
        }
    }

    let model = GammaModel;
    let adapter = NUTSAutodiffAdapter::new(model, 1);

    // Test points where we can manually verify the computation
    let test_points: Vec<(f64, f64)> = vec![
        (0.0, 1.0),                    // unconstrained 0 -> constrained 1
        (std::f64::consts::LN_2, 2.0), // unconstrained ln(2) -> constrained 2
        (1.098_612, 3.0),              // unconstrained ln(3) -> constrained 3
    ];

    for (unconstrained_x, constrained_y) in test_points {
        let params = ParameterVector::from_slice(&[unconstrained_x]);
        let (log_prob, gradient) = adapter
            .log_prob_and_gradient(&params)
            .expect("Evaluation should succeed");

        // Manual computation for Gamma(2, 1) at y:
        // log PDF = (2-1)*log(y) - 1*y - log(Γ(2)) + log(Jacobian)
        // log(Γ(2)) = 0 (since Γ(2) = 1! = 1)
        // Jacobian for exp transform: log|dy/dx| = log(y) = x (unconstrained)
        let expected_log_pdf = (2.0f64 - 1.0f64).mul_add(constrained_y.ln(), -(1.0f64 * constrained_y)) - 0.0f64;
        let expected_log_jacobian = unconstrained_x; // For exp transform, log|dy/dx| = x
        let expected_total = expected_log_pdf + expected_log_jacobian;

        let error = (log_prob - expected_total).abs();

        println!("Testing Gamma(2,1) at unconstrained x = {unconstrained_x:.6} (y = {constrained_y:.6}):");
        println!("  Computed log prob: {log_prob:.6}");
        println!("  Expected log prob: {expected_total:.6}");
        println!("  Error: {error:.2e}");
        println!("  Gradient: {:.6}", gradient.as_slice()[0]);

        assert!(
            error < 1e-5,
            "Gamma distribution mathematical correctness failed at y={constrained_y:.1}! Error: {error:.2e}"
        );

        println!("  ✓ Gamma(2,1) test at y={constrained_y:.1} passed\n");
    }

    println!("✓ All Gamma distribution mathematical correctness tests passed!");
}
