//! Test if log approximation is causing the error

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::compiler::{DifferentiationAlgorithm, ReverseModeAlgorithm, ReverseModeConfig};
use aleator::nuts::integration::program_recorder::record_program_to_graph as record_program_to_trace;
use aleator_core::{ContextError, Program};

/// Model with specific sigma values to test log approximation
#[derive(Clone)]
struct TestSigma {
    sigma: f64,
}

impl Program<GradientContext> for TestSigma {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Single parameter with N(0, sigma) prior
        let _x = ctx.sample("x", &normal(0.0, self.sigma))?;
        Ok(0.0)
    }
}

#[test]
fn test_log_approximation_error() {
    println!("\n=== Testing Log Approximation Error ===\n");

    // Test different sigma values
    let test_cases = vec![
        (1.0, "Unity (should be exact)"),
        (std::f64::consts::E.sqrt(), "sqrt(e) = exp(0.5)"),
        (2.0, "2.0"),
        (0.5, "0.5"),
        (10.0, "10.0"),
    ];

    for (sigma, desc) in test_cases {
        let model = TestSigma { sigma };
        let trace = record_program_to_trace(&model).expect("Failed to trace");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(trace).expect("Failed to compile");

        let x = 1.0;
        let (log_prob, _) = compiled.compute(&[x]);

        // Expected log probability for x ~ N(0, sigma)
        let expected = 0.5f64.mul_add(
            -(2.0 * std::f64::consts::PI).ln(),
            (-0.5 * (x / sigma)).mul_add(x / sigma, -sigma.ln()),
        );

        let error = log_prob - expected;

        println!("σ = {sigma} ({desc}):");
        println!("  Computed:  {log_prob:.10}");
        println!("  Expected:  {expected:.10}");
        println!("  Error:     {error:.10}");

        // Check if error correlates with log(sigma)
        if (sigma - 1.0) > 1e-10 {
            println!("  Error/log(σ): {:.10}", error / sigma.ln());
        }

        // Check specific case of exp(0.5)
        if (sigma - std::f64::consts::E.sqrt()).abs() < 1e-10 {
            println!("  Note: σ = exp(0.5), log(σ) = 0.5 exactly");
            println!(
                "  If approximation gives log(σ) ≈ {:.10}, error would be {:.10}",
                0.5 + error,
                error
            );
        }

        println!();
    }
}

#[test]
fn test_computed_log_values() {
    println!("\n=== Direct Test of Log Values ===\n");

    // Create a simple model that uses specific sigma values
    #[derive(Clone)]
    struct DirectTest;

    impl Program<GradientContext> for DirectTest {
        type Output = f64;

        fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
            // Test sigma = exp(0.5) ≈ 1.6487212707
            let sigma = 1.648_721_270_700_128_2;
            let _x = ctx.sample("x", &normal(0.0, sigma))?;
            Ok(0.0)
        }
    }

    let model = DirectTest;
    let trace = record_program_to_trace(&model).expect("Failed to trace");
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(trace).expect("Failed to compile");

    let x = 1.0;
    let (log_prob, _) = compiled.compute(&[x]);

    // For sigma = exp(0.5), log(sigma) should be exactly 0.5
    let sigma = (0.5_f64).exp();
    let exact_log_sigma = 0.5;

    // Expected with exact log
    let expected_exact = 0.5f64.mul_add(
        -(2.0 * std::f64::consts::PI).ln(),
        (-0.5 * (x / sigma)).mul_add(x / sigma, -exact_log_sigma),
    );

    // Expected with f64 log
    let expected_f64 = 0.5f64.mul_add(
        -(2.0 * std::f64::consts::PI).ln(),
        (-0.5 * (x / sigma)).mul_add(x / sigma, -sigma.ln()),
    );

    println!("For σ = exp(0.5):");
    println!("  σ value: {sigma:.15}");
    println!("  Exact log(σ): {exact_log_sigma:.15}");
    println!("  f64 log(σ):   {:.15}", sigma.ln());
    println!("  Difference:   {:.15}", sigma.ln() - exact_log_sigma);
    println!();
    println!("Log probabilities:");
    println!("  Computed:            {log_prob:.15}");
    println!("  Expected (exact):    {expected_exact:.15}");
    println!("  Expected (f64):      {expected_f64:.15}");
    println!("  Error from exact:    {:.15}", log_prob - expected_exact);
    println!("  Error from f64:      {:.15}", log_prob - expected_f64);

    // The error we're seeing is about -0.0555
    // This would correspond to log_approx(exp(0.5)) ≈ 0.5 + 0.0555 ≈ 0.5555
    let implied_log_sigma = exact_log_sigma - (log_prob - expected_exact);
    println!("\nImplied log(σ) from error: {implied_log_sigma:.15}");
    println!("This suggests log_approx({sigma:.10}) ≈ {implied_log_sigma:.10}");
}
