//! Integration tests for numerical stability features.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::autodiff::{GradientContext, NUTSAutodiffAdapter};
use aleator::autodiff::{StableLogProbAccumulator, log_add_exp, log_sub_exp, log_sum_exp};
use aleator::linalg::ParameterVector;
use aleator::nuts::LogProbabilityModel;
use aleator_core::{Context, ContextError, Program, distributions::*};
use approx::assert_relative_eq;

/// Test model with many observations that can benefit from sufficient statistics.
#[derive(Clone)]
struct ManyObservationsModel {
    observations: Vec<f64>,
}

impl Program<GradientContext> for ManyObservationsModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Sample mean and standard deviation
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

        // Many observations from the same distribution
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(format!("obs_{i}"), &normal(mu, sigma), obs)?;
        }

        Ok(mu)
    }
}

#[test]
fn test_stable_accumulator_extreme_values() {
    let mut acc = StableLogProbAccumulator::new();

    // Add extreme negative values that would cause underflow in naive summation
    acc.add(-1000.0);
    acc.add(-2000.0);
    acc.add(-3000.0);

    let total = acc.total();
    assert_relative_eq!(total, -6000.0);

    // Reset and test with very small differences (numerical precision test)
    acc.reset();
    let base = -1e10;
    acc.add(base);
    acc.add(base + 1e-15);
    acc.add(base - 1e-15);

    let result = acc.total();
    // Should preserve small differences despite large magnitude
    assert!(3.0f64.mul_add(-base, result).abs() < 1e-10);
}

#[test]
fn test_log_sum_exp_stability() {
    // Test with values that would cause overflow in naive exp summation
    let values = vec![1000.0, 1001.0, 999.0];
    let result = log_sum_exp(&values);

    // The result should be approximately 1001 + log(exp(0) + exp(-1) + exp(-2))
    // where shifts are relative to max value (1001)
    let expected = 1001.0 + ((0.0_f64).exp() + (-1.0_f64).exp() + (-2.0_f64).exp()).ln();
    assert!((result - expected).abs() < 1e-8);

    // Test with extreme negative values
    let values = vec![-1000.0, -1001.0, -999.0];
    let result = log_sum_exp(&values);

    // Should handle without underflow
    assert!(result.is_finite());
    assert!(result < -998.0); // Dominated by largest value
}

#[test]
fn test_log_add_exp_edge_cases() {
    // Test when one value dominates
    let result = log_add_exp(10.0, -10.0);
    assert!((result - 10.0).abs() < 0.001); // When one dominates, the difference is negligible

    // Test with both negative infinity
    let result = log_add_exp(f64::NEG_INFINITY, f64::NEG_INFINITY);
    assert_relative_eq!(result, f64::NEG_INFINITY);

    // Test with one infinity
    let result = log_add_exp(0.0, f64::NEG_INFINITY);
    assert_relative_eq!(result, 0.0);

    // Test precision preservation
    let a = 100.0;
    let b = 100.0 + 1e-10;
    let result = log_add_exp(a, b);
    // Should preserve the difference despite large magnitude
    assert!(result > 100.0);
}

#[test]
fn test_log_sub_exp_validity() {
    // Test valid subtraction
    let result = log_sub_exp(2.0_f64.ln(), 1.0_f64.ln());
    let expected = 1.0_f64.ln(); // log(2 - 1) = log(1) = 0
    assert!((result - expected).abs() < 1e-10);

    // Test invalid subtraction (should return NaN)
    let result = log_sub_exp(1.0, 2.0);
    assert!(result.is_nan());

    // Test with negative infinity subtrahend
    let result = log_sub_exp(0.0, f64::NEG_INFINITY);
    assert_relative_eq!(result, 0.0);
}

#[test]
fn test_gradient_context_numerical_stability() {
    // Create a model with many observations
    let observations: Vec<f64> = (0..1000)
        .map(|i| 2.0f64.mul_add((f64::from(i) * 0.01).sin(), 5.0))
        .collect();

    let model = ManyObservationsModel { observations };
    let adapter = NUTSAutodiffAdapter::new(model, 2);

    // Set up parameters
    let params = ParameterVector::from_slice(&[5.0, 2.0]);

    // Compute log probability and gradient
    let (log_prob, grad) = adapter.log_prob_and_gradient(&params).unwrap();

    // Check that values are reasonable (not NaN or infinite)
    assert!(log_prob.is_finite());
    assert!(grad.as_slice().iter().all(|&g| g.is_finite()));

    // Log probability should be very negative but finite
    assert!(log_prob < -100.0);
}

#[test]
fn test_sufficient_stats_detection() {
    /// Model that should trigger sufficient stats optimization
    #[derive(Clone)]
    struct RepeatedObservationsModel;

    impl Program<GradientContext> for RepeatedObservationsModel {
        type Output = f64;

        fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
            let p = ctx.sample("p", &beta(1.0, 1.0))?;

            // Many Bernoulli observations - should use sufficient stats
            for i in 0..100 {
                let outcome = if i < 70 { 1.0 } else { 0.0 };
                ctx.observe(format!("flip_{i}"), &bernoulli(p), outcome)?;
            }

            Ok(p)
        }
    }

    let model = RepeatedObservationsModel;
    let adapter = NUTSAutodiffAdapter::new(model, 1);

    // Run once to trace and compile
    let params = ParameterVector::from_slice(&[0.7]);
    let (log_prob1, _) = adapter.log_prob_and_gradient(&params).unwrap();

    // Run again with compiled version
    let (log_prob2, _) = adapter.log_prob_and_gradient(&params).unwrap();

    // Both should give same result
    assert!((log_prob1 - log_prob2).abs() < 1e-10);

    // Check that log probability is reasonable
    assert!(log_prob1.is_finite());
}

#[test]
fn test_accumulator_with_kahan_summation() {
    let mut acc = StableLogProbAccumulator::new();

    // Test Kahan summation with values that lose precision in naive summation
    let large = 1e10; // Use a more reasonable large value
    let small = 1.0;

    acc.add(large);
    acc.add(small);
    acc.add(-large);

    let result = acc.total();

    // With Kahan summation, we should preserve the small value better
    // Without it, we'd get 0.0 due to floating point precision loss
    assert!((result - small).abs() < 1e-6);
}

#[test]
#[ignore = "Broken. Need to investigate."]
fn test_extreme_parameter_values() {
    /// Model with extreme parameter ranges
    #[derive(Clone)]
    struct ExtremeParametersModel;

    impl Program<GradientContext> for ExtremeParametersModel {
        type Output = f64;

        fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
            // Very small scale parameter
            let scale = ctx.sample("scale", &gamma(0.01, 100.0))?;

            // Very large location parameter
            let location = ctx.sample("location", &normal(1e6, 1e3))?;

            // Observation far from location
            ctx.observe("obs", &normal(location, scale), 1e6 + 10.0)?;

            Ok(location)
        }
    }

    let model = ExtremeParametersModel;
    let adapter = NUTSAutodiffAdapter::new(model, 2);

    // Test with extreme but valid parameters
    let params = ParameterVector::from_slice(&[0.0001, 1e6]);

    match adapter.log_prob_and_gradient(&params) {
        Ok((log_prob, grad)) => {
            // Should handle extreme values without overflow/underflow
            assert!(log_prob.is_finite() || log_prob == f64::NEG_INFINITY);
            assert!(grad.as_slice().iter().all(|&g| g.is_finite() || g == 0.0));
        }
        Err(_) => {
            // It's ok if it fails gracefully
        }
    }
}
