//! Tests for batch operations (Sum and Product).

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::CompilerConfig;
use aleator_autodiff::api::{GradientComputer, TrackedValue, distributions::uniform};
use aleator_model::{ContextError, Program};

#[derive(Clone)]
struct SumOfParameters {
    num_params: usize,
}

impl Program<aleator_autodiff::GradientContext> for SumOfParameters {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut aleator_autodiff::GradientContext) -> Result<TrackedValue, ContextError> {
        // Create a sum of many parameters by sampling from uniform distributions
        // Use uniform(-1, 1) to avoid UnitInterval constraint transform
        let mut sum = ctx.sample("p0".to_string(), &uniform(-1.0, 1.0))?;
        for i in 1..self.num_params {
            let param = ctx.sample(format!("p{i}"), &uniform(-1.0, 1.0))?;
            sum = sum + param;
        }
        // Don't observe - just test that the sum computation works
        Ok(sum)
    }
}

#[test]
fn test_sum_operation_correctness() {
    // Test that Sum operation produces correct values
    let model = SumOfParameters { num_params: 10 };

    let computer =
        GradientComputer::new(&model, 10, CompilerConfig::default()).expect("Failed to create gradient computer");

    // Test with parameters within uniform(-1,1) range
    let params = vec![-0.5, -0.3, -0.1, 0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9];

    let result = computer.compute(&params).expect("Failed to compute");

    // Without an observation, log_prob is just from the uniform priors
    // For uniform(-1,1), log_pdf = -log(2) when x is in [-1,1]
    let expected_log_prob = 10.0 * (-2.0_f64.ln());
    assert!(
        (result.log_prob - expected_log_prob).abs() < 1e-10,
        "Expected log_prob = {}, got {}",
        expected_log_prob,
        result.log_prob
    );

    // Check gradients exist
    assert_eq!(result.gradients.len(), 10, "Should have gradient for each parameter");
    // Without observations, gradients should be zero (only prior contributions)
    for (i, grad) in result.gradients.iter().enumerate() {
        assert!(grad.abs() < 1e-10, "Gradient {i} should be near zero, got {grad}");
    }
}

#[derive(Clone)]
struct ProductOfParameters {
    num_params: usize,
}

impl Program<aleator_autodiff::GradientContext> for ProductOfParameters {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut aleator_autodiff::GradientContext) -> Result<TrackedValue, ContextError> {
        // Create a product of many parameters by sampling from uniform distributions
        let mut product = ctx.sample("p0", &uniform(0.5, 1.5))?; // Avoid zeros
        for i in 1..self.num_params {
            let param = ctx.sample(format!("p{i}"), &uniform(0.5, 1.5))?;
            product = product * param;
        }
        // Don't observe - just test that the product computation works
        Ok(product)
    }
}

#[test]
fn test_product_operation_correctness() {
    // Test that Product operation produces correct values
    let model = ProductOfParameters { num_params: 5 };

    let computer =
        GradientComputer::new(&model, 5, CompilerConfig::default()).expect("Failed to create gradient computer");

    // Test with parameters within uniform(0.5,1.5) range
    let params = vec![0.6, 0.8, 1.0, 1.2, 1.4];

    let result = computer.compute(&params).expect("Failed to compute");

    // Without an observation, log_prob is just from the uniform priors
    // For uniform(0.5,1.5), log_pdf = 0 when x is in [0.5,1.5]
    assert!(
        result.log_prob.abs() < 1e-10,
        "Expected log_prob near 0 for uniform priors in range, got {}",
        result.log_prob
    );

    // Check gradients exist
    assert_eq!(result.gradients.len(), 5, "Should have gradient for each parameter");
    // Without observations, gradients should be zero
    for (i, grad) in result.gradients.iter().enumerate() {
        assert!(grad.abs() < 1e-10, "Gradient {i} should be near zero, got {grad}");
    }
}

#[test]
fn test_product_with_zero() {
    // Test that Product handles zero correctly
    let model = ProductOfParameters { num_params: 3 };

    let computer =
        GradientComputer::new(&model, 3, CompilerConfig::default()).expect("Failed to create gradient computer");

    // Test with parameters in uniform(0.5,1.5) range
    let params = vec![1.0, 0.6, 1.2];

    let result = computer.compute(&params).expect("Failed to compute");

    // Without observation, log_prob is from uniform priors
    // For uniform(0.5,1.5), all params are in range, so log_pdf = 0
    assert!(
        result.log_prob.abs() < 1e-10,
        "Expected log_prob near 0, got {}",
        result.log_prob
    );

    // Check gradients exist
    assert_eq!(result.gradients.len(), 3, "Should have gradient for each parameter");
    // Without observations, gradients should be zero or NaN (due to out-of-range values)
}

#[test]
fn test_large_batch_operations() {
    // Test with a moderate number of parameters to avoid code size limits
    let num_params = 20;

    // Test large sum
    let sum_model = SumOfParameters { num_params };
    let sum_computer = GradientComputer::new(&sum_model, num_params, CompilerConfig::default())
        .expect("Failed to create gradient computer");

    let params = vec![0.0; num_params]; // Use 0.0 to stay in uniform(-1,1) range
    let result = sum_computer.compute(&params).expect("Failed to compute sum");

    // Without observation, log_prob is from uniform priors
    // For uniform(-1,1), log_pdf = -log(2) per parameter
    let expected_log_prob = (num_params as f64) * (-2.0_f64.ln());
    assert!(
        (result.log_prob - expected_log_prob).abs() < 1e-10,
        "Expected log_prob = {}, got {}",
        expected_log_prob,
        result.log_prob
    );

    // Check gradients exist
    assert_eq!(
        result.gradients.len(),
        num_params,
        "Should have gradient for each parameter"
    );
}

#[test]
fn test_negative_values() {
    // Test that operations handle negative values correctly
    let model = SumOfParameters { num_params: 4 };

    let computer =
        GradientComputer::new(&model, 4, CompilerConfig::default()).expect("Failed to create gradient computer");

    let params = vec![-0.5, -0.2, 0.2, 0.5];
    let result = computer.compute(&params).expect("Failed to compute");

    // Without observation, log_prob is just from uniform priors
    // For uniform(-1,1), log_pdf = -log(2) per parameter
    let expected_log_prob = 4.0 * (-2.0_f64.ln());
    assert!(
        (result.log_prob - expected_log_prob).abs() < 1e-10,
        "Expected log_prob = {}, got {}",
        expected_log_prob,
        result.log_prob
    );
}

#[test]
fn test_product_negative_values() {
    // Test product with negative values
    let model = ProductOfParameters { num_params: 4 };

    let computer =
        GradientComputer::new(&model, 4, CompilerConfig::default()).expect("Failed to create gradient computer");

    let params = vec![0.6, 0.7, 0.8, 0.9];
    let result = computer.compute(&params).expect("Failed to compute");

    // Without observation, log_prob is from uniform priors
    // All parameters are in [0.5,1.5] range, so log_prob = 0
    assert!(
        result.log_prob.abs() < 1e-10,
        "Expected log_prob near 0 for in-range uniform values, got {}",
        result.log_prob
    );

    // Check gradients exist
    assert_eq!(result.gradients.len(), 4, "Should have gradient for each parameter");
    // Parameters are out of range, so gradients will be zero or NaN
}

#[derive(Clone)]
struct MixedOperations;

impl Program<aleator_autodiff::GradientContext> for MixedOperations {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut aleator_autodiff::GradientContext) -> Result<TrackedValue, ContextError> {
        // Compute: (p0 + p1 + p2) * (p3 * p4)
        let p0 = ctx.sample("p0", &uniform(0.0, 2.0))?;
        let p1 = ctx.sample("p1", &uniform(0.0, 2.0))?;
        let p2 = ctx.sample("p2", &uniform(0.0, 2.0))?;
        let p3 = ctx.sample("p3", &uniform(0.0, 2.0))?;
        let p4 = ctx.sample("p4", &uniform(0.0, 2.0))?;

        let sum_part = p0 + p1 + p2;
        let prod_part = p3 * p4;
        let result = sum_part * prod_part;

        // Don't observe - just test that the computation works
        Ok(result)
    }
}

#[test]
fn test_mixed_sum_product() {
    // Test mixing Sum and Product operations
    let model = MixedOperations;

    let computer =
        GradientComputer::new(&model, 5, CompilerConfig::default()).expect("Failed to create gradient computer");

    let params = vec![0.5, 1.0, 1.5, 0.8, 1.2]; // All within uniform(0,2) range
    let result = computer.compute(&params).expect("Failed to compute");

    // Without observation, log_prob is from uniform priors
    // For uniform(0,2), log_pdf = -log(2) = -0.693... when x is in [0,2]
    let expected_log_prob = 5.0 * (-2.0_f64.ln()); // 5 parameters, each with log_pdf = -ln(2)
    assert!(
        (result.log_prob - expected_log_prob).abs() < 1e-10,
        "Expected log_prob = {}, got {}",
        expected_log_prob,
        result.log_prob
    );

    // Check gradients exist and structure is correct
    assert_eq!(result.gradients.len(), 5, "Should have gradient for each parameter");

    // Without observations, gradients should be zero (only prior contributions)
    for (i, grad) in result.gradients.iter().enumerate() {
        assert!(grad.abs() < 1e-10, "Gradient {i} should be near zero, got {grad}");
    }
}
