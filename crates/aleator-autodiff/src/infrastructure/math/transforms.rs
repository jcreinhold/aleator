//! Mathematical transform functions for automatic differentiation.
//!
//! This module provides optimized implementations of common mathematical
//! transforms used in probabilistic programming and automatic differentiation.
//! These functions compute both the transformed value and the logarithm of
//! the Jacobian determinant needed for change-of-variables corrections.
//!
//! # Design Principles
//!
//! - **Fused computation**: Computing value and Jacobian together is more efficient
//! - **Numerical stability**: Careful handling of edge cases to avoid NaN/Inf
//! - **Performance**: Using optimized std library functions where possible
//! - **Safety**: All functions are safe with no unsafe code

/// Small epsilon for numerical stability.
const EPSILON: f64 = 1e-7;

/// Exponential transform with Jacobian for change-of-variables.
///
/// Computes y = exp(x) and its log Jacobian determinant.
///
/// # Mathematical Background
///
/// For the exponential transform y = exp(x):
/// - dy/dx = exp(x)
/// - log|dy/dx| = log(exp(x)) = x
///
/// This is commonly used to transform unconstrained parameters to positive values.
///
/// # Returns
///
/// A tuple `(value, log_jacobian)` where:
/// - `value = exp(x)`
/// - `log_jacobian = x`
///
/// # Example
///
/// ```ignore
/// # use aleator_autodiff::infrastructure::math::transforms::exp_with_jacobian;
/// let (value, log_jac) = exp_with_jacobian(2.0);
/// assert!((value - 2.0_f64.exp()).abs() < 1e-10);
/// assert_eq!(log_jac, 2.0);
/// ```
#[inline]
pub fn exp_with_jacobian(x: f64) -> (f64, f64) {
    let value = x.exp();
    let log_jacobian = x; // log|dy/dx| = log(exp(x)) = x
    (value, log_jacobian)
}

/// Sigmoid transform with Jacobian for change-of-variables.
///
/// Computes y = sigmoid(x) = 1/(1+exp(-x)) and its log Jacobian determinant.
///
/// # Mathematical Background
///
/// For the sigmoid transform y = sigmoid(x):
/// - dy/dx = sigmoid(x) * (1 - sigmoid(x))
/// - log|dy/dx| = log(sigmoid(x)) + log(1 - sigmoid(x))
///
/// This is commonly used to transform unconstrained parameters to (0,1).
///
/// # Numerical Stability
///
/// The output is clamped to (ε, 1-ε) to prevent log(0) in Jacobian calculations.
///
/// # Returns
///
/// A tuple `(value, log_jacobian)` where:
/// - `value = sigmoid(x)` clamped to (ε, 1-ε)
/// - `log_jacobian = log(sigmoid(x) * (1 - sigmoid(x)))`
///
/// # Example
///
/// ```ignore
/// # use aleator_autodiff::infrastructure::math::transforms::sigmoid_with_jacobian;
/// let (value, log_jac) = sigmoid_with_jacobian(0.0);
/// assert!((value - 0.5).abs() < 1e-10);
/// // log(0.5 * 0.5) = log(0.25)
/// assert!((log_jac - 0.25_f64.ln()).abs() < 1e-10);
/// ```
#[inline]
pub fn sigmoid_with_jacobian(x: f64) -> (f64, f64) {
    // Compute sigmoid using std::exp (highly optimized)
    let exp_neg_x = (-x).exp();
    let sigmoid = 1.0 / (1.0 + exp_neg_x);

    // Clamp sigmoid output to prevent log(0) in jacobian
    let clamped_sigmoid = sigmoid.clamp(EPSILON, 1.0 - EPSILON);

    // Compute log-jacobian: log|dy/dx| = log(sigmoid * (1 - sigmoid))
    // Split into sum of logs for numerical stability
    let one_minus_sigmoid = 1.0 - clamped_sigmoid;
    let log_jacobian = clamped_sigmoid.ln() + one_minus_sigmoid.ln();

    (clamped_sigmoid, log_jacobian)
}

/// Fast sigmoid computation with numerical stability.
///
/// Computes sigmoid(x) = 1/(1+exp(-x)) with output clamping for stability.
///
/// # Numerical Stability
///
/// The output is clamped to (ε, 1-ε) to avoid exact 0 or 1 values
/// that could cause issues in downstream computations.
///
/// # Returns
///
/// sigmoid(x) clamped to (ε, 1-ε)
///
/// # Example
///
/// ```ignore
/// # use aleator_autodiff::infrastructure::math::transforms::sigmoid_fast;
/// let value = sigmoid_fast(0.0);
/// assert!((value - 0.5).abs() < 1e-10);
/// ```
#[inline]
pub fn sigmoid_fast(x: f64) -> f64 {
    // Standard sigmoid computation using optimized std::exp
    let exp_neg_x = (-x).exp();
    let sigmoid = 1.0 / (1.0 + exp_neg_x);

    // Ensure output is in open interval (0, 1) for stability
    sigmoid.clamp(EPSILON, 1.0 - EPSILON)
}

/// Batch processing for exponential transform with Jacobian.
///
/// Processes multiple values efficiently in a single pass.
///
/// # Arguments
///
/// * `inputs` - Input values
/// * `values` - Output array for exp(x) values
/// * `jacobians` - Output array for log Jacobian values
///
/// # Panics
///
/// Panics if the array lengths don't match.
#[inline]
pub fn exp_with_jacobian_batch(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    assert_eq!(inputs.len(), values.len());
    assert_eq!(inputs.len(), jacobians.len());

    for ((input, value), jacobian) in inputs.iter().zip(values.iter_mut()).zip(jacobians.iter_mut()) {
        *value = input.exp();
        *jacobian = *input;
    }
}

/// Batch processing for sigmoid transform with Jacobian.
///
/// Processes multiple values efficiently in a single pass.
///
/// # Arguments
///
/// * `inputs` - Input values
/// * `values` - Output array for sigmoid(x) values
/// * `jacobians` - Output array for log Jacobian values
///
/// # Panics
///
/// Panics if the array lengths don't match.
#[inline]
pub fn sigmoid_with_jacobian_batch(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    assert_eq!(inputs.len(), values.len());
    assert_eq!(inputs.len(), jacobians.len());

    for ((input, value), jacobian) in inputs.iter().zip(values.iter_mut()).zip(jacobians.iter_mut()) {
        let (val, jac) = sigmoid_with_jacobian(*input);
        *value = val;
        *jacobian = jac;
    }
}

/// Batch processing for sigmoid values only.
///
/// Processes multiple sigmoid computations efficiently.
///
/// # Arguments
///
/// * `inputs` - Input values
/// * `outputs` - Output array for sigmoid(x) values
///
/// # Panics
///
/// Panics if the array lengths don't match.
#[inline]
#[allow(dead_code)] // May be dead in builds with SIMD
pub fn sigmoid_batch_scalar(inputs: &[f64], outputs: &mut [f64]) {
    assert_eq!(inputs.len(), outputs.len());

    for (input, output) in inputs.iter().zip(outputs.iter_mut()) {
        *output = sigmoid_fast(*input);
    }
}

/// Batch processing for exponential values only.
///
/// Processes multiple exponential computations efficiently.
///
/// # Arguments
///
/// * `inputs` - Input values
/// * `outputs` - Output array for exp(x) values
///
/// # Panics
///
/// Panics if the array lengths don't match.
#[inline]
#[allow(dead_code)] // May be dead in builds with SIMD
pub fn exp_batch_scalar(inputs: &[f64], outputs: &mut [f64]) {
    assert_eq!(inputs.len(), outputs.len());

    for (input, output) in inputs.iter().zip(outputs.iter_mut()) {
        *output = input.exp();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exp_with_jacobian() {
        let (value, jacobian) = exp_with_jacobian(2.0);
        assert!((value - 2.0_f64.exp()).abs() < 1e-10);
        assert_eq!(jacobian, 2.0);

        // Test edge cases
        let (value, jacobian) = exp_with_jacobian(0.0);
        assert_eq!(value, 1.0);
        assert_eq!(jacobian, 0.0);
    }

    #[test]
    fn test_sigmoid_with_jacobian() {
        let (value, jacobian) = sigmoid_with_jacobian(0.0);
        assert!((value - 0.5).abs() < 1e-10);
        assert!((jacobian - 0.25_f64.ln()).abs() < 1e-10);

        // Test large positive value
        let (value, _jacobian) = sigmoid_with_jacobian(100.0);
        assert!(value > 0.99);
        assert!(value < 1.0);

        // Test large negative value
        let (value, _jacobian) = sigmoid_with_jacobian(-100.0);
        assert!(value > 0.0);
        assert!(value < 0.01);
    }

    #[test]
    fn test_sigmoid_fast() {
        let value = sigmoid_fast(0.0);
        assert!((value - 0.5).abs() < 1e-10);

        // Test clamping
        let value = sigmoid_fast(1000.0);
        assert_eq!(value, 1.0 - EPSILON);

        let value = sigmoid_fast(-1000.0);
        assert_eq!(value, EPSILON);
    }

    #[test]
    fn test_batch_operations() {
        let inputs = vec![0.0, 1.0, -1.0, 2.0];
        let mut values = vec![0.0; 4];
        let mut jacobians = vec![0.0; 4];

        exp_with_jacobian_batch(&inputs, &mut values, &mut jacobians);

        for i in 0..4 {
            let (expected_val, expected_jac) = exp_with_jacobian(inputs[i]);
            assert!((values[i] - expected_val).abs() < 1e-10);
            assert!((jacobians[i] - expected_jac).abs() < 1e-10);
        }
    }
}
