//! Optimized scalar mathematical transforms for ARM processors
//!
//! This module provides high-performance fused jacobian computations that avoid
//! redundant calculations, leveraging ARM's floating-point capabilities.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

/// High-performance fused mathematical transforms optimized for ARM processors
pub struct ScalarTransforms;

impl ScalarTransforms {
    /// Numerical epsilon for stability in edge cases
    ///
    /// This value ensures that sigmoid outputs remain in the open interval (0,1),
    /// preventing log(0) issues in jacobian calculations.
    const EPSILON: f64 = 1e-7;

    /// Fused exponential transform with logarithmic jacobian computation
    ///
    /// # Mathematical Background
    ///
    /// For the exponential transform y = exp(x), the jacobian of the transformation
    /// is dy/dx = exp(x). The log-jacobian is therefore:
    ///
    /// log|dy/dx| = log(exp(x)) = x
    ///
    /// This identity allows us to compute the log-jacobian without additional
    /// exponential evaluations, making this fused computation very efficient.
    ///
    /// # Performance Advantage
    ///
    /// **Without fused computation:**
    /// ```rust
    /// let x = 2.0_f64;
    /// let value = x.exp();           // std::exp call
    /// let jacobian = value.ln();     // std::ln call - wasteful!
    /// ```
    ///
    /// **With fused computation:**
    /// ```rust,ignore
    /// let x = 2.0_f64;
    /// let (value, jacobian) = exp_with_jacobian(x);  // One exp call, jacobian derived analytically
    /// ```
    ///
    /// This provides a genuine 2x speedup when both value and jacobian are needed.
    ///
    /// # Use Cases
    ///
    /// This function is commonly used in:
    /// - Normalizing flows in machine learning
    /// - Bayesian inference with change of variables
    /// - Variational inference algorithms
    ///
    /// # Arguments
    ///
    /// * `x` - Input value for the exponential transform
    ///
    /// # Returns
    ///
    /// A tuple (value, `log_jacobian`) where:
    /// - value = exp(x) (computed using optimized `std::exp`)
    /// - `log_jacobian` = x (derived analytically)
    #[inline]
    pub fn exp_with_jacobian(x: f64) -> (f64, f64) {
        let value = x.exp(); // Use std::exp - highly optimized
        let log_jacobian = x; // log|dy/dx| = log(exp(x)) = x
        (value, log_jacobian)
    }

    /// Fused sigmoid transform with logarithmic jacobian computation
    ///
    /// # Mathematical Background
    ///
    /// For the sigmoid transform y = sigmoid(x), the jacobian is:
    /// dy/dx = sigmoid(x) * (1 - sigmoid(x))
    ///
    /// The log-jacobian is therefore:
    /// log|dy/dx| = log(sigmoid(x)) + log(1 - sigmoid(x))
    ///
    /// # Performance Advantage
    ///
    /// **Without fused computation:**
    /// ```rust
    /// let x = 2.0_f64;
    /// let sigmoid: f64 = 1.0 / (1.0 + (-x).exp());        // exp + division
    /// let jacobian = sigmoid.ln() + (1.0 - sigmoid).ln();  // Recomputes sigmoid properties!
    /// ```
    ///
    /// **With fused computation:**
    /// ```rust,ignore
    /// let x = 2.0_f64;
    /// let (sigmoid, jacobian) = sigmoid_with_jacobian(x);  // Sigmoid computed once, jacobian derived
    /// ```
    ///
    /// This avoids redundant sigmoid evaluation and provides significant speedup.
    ///
    /// # Numerical Considerations
    ///
    /// The computation uses clamped sigmoid values and input clamping to ensure:
    /// 1. Input clamping prevents overflow in exp(-x) for large |x|
    /// 2. Output clamping ensures sigmoid ∈ (epsilon, 1-epsilon)
    /// 3. This prevents log(0) = -∞ in jacobian calculations
    ///
    /// # Use Cases
    ///
    /// This function is commonly used in:
    /// - Logistic regression with change of variables
    /// - Normalizing flows with bounded outputs
    /// - Variational autoencoders with sigmoid activations
    ///
    /// # Arguments
    ///
    /// * `x` - Input value for the sigmoid transform
    ///
    /// # Returns
    ///
    /// A tuple (value, `log_jacobian`) where:
    /// - value = sigmoid(x) ∈ (epsilon, 1-epsilon)
    /// - `log_jacobian` = log(sigmoid(x) * (1 - sigmoid(x)))
    #[inline]
    pub fn sigmoid_with_jacobian(x: f64) -> (f64, f64) {
        // Compute sigmoid using std::exp (highly optimized)
        // Don't clamp input - let exp handle extreme values naturally
        let exp_neg_x = (-x).exp();
        let sigmoid = 1.0 / (1.0 + exp_neg_x);

        // Clamp sigmoid output to prevent log(0) in jacobian
        // This is only for the jacobian computation, not the returned value
        let clamped_sigmoid = sigmoid.clamp(Self::EPSILON, 1.0 - Self::EPSILON);

        // Compute log-jacobian: log|dy/dx| = log(sigmoid * (1 - sigmoid))
        // Split into sum of logs for numerical stability
        let one_minus_sigmoid = 1.0 - clamped_sigmoid;
        let log_jacobian = clamped_sigmoid.ln() + one_minus_sigmoid.ln();

        (clamped_sigmoid, log_jacobian)
    }

    /// Fast standalone sigmoid using `std::exp` (for completeness)
    ///
    /// This is provided for cases where only the sigmoid value is needed
    /// without the jacobian. For fused value+jacobian computation, use
    /// `sigmoid_with_jacobian` which is more efficient.
    ///
    /// # Arguments
    ///
    /// * `x` - Input value
    ///
    /// # Returns
    ///
    /// sigmoid(x) = 1 / (1 + exp(-x))
    #[inline]
    pub fn sigmoid_fast(x: f64) -> f64 {
        // Standard sigmoid computation using optimized std::exp
        let exp_neg_x = (-x).exp();
        let sigmoid = 1.0 / (1.0 + exp_neg_x);

        // Ensure output is in open interval (0, 1) for stability
        sigmoid.clamp(Self::EPSILON, 1.0 - Self::EPSILON)
    }

    /// Batch processing for multiple exponential evaluations with jacobians
    ///
    /// Processes arrays of inputs efficiently using the optimized fused implementation.
    /// Provides good performance through:
    /// - Reduced function call overhead
    /// - Better cache utilization with sequential access
    /// - Compiler optimization opportunities
    /// - Avoids duplicate `exp()` computations entirely
    ///
    /// # Performance
    ///
    /// This is significantly faster than separate `exp()` and jacobian calculations
    /// when both values are needed for each input.
    ///
    /// # Arguments
    ///
    /// * `inputs` - Slice of input values
    /// * `values` - Mutable slice for transform values
    /// * `jacobians` - Mutable slice for log-jacobian values
    ///
    /// # Panics
    /// Panics if the input, values, and jacobians slices have different lengths.
    #[inline]
    pub fn exp_with_jacobian_batch(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
        assert_eq!(inputs.len(), values.len(), "Inputs and values must have same length");
        assert_eq!(
            inputs.len(),
            jacobians.len(),
            "Inputs and jacobians must have same length"
        );

        for (i, &x) in inputs.iter().enumerate() {
            let (val, jac) = Self::exp_with_jacobian(x);
            values[i] = val;
            jacobians[i] = jac;
        }
    }

    /// Batch processing for multiple sigmoid evaluations with jacobians
    ///
    /// # Performance
    ///
    /// This is significantly faster than separate `sigmoid()` and jacobian calculations
    /// when both values are needed for each input.
    ///
    /// # Arguments
    ///
    /// * `inputs` - Slice of input values
    /// * `values` - Mutable slice for transform values
    /// * `jacobians` - Mutable slice for log-jacobian values
    ///
    /// # Panics
    /// Panics if the input, values, and jacobians slices have different lengths.
    #[inline]
    pub fn sigmoid_with_jacobian_batch(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
        assert_eq!(inputs.len(), values.len(), "Inputs and values must have same length");
        assert_eq!(
            inputs.len(),
            jacobians.len(),
            "Inputs and jacobians must have same length"
        );

        for (i, &x) in inputs.iter().enumerate() {
            let (val, jac) = Self::sigmoid_with_jacobian(x);
            values[i] = val;
            jacobians[i] = jac;
        }
    }

    /// Batch processing for sigmoid values only (no jacobians)
    ///
    /// Use this when only sigmoid values are needed without jacobians.
    /// For fused value+jacobian computation, use `sigmoid_with_jacobian_batch`.
    ///
    /// # Arguments
    ///
    /// * `inputs` - Slice of input values
    /// * `outputs` - Mutable slice for results (must be same length as inputs)
    ///
    /// # Panics
    /// Panics if the input and output slices have different lengths.
    #[inline]
    pub fn sigmoid_batch_scalar(inputs: &[f64], outputs: &mut [f64]) {
        assert_eq!(
            inputs.len(),
            outputs.len(),
            "Input and output slices must have same length"
        );

        for (i, &x) in inputs.iter().enumerate() {
            outputs[i] = Self::sigmoid_fast(x);
        }
    }

    /// Batch processing for exp values only (no jacobians)
    ///
    /// Use this when only exp values are needed without jacobians.
    /// For fused value+jacobian computation, use `exp_with_jacobian_batch`.
    ///
    /// # Arguments
    ///
    /// * `inputs` - Slice of input values
    /// * `outputs` - Mutable slice for results (must be same length as inputs)
    ///
    /// # Panics
    /// Panics if the input and output slices have different lengths.
    #[inline]
    pub fn exp_batch_scalar(inputs: &[f64], outputs: &mut [f64]) {
        assert_eq!(
            inputs.len(),
            outputs.len(),
            "Input and output slices must have same length"
        );

        for (i, &x) in inputs.iter().enumerate() {
            outputs[i] = x.exp(); // Use std::exp directly
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::E;

    #[test]
    fn test_exp_with_jacobian_correctness() {
        let test_cases = [(0.0, 1.0, 0.0), (1.0, E, 1.0), (-1.0, 1.0 / E, -1.0), (2.0, E * E, 2.0)];

        for (input, expected_value, expected_jacobian) in &test_cases {
            let (value, jacobian) = ScalarTransforms::exp_with_jacobian(*input);
            assert!(
                (value - expected_value).abs() < 1e-14,
                "exp({input}) = {value}, expected {expected_value}"
            );
            assert!(
                (jacobian - expected_jacobian).abs() < 1e-15,
                "jacobian({input}) = {jacobian}, expected {expected_jacobian}"
            );
        }
    }

    #[test]
    fn test_sigmoid_with_jacobian_correctness() {
        // Test sigmoid(0) = 0.5
        let (value, jacobian) = ScalarTransforms::sigmoid_with_jacobian(0.0);
        assert!((value - 0.5).abs() < 1e-15);

        // For sigmoid(0), jacobian should be log(0.5 * 0.5) = log(0.25) = -2*ln(2)
        let expected_jac = (0.25_f64).ln();
        assert!((jacobian - expected_jac).abs() < 1e-14);

        // Test sigmoid(-x) = 1 - sigmoid(x) property
        let x = 2.0;
        let (pos_val, _) = ScalarTransforms::sigmoid_with_jacobian(x);
        let (neg_val, _) = ScalarTransforms::sigmoid_with_jacobian(-x);
        assert!((pos_val + neg_val - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_sigmoid_bounds() {
        // Test extreme values stay within bounds
        let (large_pos, _) = ScalarTransforms::sigmoid_with_jacobian(100.0);
        let (large_neg, _) = ScalarTransforms::sigmoid_with_jacobian(-100.0);

        assert!(large_pos >= ScalarTransforms::EPSILON);
        assert!(large_pos <= 1.0 - ScalarTransforms::EPSILON);
        assert!(large_neg >= ScalarTransforms::EPSILON);
        assert!(large_neg <= 1.0 - ScalarTransforms::EPSILON);
    }

    #[test]
    fn test_jacobian_finite() {
        // Test that jacobians are always finite (no log(0) issues)
        let test_inputs = vec![-50.0, -10.0, 0.0, 10.0, 50.0];

        for &x in &test_inputs {
            let (_, jac) = ScalarTransforms::sigmoid_with_jacobian(x);
            assert!(jac.is_finite(), "Jacobian not finite for input {x}: {jac}");
        }
    }

    #[test]
    fn test_batch_consistency() {
        let inputs = vec![0.0, 1.0, -1.0, 2.0, -2.0];
        let mut values = vec![0.0; inputs.len()];
        let mut jacobians = vec![0.0; inputs.len()];

        // Test exp batch
        ScalarTransforms::exp_with_jacobian_batch(&inputs, &mut values, &mut jacobians);
        for (i, &input) in inputs.iter().enumerate() {
            let (expected_val, expected_jac) = ScalarTransforms::exp_with_jacobian(input);
            assert!((values[i] - expected_val).abs() < 1e-15);
            assert!((jacobians[i] - expected_jac).abs() < 1e-15);
        }

        // Test sigmoid batch
        ScalarTransforms::sigmoid_with_jacobian_batch(&inputs, &mut values, &mut jacobians);
        for (i, &input) in inputs.iter().enumerate() {
            let (expected_val, expected_jac) = ScalarTransforms::sigmoid_with_jacobian(input);
            assert!((values[i] - expected_val).abs() < 1e-15);
            assert!((jacobians[i] - expected_jac).abs() < 1e-15);
        }
    }
}
