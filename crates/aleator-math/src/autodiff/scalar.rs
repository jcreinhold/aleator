//! Scalar implementations of Jacobian-aware transformations.
//!
//! These functions compute both a transformation and its Jacobian adjustment
//! in a single pass, which is crucial for efficient gradient computation in
//! probabilistic programming and automatic differentiation.

/// Compute exp(x) and its Jacobian adjustment.
///
/// For the exponential transform y = exp(x), the log Jacobian is x.
///
/// # Mathematical Background
///
/// The Jacobian of exp(x) is exp(x), so log|J| = log(exp(x)) = x.
///
/// Returns `(exp(x), x)` where x is the log-Jacobian.
#[inline]
pub fn exp_with_jacobian(x: f64) -> (f64, f64) {
    (x.exp(), x)
}

/// Compute ln(x) and its Jacobian adjustment.
///
/// For the logarithm transform y = ln(x), the log Jacobian is -ln(x).
///
/// # Mathematical Background
///
/// The Jacobian of ln(x) is 1/x, so log|J| = log(1/x) = -ln(x).
///
/// Returns `(ln(x), -ln(x))` where -ln(x) is the log-Jacobian.
#[inline]
pub fn ln_with_jacobian(x: f64) -> (f64, f64) {
    let ln_x = x.ln();
    (ln_x, -ln_x)
}

/// Compute sigmoid(x) and its log Jacobian adjustment.
///
/// For the sigmoid transform y = 1/(1+exp(-x)), the log Jacobian is log(y * (1-y)).
///
/// # Mathematical Background
///
/// The derivative of sigmoid is sigmoid(x) * (1 - sigmoid(x)),
/// so log|J| = log(sigmoid(x) * (1 - sigmoid(x))).
///
/// Returns `(sigmoid(x), log(sigmoid(x) * (1 - sigmoid(x))))`
#[inline]
pub fn sigmoid_with_jacobian(x: f64) -> (f64, f64) {
    let sigmoid = crate::sigmoid(x);

    // log(sigmoid * (1 - sigmoid))
    let log_jacobian = (sigmoid * (1.0 - sigmoid)).ln();
    (sigmoid, log_jacobian)
}

/// Compute tanh(x) and its log Jacobian adjustment.
///
/// For the tanh transform y = tanh(x), the log Jacobian is log(1 - tanh²(x)).
///
/// Returns `(tanh(x), log(1 - tanh²(x)))`
#[inline]
pub fn tanh_with_jacobian(x: f64) -> (f64, f64) {
    let tanh_x = x.tanh();
    // log(1 - tanh²(x)) = log(sech²(x))
    let log_jacobian = tanh_x.mul_add(-tanh_x, 1.0).ln();
    (tanh_x, log_jacobian)
}

/// Batch computation of exp with Jacobian.
///
/// Computes exp(x) and its Jacobian for each element in the input array.
///
/// # Panics
/// Panics if array lengths don't match.
pub fn exp_with_jacobian_batch(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    assert_eq!(inputs.len(), values.len(), "Input/value length mismatch");
    assert_eq!(inputs.len(), jacobians.len(), "Input/jacobian length mismatch");

    for i in 0..inputs.len() {
        let (v, j) = exp_with_jacobian(inputs[i]);
        values[i] = v;
        jacobians[i] = j;
    }
}

/// Batch computation of ln with Jacobian.
///
/// Computes ln(x) and its Jacobian for each element in the input array.
///
/// # Panics
/// Panics if array lengths don't match.
pub fn ln_with_jacobian_batch(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    assert_eq!(inputs.len(), values.len(), "Input/value length mismatch");
    assert_eq!(inputs.len(), jacobians.len(), "Input/jacobian length mismatch");

    for i in 0..inputs.len() {
        let (v, j) = ln_with_jacobian(inputs[i]);
        values[i] = v;
        jacobians[i] = j;
    }
}

/// Batch computation of sigmoid with Jacobian.
///
/// Computes sigmoid(x) and its log Jacobian for each element in the input array.
///
/// # Panics
/// Panics if array lengths don't match.
pub fn sigmoid_with_jacobian_batch(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    assert_eq!(inputs.len(), values.len(), "Input/value length mismatch");
    assert_eq!(inputs.len(), jacobians.len(), "Input/jacobian length mismatch");

    for i in 0..inputs.len() {
        let (v, j) = sigmoid_with_jacobian(inputs[i]);
        values[i] = v;
        jacobians[i] = j;
    }
}

/// Batch computation of tanh with Jacobian.
///
/// Computes tanh(x) and its log Jacobian for each element in the input array.
///
/// # Panics
/// Panics if array lengths don't match.
pub fn tanh_with_jacobian_batch(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    assert_eq!(inputs.len(), values.len(), "Input/value length mismatch");
    assert_eq!(inputs.len(), jacobians.len(), "Input/jacobian length mismatch");

    for i in 0..inputs.len() {
        let (v, j) = tanh_with_jacobian(inputs[i]);
        values[i] = v;
        jacobians[i] = j;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exp_with_jacobian() {
        let x = 2.0;
        let (value, jacobian) = exp_with_jacobian(x);
        assert!((value - x.exp()).abs() < 1e-10);
        assert!((jacobian - x).abs() < 1e-10);
    }

    #[test]
    fn test_ln_with_jacobian() {
        let x = 2.0;
        let (value, jacobian) = ln_with_jacobian(x);
        assert!((value - x.ln()).abs() < 1e-10);
        assert!((jacobian - (-x.ln())).abs() < 1e-10);
    }

    #[test]
    fn test_sigmoid_with_jacobian() {
        let x = 0.5;
        let (value, jacobian) = sigmoid_with_jacobian(x);
        let expected_sigmoid = 1.0 / (1.0 + (-x).exp());
        let expected_jacobian = (expected_sigmoid * (1.0 - expected_sigmoid)).ln();
        assert!((value - expected_sigmoid).abs() < 1e-10);
        assert!((jacobian - expected_jacobian).abs() < 1e-10);
    }

    #[test]
    fn test_tanh_with_jacobian() {
        let x = 0.5;
        let (value, jacobian) = tanh_with_jacobian(x);
        let expected_tanh = x.tanh();
        let expected_jacobian = expected_tanh.mul_add(-expected_tanh, 1.0).ln();
        assert!((value - expected_tanh).abs() < 1e-10);
        assert!((jacobian - expected_jacobian).abs() < 1e-10);
    }

    #[test]
    fn test_batch_operations() {
        let inputs = vec![0.0, 1.0, -1.0, 2.0];
        let mut values = vec![0.0; 4];
        let mut jacobians = vec![0.0; 4];

        exp_with_jacobian_batch(&inputs, &mut values, &mut jacobians);
        for i in 0..inputs.len() {
            let (expected_v, expected_j) = exp_with_jacobian(inputs[i]);
            assert!((values[i] - expected_v).abs() < 1e-10);
            assert!((jacobians[i] - expected_j).abs() < 1e-10);
        }
    }
}
