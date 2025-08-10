//! External function wrappers for calling gradient_math functions from Cranelift JIT.
//!
//! This module provides extern "C" wrappers around the pure Rust gradient_math functions
//! so they can be called from Cranelift-generated code. This enables the True Hybrid
//! approach: JIT compilation for arithmetic operations with function calls to existing
//! gradient computation logic.
//!
//! ## Design Rationale
//!
//! Cranelift can only call external functions with C ABI. We wrap our gradient_math
//! functions to provide the necessary C interface while maintaining the mathematical
//! correctness and performance of the original implementations.

use super::engine::gradient_math;

/// External function wrapper for normal distribution gradients.
///
/// # Safety
/// This function must be called with valid f64 values and a properly allocated results array.
/// The `results` array must have capacity for at least 3 f64 values.
///
/// # Arguments
/// * `x` - The observed value
/// * `mu` - Mean parameter  
/// * `sigma` - Standard deviation parameter
/// * `results` - Output array for [x_grad, mu_grad, sigma_grad]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn normal_gradients_extern(x: f64, mu: f64, sigma: f64, results: *mut f64) {
    let (x_grad, mu_grad, sigma_grad) = gradient_math::normal_gradients(x, mu, sigma);

    // SAFETY: Caller guarantees results points to valid memory for 3 f64 values
    unsafe {
        *results.add(0) = x_grad;
        *results.add(1) = mu_grad;
        *results.add(2) = sigma_grad;
    }
}

/// External function wrapper for gamma distribution gradients.
///
/// # Safety
/// This function must be called with valid f64 values and a properly allocated results array.
/// The `results` array must have capacity for at least 3 f64 values.
///
/// # Arguments  
/// * `x` - The observed value
/// * `alpha` - Shape parameter
/// * `beta` - Rate parameter
/// * `digamma_alpha` - Pre-computed digamma(alpha) value
/// * `results` - Output array for [x_grad, alpha_grad, beta_grad]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gamma_gradients_extern(x: f64, alpha: f64, beta: f64, digamma_alpha: f64, results: *mut f64) {
    let (x_grad, alpha_grad, beta_grad) = gradient_math::gamma_gradients(x, alpha, beta, digamma_alpha);

    // SAFETY: Caller guarantees results points to valid memory for 3 f64 values
    unsafe {
        *results.add(0) = x_grad;
        *results.add(1) = alpha_grad;
        *results.add(2) = beta_grad;
    }
}

/// External function wrapper for beta distribution gradients.
///
/// # Safety
/// This function must be called with valid f64 values and a properly allocated results array.
/// The `results` array must have capacity for at least 3 f64 values.
///
/// # Arguments
/// * `x` - The observed value
/// * `alpha` - First shape parameter
/// * `beta` - Second shape parameter  
/// * `digamma_alpha` - Pre-computed digamma(alpha) value
/// * `digamma_beta` - Pre-computed digamma(beta) value
/// * `digamma_sum` - Pre-computed digamma(alpha + beta) value
/// * `results` - Output array for [x_grad, alpha_grad, beta_grad]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn beta_gradients_extern(
    x: f64,
    alpha: f64,
    beta: f64,
    digamma_alpha: f64,
    digamma_beta: f64,
    digamma_sum: f64,
    results: *mut f64,
) {
    let (x_grad, alpha_grad, beta_grad) =
        gradient_math::beta_gradients(x, alpha, beta, digamma_alpha, digamma_beta, digamma_sum);

    // SAFETY: Caller guarantees results points to valid memory for 3 f64 values
    unsafe {
        *results.add(0) = x_grad;
        *results.add(1) = alpha_grad;
        *results.add(2) = beta_grad;
    }
}

/// External function wrapper for uniform distribution gradients.
///
/// # Safety
/// This function must be called with valid f64 values and a properly allocated results array.
/// The `results` array must have capacity for at least 2 f64 values.
///
/// # Arguments
/// * `x` - The observed value
/// * `min` - Lower bound parameter
/// * `max` - Upper bound parameter
/// * `results` - Output array for [min_grad, max_grad]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uniform_gradients_extern(x: f64, min: f64, max: f64, results: *mut f64) {
    let (min_grad, max_grad) = gradient_math::uniform_gradients(x, min, max);

    // SAFETY: Caller guarantees results points to valid memory for 2 f64 values
    unsafe {
        *results.add(0) = min_grad;
        *results.add(1) = max_grad;
    }
}

/// External function wrapper for Bernoulli distribution gradient.
///
/// # Safety
/// This function must be called with valid f64 values.
///
/// # Arguments
/// * `x` - The observed value (0 or 1)
/// * `p` - Success probability parameter
///
/// # Returns
/// The gradient ∂log_pmf/∂p
#[unsafe(no_mangle)]
pub extern "C" fn bernoulli_gradient_extern(x: f64, p: f64) -> f64 {
    gradient_math::bernoulli_gradient(x, p)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_normal_gradients_extern() {
        let mut results = [0.0; 3];
        unsafe {
            normal_gradients_extern(1.0, 0.0, 1.0, results.as_mut_ptr());
        }

        // For Normal(1|0,1): expected gradients are [-1.0, 1.0, 0.0]
        assert_relative_eq!(results[0], -1.0); // x_grad
        assert_relative_eq!(results[1], 1.0); // mu_grad
        assert_relative_eq!(results[2], 0.0); // sigma_grad
    }

    #[test]
    fn test_uniform_gradients_extern() {
        let mut results = [0.0; 2];
        unsafe {
            uniform_gradients_extern(0.5, 0.0, 1.0, results.as_mut_ptr());
        }

        // For Uniform(0.5|0,1): expected gradients are [1.0, -1.0]
        assert_relative_eq!(results[0], 1.0); // min_grad
        assert_relative_eq!(results[1], -1.0); // max_grad
    }

    #[test]
    fn test_bernoulli_gradient_extern() {
        // Test success case (x=1)
        let grad = bernoulli_gradient_extern(1.0, 0.5);
        assert_relative_eq!(grad, 2.0); // 1/0.5 = 2.0

        // Test failure case (x=0)
        let grad = bernoulli_gradient_extern(0.0, 0.5);
        assert_relative_eq!(grad, -2.0); // -1/(1-0.5) = -2.0
    }
}
