#![allow(clippy::indexing_slicing)]
#![allow(clippy::undocumented_unsafe_blocks)] // SIMD module uses platform intrinsics

use std::f64;

#[cfg(all(target_arch = "aarch64", feature = "simd"))]
pub mod aarch64;

#[cfg(all(target_arch = "x86_64", feature = "simd"))]
pub mod x86_64;

/// Batch processing interface that selects the best implementation.
///
/// Basic operations (exp, sigmoid) delegate to aleator-simd for optimal performance.
/// Fused jacobian operations remain here as they are autodiff-specific.
pub struct BatchTransforms;

impl BatchTransforms {
    /// Process multiple exp transforms in parallel.
    ///
    /// Delegates to aleator-simd which automatically selects the best SIMD implementation.
    #[inline]
    pub fn exp_batch(inputs: &[f64], outputs: &mut [f64]) {
        #[cfg(feature = "simd")]
        {
            aleator_simd::transforms::exp_batch(inputs, outputs);
        }
        #[cfg(not(feature = "simd"))]
        {
            // Fallback to scalar implementation
            for (input, output) in inputs.iter().zip(outputs.iter_mut()) {
                *output = input.exp();
            }
        }
    }

    /// Process multiple sigmoid transforms in parallel.
    ///
    /// Delegates to aleator-simd which automatically selects the best SIMD implementation.
    #[inline]
    pub fn sigmoid_batch(inputs: &[f64], outputs: &mut [f64]) {
        #[cfg(feature = "simd")]
        {
            aleator_simd::transforms::sigmoid_batch(inputs, outputs);
        }
        #[cfg(not(feature = "simd"))]
        {
            // Fallback to scalar implementation
            for (input, output) in inputs.iter().zip(outputs.iter_mut()) {
                *output = 1.0 / (1.0 + (-input).exp());
            }
        }
    }

    /// Fused exp with jacobian computation for autodiff.
    ///
    /// This is an autodiff-specific operation that computes both the value
    /// and the log-jacobian in a single pass.
    #[inline]
    pub fn exp_with_jacobian(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        {
            // NEON is always available on ARM64/Apple Silicon
            unsafe { aarch64::exp_with_jacobian_neon(inputs, values, jacobians) }
        }

        #[cfg(all(target_arch = "x86_64", feature = "simd"))]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                unsafe { x86_64::exp_with_jacobian_avx2(inputs, values, jacobians) }
            } else {
                Self::exp_with_jacobian_scalar(inputs, values, jacobians);
            }
        }

        #[cfg(any(not(feature = "simd"), not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
        Self::exp_with_jacobian_scalar(inputs, values, jacobians);
    }

    /// Fused sigmoid with jacobian computation for autodiff.
    ///
    /// This is an autodiff-specific operation that computes both the value
    /// and the log-jacobian in a single pass.
    #[inline]
    pub fn sigmoid_with_jacobian(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        {
            // NEON is always available on ARM64/Apple Silicon
            unsafe { aarch64::sigmoid_with_jacobian_neon(inputs, values, jacobians) }
        }

        #[cfg(all(target_arch = "x86_64", feature = "simd"))]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                unsafe { x86_64::sigmoid_with_jacobian_avx2(inputs, values, jacobians) }
            } else {
                Self::sigmoid_with_jacobian_scalar(inputs, values, jacobians);
            }
        }

        #[cfg(any(not(feature = "simd"), not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
        Self::sigmoid_with_jacobian_scalar(inputs, values, jacobians);
    }

    /// Scalar fallback for exp with jacobian.
    #[allow(dead_code)]
    fn exp_with_jacobian_scalar(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
        for (i, &x) in inputs.iter().enumerate() {
            values[i] = x.exp();
            jacobians[i] = x; // log|dy/dx| = log(exp(x)) = x
        }
    }

    /// Scalar fallback for sigmoid with jacobian.
    #[allow(dead_code)]
    fn sigmoid_with_jacobian_scalar(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
        for (i, &x) in inputs.iter().enumerate() {
            let sigmoid = super::scalar::ScalarTransforms::sigmoid_fast(x);
            values[i] = sigmoid;
            jacobians[i] = sigmoid.ln() + (1.0 - sigmoid).ln();
        }
    }
}
