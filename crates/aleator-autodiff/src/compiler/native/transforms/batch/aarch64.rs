//! ARM64/NEON SIMD implementations for Apple Silicon and other ARM processors.
//!
//! This module provides optimized implementations using ARM NEON intrinsics
//! for autodiff-specific operations, primarily fused value+jacobian computations.
//!
//! Basic operations (exp, sigmoid) are delegated to aleator-simd for code reuse.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::undocumented_unsafe_blocks)] // SIMD intrinsics require unsafe by design

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{vdupq_n_f64, vld1q_f64, vmulq_f64, vst1q_f64, vsubq_f64};

/// Process 2 exp transforms in parallel using NEON.
///
/// Delegates to aleator-simd for the core computation.
///
/// # Safety
///
/// Caller must ensure:
/// - Input and output slices have the same length
/// - NEON is available (always true on ARM64)
#[inline]
pub unsafe fn exp_batch_neon(inputs: &[f64], outputs: &mut [f64]) {
    // Delegate to aleator-simd for the optimized implementation
    aleator_simd::transforms::exp_batch(inputs, outputs);
}

/// Process 2 sigmoid transforms in parallel using NEON.
///
/// Delegates to aleator-simd for the core computation.
///
/// # Safety
///
/// Caller must ensure:
/// - Input and output slices have the same length
/// - NEON is available (always true on ARM64)
#[inline]
pub unsafe fn sigmoid_batch_neon(inputs: &[f64], outputs: &mut [f64]) {
    // Delegate to aleator-simd for the optimized implementation
    aleator_simd::transforms::sigmoid_batch(inputs, outputs);
}

/// **Fused exp+jacobian** computation for maximum efficiency.
///
/// This operation is specific to automatic differentiation and combines
/// value and jacobian computation in a single pass for better performance.
///
/// # Safety
///
/// Caller must ensure:
/// - All slices have the same length
/// - NEON is available (always true on ARM64)
#[inline]
pub unsafe fn exp_with_jacobian_neon(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    // First compute exp(x) using aleator-simd
    aleator_simd::transforms::exp_batch(inputs, values);

    // For exp transform: log_jacobian = x (since d/dx exp(x) = exp(x))
    // Copy inputs to jacobians
    jacobians.copy_from_slice(inputs);
}

/// Fused sigmoid+jacobian computation.
///
/// This operation is specific to automatic differentiation and combines
/// value and jacobian computation in a single pass for better performance.
///
/// # Safety
///
/// Caller must ensure:
/// - All slices have the same length
/// - NEON is available (always true on ARM64)
#[inline]
pub unsafe fn sigmoid_with_jacobian_neon(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    // First compute sigmoid(x) using aleator-simd
    aleator_simd::transforms::sigmoid_batch(inputs, values);

    // Compute log_jacobian = log(sigmoid * (1 - sigmoid))
    let chunks_val = values.chunks_exact(2);
    let chunks_jac = jacobians.chunks_exact_mut(2);

    for (val_chunk, jac_chunk) in chunks_val.zip(chunks_jac) {
        let sigmoid = unsafe { vld1q_f64(val_chunk.as_ptr()) };

        // Compute log_jacobian = log(sigmoid * (1 - sigmoid)) vectorized
        let one = unsafe { vdupq_n_f64(1.0) };
        let one_minus_sigmoid = unsafe { vsubq_f64(one, sigmoid) };
        let product = unsafe { vmulq_f64(sigmoid, one_minus_sigmoid) };

        // Vectorized logarithm
        let mut prod_array = [0.0f64; 2];
        unsafe { vst1q_f64(prod_array.as_mut_ptr(), product) };
        let log_jac = [prod_array[0].ln(), prod_array[1].ln()];

        unsafe { vst1q_f64(jac_chunk.as_mut_ptr(), vld1q_f64(log_jac.as_ptr())) };
    }

    // Handle remainder
    let remainder_start = values.len() - (values.len() % 2);
    for i in remainder_start..values.len() {
        let sigmoid = values[i];
        jacobians[i] = sigmoid.ln() + (1.0f64 - sigmoid).ln();
    }
}
