//! ARM64/NEON SIMD implementations for Apple Silicon and other ARM processors.
//!
//! This module provides optimized implementations using ARM NEON intrinsics
//! for autodiff-specific operations, primarily fused value+jacobian computations.
//!
//! Basic operations (exp, sigmoid) are delegated to aleator-simd for code reuse.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]
// All unsafe blocks are now properly documented with safety contracts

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
#[cfg(target_arch = "aarch64")]
pub unsafe fn sigmoid_with_jacobian_neon(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    // First compute sigmoid(x) using aleator-simd
    aleator_simd::transforms::sigmoid_batch(inputs, values);

    // Compute log_jacobian = log(sigmoid * (1 - sigmoid)) using NEON intrinsics
    let chunks_val = values.chunks_exact(2);
    let chunks_jac = jacobians.chunks_exact_mut(2);

    for (val_chunk, jac_chunk) in chunks_val.zip(chunks_jac) {
        // SAFETY: ARM NEON intrinsics are safe to use because:
        // 1. We're on ARM64 architecture (guaranteed by cfg)
        // 2. chunks_exact ensures each chunk is exactly 2 f64 elements
        // 3. f64 has the same alignment and size requirements as the NEON vector type
        // 4. The arrays are properly aligned and sized by chunks_exact
        let sigmoid = unsafe {
            debug_assert_eq!(val_chunk.len(), 2, "Value chunk must be exactly 2 elements");
            debug_assert!(
                val_chunk.as_ptr() as usize % std::mem::align_of::<f64>() == 0,
                "Value chunk must be aligned"
            );
            vld1q_f64(val_chunk.as_ptr())
        };

        // Compute log_jacobian = log(sigmoid * (1 - sigmoid)) vectorized
        let one = unsafe { vdupq_n_f64(1.0) };
        let one_minus_sigmoid = unsafe { vsubq_f64(one, sigmoid) };
        let product = unsafe { vmulq_f64(sigmoid, one_minus_sigmoid) };

        // Store the product back and compute logarithm
        // Note: NEON doesn't have a native log instruction, so we extract and use scalar log
        let mut prod_array = [0.0f64; 2];
        unsafe {
            let prod_ptr = prod_array.as_mut_ptr();
            debug_assert!(
                prod_ptr as usize % std::mem::align_of::<f64>() == 0,
                "Product array must be aligned"
            );
            vst1q_f64(prod_ptr, product);
        }

        // Compute logarithm on extracted values
        let log_jac = [prod_array[0].ln(), prod_array[1].ln()];

        // Store the log jacobian values using NEON
        unsafe {
            debug_assert_eq!(jac_chunk.len(), 2, "Jacobian chunk must be exactly 2 elements");
            let jac_ptr = jac_chunk.as_mut_ptr();
            debug_assert!(
                jac_ptr as usize % std::mem::align_of::<f64>() == 0,
                "Jacobian chunk must be aligned"
            );
            debug_assert!(
                log_jac.as_ptr() as usize % std::mem::align_of::<f64>() == 0,
                "Log jacobian array must be aligned"
            );
            vst1q_f64(jac_ptr, vld1q_f64(log_jac.as_ptr()));
        }
    }

    // Handle remainder (if values.len() is odd)
    let remainder_start = values.len() - (values.len() % 2);
    for i in remainder_start..values.len() {
        let sigmoid = values[i];
        jacobians[i] = sigmoid.ln() + (1.0f64 - sigmoid).ln();
    }
}

/// Fallback implementation for non-ARM64 architectures
#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn sigmoid_with_jacobian_neon(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    // First compute sigmoid(x)
    aleator_simd::transforms::sigmoid_batch(inputs, values);

    // Compute log_jacobian = log(sigmoid * (1 - sigmoid)) using scalar operations
    for i in 0..values.len() {
        let sigmoid = values[i];
        jacobians[i] = sigmoid.ln() + (1.0 - sigmoid).ln();
    }
}
