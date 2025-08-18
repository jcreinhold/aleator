//! x86-64 SIMD implementations using AVX2 instructions.
//!
//! This module provides optimized implementations for x86-64 processors
//! with AVX2 and FMA support, focusing on autodiff-specific fused operations.
//!
//! Basic operations (exp, sigmoid) are delegated to aleator-simd for code reuse.

use crate::compiler::native::transforms::scalar::ScalarTransforms;

/// Process 4 exp transforms in parallel using AVX2.
///
/// Delegates to aleator-simd for the core computation.
///
/// # Safety
///
/// Caller must ensure:
/// - The CPU supports AVX2 and FMA instructions
/// - Input and output slices have the same length
#[inline]
pub unsafe fn exp_batch_avx2(inputs: &[f64], outputs: &mut [f64]) {
    // Delegate to aleator-simd for the optimized implementation
    aleator_simd::transforms::exp_batch(inputs, outputs);
}

/// Process 4 sigmoid transforms in parallel using AVX2.
///
/// Delegates to aleator-simd for the core computation.
///
/// # Safety
///
/// Caller must ensure:
/// - The CPU supports AVX2 and FMA instructions
/// - Input and output slices have the same length
#[inline]
pub unsafe fn sigmoid_batch_avx2(inputs: &[f64], outputs: &mut [f64]) {
    // Delegate to aleator-simd for the optimized implementation
    aleator_simd::transforms::sigmoid_batch(inputs, outputs);
}

/// **Fused exp+jacobian** computation for AVX2.
///
/// This operation is specific to automatic differentiation and combines
/// value and jacobian computation in a single pass for better performance.
///
/// # Safety
///
/// Caller must ensure:
/// - All slices have the same length
/// - AVX2 and FMA are available
#[inline]
pub unsafe fn exp_with_jacobian_avx2(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    // First compute exp(x) using aleator-simd
    aleator_simd::transforms::exp_batch(inputs, values);

    // For exp transform: log_jacobian = x (since d/dx exp(x) = exp(x))
    // Copy inputs to jacobians
    jacobians.copy_from_slice(inputs);
}

/// Fused sigmoid+jacobian computation for AVX2.
///
/// This operation is specific to automatic differentiation and combines
/// value and jacobian computation in a single pass for better performance.
///
/// # Safety
///
/// Caller must ensure:
/// - All slices have the same length
/// - AVX2 and FMA are available
#[inline]
pub unsafe fn sigmoid_with_jacobian_avx2(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    // First compute sigmoid(x) using aleator-simd
    aleator_simd::transforms::sigmoid_batch(inputs, values);

    // Compute log_jacobian = log(sigmoid * (1 - sigmoid))
    for i in 0..values.len() {
        let sigmoid = values[i];
        jacobians[i] = sigmoid.ln() + (1.0f64 - sigmoid).ln();
    }
}
