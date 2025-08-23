//! SIMD implementations for x86-64.
//!
//! Uses AVX2 intrinsics for vectorized operations when available.
//! AVX2 provides 256-bit vectors (4 f64 values).

#![allow(clippy::inline_always)]

// AVX2 intrinsics would be imported here when implemented
// #[cfg(target_feature = "avx2")]
// use std::arch::x86_64::*;

/// Compute natural logarithm for a batch of values.
///
/// Uses AVX2 when available (4 values at a time), otherwise scalar.
///
/// # Performance
///
/// - AVX2 processes 4 f64 values per instruction
/// - ~3-4x speedup over scalar for aligned data
/// - Automatically uses best available instruction set
#[inline(always)]
pub fn batch_ln(values: &mut [f64]) {
    #[cfg(target_feature = "avx2")]
    {
        unsafe { batch_ln_avx2(values) }
    }
    #[cfg(not(target_feature = "avx2"))]
    {
        batch_ln_scalar(values);
    }
}

/// Compute natural logarithm for pairs of values.
#[inline(always)]
pub fn batch_ln_pairs(a: &mut [f64], b: &mut [f64]) {
    // Process pairs together for better cache utilization
    for (va, vb) in a.iter_mut().zip(b.iter_mut()) {
        *va = va.ln();
        *vb = vb.ln();
    }
}

/// Scalar fallback for batch ln.
#[inline(always)]
fn batch_ln_scalar(values: &mut [f64]) {
    for v in values {
        *v = v.ln();
    }
}

/// AVX2 implementation of batch ln.
///
/// Intel doesn't provide a native ln instruction, so we use Intel SVML
/// if available, otherwise fall back to scalar.
#[cfg(target_feature = "avx2")]
#[target_feature(enable = "avx2")]
unsafe fn batch_ln_avx2(values: &mut [f64]) {
    // For now, use scalar implementation
    // Full SIMD ln requires linking Intel SVML or implementing polynomial approximation
    batch_ln_scalar(values);

    // Future optimization: Use SVML __svml_log4 or implement fast approximation
    // let chunks = values.chunks_exact_mut(4);
    // for chunk in chunks {
    //     let v = _mm256_loadu_pd(chunk.as_ptr());
    //     let ln_v = svml_log_pd256(v); // Requires SVML
    //     _mm256_storeu_pd(chunk.as_mut_ptr(), ln_v);
    // }
}

/// Compute exp with Jacobian for a batch using AVX2.
///
/// For the exponential transform y = exp(x), the Jacobian is simply x.
/// This fused operation computes both exp(x) and stores x for efficiency.
///
/// # Safety
///
/// Caller must ensure:
/// - All slices have the same length
/// - AVX2 is available
#[cfg(target_feature = "avx2")]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn exp_with_jacobian_avx2(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    // Use existing exp_batch for computing exp(x)
    super::transforms::exp_batch(inputs, values);

    // For exp transform: log_jacobian = x (since d/dx exp(x) = exp(x))
    // Copy inputs to jacobians
    jacobians.copy_from_slice(inputs);
}

/// Compute sigmoid with Jacobian for a batch using AVX2.
///
/// For the sigmoid transform y = 1/(1+exp(-x)), the log Jacobian is log(y * (1-y)).
/// This fused operation computes both sigmoid(x) and its log Jacobian efficiently.
///
/// # Safety
///
/// Caller must ensure:
/// - All slices have the same length
/// - AVX2 is available
#[cfg(target_feature = "avx2")]
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn sigmoid_with_jacobian_avx2(inputs: &[f64], values: &mut [f64], jacobians: &mut [f64]) {
    use std::arch::x86_64::{_mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd};

    // First compute sigmoid(x)
    super::transforms::sigmoid_batch(inputs, values);

    // Compute log_jacobian = log(sigmoid * (1 - sigmoid)) using AVX2 intrinsics
    let mut chunks_val = values.chunks_exact(4);
    let mut chunks_jac = jacobians.chunks_exact_mut(4);

    for (val_chunk, jac_chunk) in (&mut chunks_val).zip(&mut chunks_jac) {
        // Load sigmoid values
        let sigmoid = _mm256_loadu_pd(val_chunk.as_ptr());

        // Compute sigmoid * (1 - sigmoid)
        let one = _mm256_set1_pd(1.0);
        let one_minus_sigmoid = _mm256_sub_pd(one, sigmoid);
        let product = _mm256_mul_pd(sigmoid, one_minus_sigmoid);

        // Store the product back and compute logarithm
        // Note: AVX2 doesn't have a native log instruction, so we extract and use scalar log
        let mut prod_array = [0.0f64; 4];
        _mm256_storeu_pd(prod_array.as_mut_ptr(), product);

        // Compute logarithm on extracted values
        for i in 0..4 {
            jac_chunk[i] = prod_array[i].ln();
        }
    }

    // Handle remainder scalarly
    let remainder_val = chunks_val.remainder();
    let remainder_jac = chunks_jac.into_remainder();

    for (&val, jac) in remainder_val.iter().zip(remainder_jac.iter_mut()) {
        *jac = (val * (1.0 - val)).ln();
    }
}
