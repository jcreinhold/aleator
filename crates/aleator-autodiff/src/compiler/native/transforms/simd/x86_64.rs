//! x86-64 SIMD implementations using AVX2 instructions.
//!
//! This module provides optimized implementations for x86-64 processors
//! with AVX2 and FMA support.

use super::TransformConstants;
use crate::compiler::native::transforms::scalar::ScalarTransforms;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256d, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm256_add_epi64, _mm256_add_pd, _mm256_castpd_si256,
    _mm256_castsi256_pd, _mm256_cvtepi32_epi64, _mm256_cvtpd_epi32, _mm256_div_pd, _mm256_fmadd_pd, _mm256_fmsub_pd,
    _mm256_loadu_pd, _mm256_max_pd, _mm256_min_pd, _mm256_mul_pd, _mm256_round_pd, _mm256_set1_pd, _mm256_setzero_pd,
    _mm256_slli_epi64, _mm256_storeu_pd, _mm256_sub_pd,
};

/// Process 4 exp transforms in parallel using AVX2.
///
/// # Safety
///
/// Caller must ensure:
/// - The CPU supports AVX2 and FMA instructions
/// - Input and output slices have the same length
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub unsafe fn exp_batch_avx2(inputs: &[f64], outputs: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        let chunks_in = inputs.chunks_exact(4);
        let chunks_out = outputs.chunks_exact_mut(4);

        for (input_chunk, output_chunk) in chunks_in.zip(chunks_out) {
            let x = unsafe { _mm256_loadu_pd(input_chunk.as_ptr()) };
            let result = unsafe { exp_avx2_f64(x) };
            unsafe { _mm256_storeu_pd(output_chunk.as_mut_ptr(), result) };
        }

        // Handle remainder with scalar
        let remainder_start = inputs.len() - (inputs.len() % 4);
        for i in remainder_start..inputs.len() {
            outputs[i] = inputs[i].exp();
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        for (i, &x) in inputs.iter().enumerate() {
            outputs[i] = x.exp();
        }
    }
}

/// Process 4 sigmoid transforms in parallel using AVX2.
///
/// # Safety
///
/// Caller must ensure:
/// - The CPU supports AVX2 and FMA instructions
/// - Input and output slices have the same length
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub unsafe fn sigmoid_batch_avx2(inputs: &[f64], outputs: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        let chunks_in = inputs.chunks_exact(4);
        let chunks_out = outputs.chunks_exact_mut(4);

        for (input_chunk, output_chunk) in chunks_in.zip(chunks_out) {
            let x = unsafe { _mm256_loadu_pd(input_chunk.as_ptr()) };
            let result = unsafe { sigmoid_avx2_f64(x) };
            unsafe { _mm256_storeu_pd(output_chunk.as_mut_ptr(), result) };
        }

        // Handle remainder with scalar
        let remainder_start = inputs.len() - (inputs.len() % 4);
        for i in remainder_start..inputs.len() {
            outputs[i] = ScalarTransforms::sigmoid_fast(inputs[i]);
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    {
        for (i, &x) in inputs.iter().enumerate() {
            outputs[i] = ScalarTransforms::sigmoid_fast(x);
        }
    }
}

/// Vectorized exp for 4 f64 values using AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn exp_avx2_f64(x: __m256d) -> __m256d {
    // Constants
    let inv_ln2 = _mm256_set1_pd(TransformConstants::INV_LN2);
    let ln2_hi = _mm256_set1_pd(TransformConstants::LN2_HI);
    let ln2_lo = _mm256_set1_pd(TransformConstants::LN2_LO);

    // Range reduction: k = round(x / ln(2))
    let x_over_ln2 = _mm256_mul_pd(x, inv_ln2);
    let k = _mm256_round_pd(x_over_ln2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

    // Extended precision Cody-Waite reduction
    let lo = _mm256_mul_pd(k, ln2_lo);
    let r = _mm256_sub_pd(_mm256_sub_pd(x, _mm256_mul_pd(k, ln2_hi)), lo);

    // Polynomial evaluation (Horner's method)
    let c1 = _mm256_set1_pd(TransformConstants::EXP_P[1]);
    let c2 = _mm256_set1_pd(TransformConstants::EXP_P[2]);
    let c3 = _mm256_set1_pd(TransformConstants::EXP_P[3]);
    let c4 = _mm256_set1_pd(TransformConstants::EXP_P[4]);
    let c5 = _mm256_set1_pd(TransformConstants::EXP_P[5]);
    let one = _mm256_set1_pd(1.0);

    let mut p = c5;
    p = _mm256_fmadd_pd(p, r, c4);
    p = _mm256_fmadd_pd(p, r, c3);
    p = _mm256_fmadd_pd(p, r, c2);
    p = _mm256_fmadd_pd(p, r, c1);
    let exp_r = _mm256_fmadd_pd(p, r, one);

    // Scale by 2^k
    unsafe { scale_by_power_of_two_avx2(exp_r, k) }
}

/// AVX2 power-of-two scaling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_by_power_of_two_avx2(value: __m256d, exponent: __m256d) -> __m256d {
    // Convert to integer
    let k_i64 = _mm256_cvtpd_epi32(exponent);
    let k_i64_full = _mm256_cvtepi32_epi64(k_i64);

    // Shift to exponent position
    let k_shifted = _mm256_slli_epi64(k_i64_full, TransformConstants::MANTISSA_BITS);

    // Add to value's exponent
    let value_bits = _mm256_castpd_si256(value);
    let result_bits = _mm256_add_epi64(value_bits, k_shifted);

    _mm256_castsi256_pd(result_bits)
}

/// Vectorized sigmoid for 4 f64 values using AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sigmoid_avx2_f64(x: __m256d) -> __m256d {
    let one = _mm256_set1_pd(1.0);
    let epsilon = _mm256_set1_pd(TransformConstants::EPSILON);
    let one_minus_epsilon = _mm256_set1_pd(1.0 - TransformConstants::EPSILON);

    // Compute exp(-x)
    let neg_x = _mm256_sub_pd(_mm256_setzero_pd(), x);
    let exp_neg_x = unsafe { exp_avx2_f64(neg_x) };

    // 1 + exp(-x)
    let denominator = _mm256_add_pd(one, exp_neg_x);

    // 1 / (1 + exp(-x))
    let sigmoid = _mm256_div_pd(one, denominator);

    // Clamp to (epsilon, 1-epsilon)
    let clamped_low = _mm256_max_pd(sigmoid, epsilon);
    _mm256_min_pd(clamped_low, one_minus_epsilon)
}
