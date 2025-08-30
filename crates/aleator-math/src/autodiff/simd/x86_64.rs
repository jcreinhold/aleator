//! x86-64 AVX implementations for transforms.

use std::arch::x86_64::*;

// Mathematical constants for optimized transforms
const LN2_HI: f64 = 0.693_147_180_369_123_8;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
const INV_LN2: f64 = 1.442_695_040_888_963_4;
const EPSILON: f64 = 1e-7;
const MANTISSA_BITS: i32 = 52;

// Optimized polynomial coefficients for exp(x) on [-ln(2)/2, ln(2)/2]
const EXP_P: [f64; 6] = [
    1.0,
    1.0,
    0.5,
    0.166_666_666_666_666_66,
    0.041_666_666_666_666_505,
    0.008_333_333_333_333_321,
];

/// Process 4 exp transforms in parallel using AVX2+FMA.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub unsafe fn exp_batch_avx(inputs: &[f64], outputs: &mut [f64]) {
    let chunks_in = inputs.chunks_exact(4);
    let chunks_out = outputs.chunks_exact_mut(4);

    for (input_chunk, output_chunk) in chunks_in.zip(chunks_out) {
        let x = _mm256_loadu_pd(input_chunk.as_ptr());
        let result = exp_avx2_f64(x);
        _mm256_storeu_pd(output_chunk.as_mut_ptr(), result);
    }

    // Handle remainder with scalar
    let remainder_start = inputs.len() - (inputs.len() % 4);
    for i in remainder_start..inputs.len() {
        outputs[i] = inputs[i].exp();
    }
}

/// Fully-vectorized exp for 4 f64 values using AVX2
unsafe fn exp_avx2_f64(x: __m256d) -> __m256d {
    // Range reduction
    let inv_ln2 = _mm256_set1_pd(INV_LN2);
    let ln2_hi = _mm256_set1_pd(LN2_HI);
    let ln2_lo = _mm256_set1_pd(LN2_LO);

    let x_over_ln2 = _mm256_mul_pd(x, inv_ln2);
    let k = _mm256_round_pd(x_over_ln2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

    // Extended precision Cody-Waite reduction
    let hi = _mm256_fnmadd_pd(k, ln2_hi, x);
    let lo = _mm256_mul_pd(k, ln2_lo);
    let r = _mm256_sub_pd(hi, lo);

    // Polynomial evaluation
    let c1 = _mm256_set1_pd(EXP_P[1]);
    let c2 = _mm256_set1_pd(EXP_P[2]);
    let c3 = _mm256_set1_pd(EXP_P[3]);
    let c4 = _mm256_set1_pd(EXP_P[4]);
    let c5 = _mm256_set1_pd(EXP_P[5]);
    let one = _mm256_set1_pd(1.0);

    // Horner's method with FMA
    let mut p = c5;
    p = _mm256_fmadd_pd(p, r, c4);
    p = _mm256_fmadd_pd(p, r, c3);
    p = _mm256_fmadd_pd(p, r, c2);
    p = _mm256_fmadd_pd(p, r, c1);
    let exp_r = _mm256_fmadd_pd(p, r, one);

    // 2^k scaling
    scale_by_power_of_two_avx2(exp_r, k)
}

/// AVX2 power-of-two scaling with bit manipulation
unsafe fn scale_by_power_of_two_avx2(value: __m256d, exponent: __m256d) -> __m256d {
    let k_i32 = _mm256_cvtpd_epi32(exponent);
    let k_i64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(k_i32));
    let k_shifted = _mm256_slli_epi64(k_i64, MANTISSA_BITS);

    let value_bits = _mm256_castpd_si256(value);
    let result_bits = _mm256_add_epi64(value_bits, k_shifted);
    let result = _mm256_castsi256_pd(result_bits);

    handle_exp_edge_cases_avx2(result, k_i64)
}

/// AVX2 edge case handling for exp overflow/underflow
unsafe fn handle_exp_edge_cases_avx2(normal_result: __m256d, k_i64: __m256i) -> __m256d {
    let underflow_threshold = _mm256_set1_epi64x(-1022);
    let overflow_threshold = _mm256_set1_epi64x(1023);
    let zero = _mm256_setzero_pd();
    let infinity = _mm256_set1_pd(f64::INFINITY);

    // Check for underflow
    let underflow_mask = _mm256_cmpgt_epi64(underflow_threshold, k_i64);
    let underflow_mask_pd = _mm256_castsi256_pd(underflow_mask);
    let with_underflow = _mm256_blendv_pd(normal_result, zero, underflow_mask_pd);

    // Check for overflow
    let overflow_mask = _mm256_cmpgt_epi64(k_i64, overflow_threshold);
    let overflow_mask_pd = _mm256_castsi256_pd(overflow_mask);

    _mm256_blendv_pd(with_underflow, infinity, overflow_mask_pd)
}

/// Process 4 sigmoid transforms in parallel using AVX2+FMA.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub unsafe fn sigmoid_batch_avx(inputs: &[f64], outputs: &mut [f64]) {
    let chunks_in = inputs.chunks_exact(4);
    let chunks_out = outputs.chunks_exact_mut(4);

    for (input_chunk, output_chunk) in chunks_in.zip(chunks_out) {
        let x = _mm256_loadu_pd(input_chunk.as_ptr());
        let result = sigmoid_avx2_f64(x);
        _mm256_storeu_pd(output_chunk.as_mut_ptr(), result);
    }

    let remainder_start = inputs.len() - (inputs.len() % 4);
    for i in remainder_start..inputs.len() {
        outputs[i] = sigmoid_scalar_fast(inputs[i]);
    }
}

/// Vectorized sigmoid using AVX2
unsafe fn sigmoid_avx2_f64(x: __m256d) -> __m256d {
    let one = _mm256_set1_pd(1.0);
    let epsilon = _mm256_set1_pd(EPSILON);
    let one_minus_epsilon = _mm256_set1_pd(1.0 - EPSILON);
    let zero = _mm256_setzero_pd();

    // Compute exp(-x)
    let neg_x = _mm256_sub_pd(zero, x);
    let exp_neg_x = exp_avx2_f64(neg_x);

    // Compute 1 + exp(-x)
    let denominator = _mm256_add_pd(one, exp_neg_x);

    // Compute 1 / (1 + exp(-x))
    let sigmoid = _mm256_div_pd(one, denominator);

    // Clamp to [epsilon, 1-epsilon]
    let clamped_low = _mm256_max_pd(sigmoid, epsilon);
    _mm256_min_pd(clamped_low, one_minus_epsilon)
}

/// Fast sigmoid scalar fallback
fn sigmoid_scalar_fast(x: f64) -> f64 {
    let clamped = x.clamp(-20.0, 20.0);
    1.0 / (1.0 + (-clamped).exp())
}

/// Process 4 tanh transforms in parallel using AVX2+FMA.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub unsafe fn tanh_batch_avx(inputs: &[f64], outputs: &mut [f64]) {
    let chunks_in = inputs.chunks_exact(4);
    let chunks_out = outputs.chunks_exact_mut(4);

    for (input_chunk, output_chunk) in chunks_in.zip(chunks_out) {
        let x = _mm256_loadu_pd(input_chunk.as_ptr());
        let result = tanh_avx2_f64(x);
        _mm256_storeu_pd(output_chunk.as_mut_ptr(), result);
    }

    let remainder_start = inputs.len() - (inputs.len() % 4);
    for i in remainder_start..inputs.len() {
        outputs[i] = inputs[i].tanh();
    }
}

/// Vectorized tanh using AVX2
unsafe fn tanh_avx2_f64(x: __m256d) -> __m256d {
    let two = _mm256_set1_pd(2.0);
    let one = _mm256_set1_pd(1.0);

    // Compute exp(2x)
    let two_x = _mm256_mul_pd(x, two);
    let exp_2x = exp_avx2_f64(two_x);

    // tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
    let numerator = _mm256_sub_pd(exp_2x, one);
    let denominator = _mm256_add_pd(exp_2x, one);

    _mm256_div_pd(numerator, denominator)
}

/// Natural logarithm for a batch of values
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn ln_batch_avx(values: &mut [f64]) {
    // For now, use scalar implementation
    // TODO: Implement vectorized ln using polynomial approximation
    for v in values {
        *v = v.ln();
    }
}
