//! ARM NEON implementations for transforms.

use std::{
    arch::aarch64::{
        float64x2_t, int64x2_t, vaddq_f64, vaddq_s64, vbslq_f64, vcgtq_s64, vcltq_s64, vcvtq_s64_f64, vdupq_n_f64,
        vdupq_n_s64, vfmaq_f64, vfmsq_f64, vld1q_f64, vmaxq_f64, vminq_f64, vmulq_f64, vnegq_f64, vrecpeq_f64,
        vreinterpretq_f64_s64, vreinterpretq_s64_f64, vrndnq_f64, vshlq_n_s64, vst1q_f64, vsubq_f64,
    },
    f64::consts::LOG2_E,
};

// Mathematical constants for optimized transforms
const LN2_HI: f64 = 0.693_147_180_369_123_8;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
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

/// Process 2 exp transforms in parallel using pure NEON operations.
#[target_feature(enable = "neon")]
#[inline]
pub unsafe fn exp_batch_neon(inputs: &[f64], outputs: &mut [f64]) {
    unsafe {
        let chunks_in = inputs.chunks_exact(2);
        let chunks_out = outputs.chunks_exact_mut(2);

        for (input_chunk, output_chunk) in chunks_in.zip(chunks_out) {
            let x = vld1q_f64(input_chunk.as_ptr());
            let result = exp_neon_f64(x);
            vst1q_f64(output_chunk.as_mut_ptr(), result);
        }

        // Handle remainder with scalar
        let remainder_start = inputs.len() - (inputs.len() % 2);
        for i in remainder_start..inputs.len() {
            outputs[i] = inputs[i].exp();
        }
    }
}

/// Fully-vectorized exp for 2 f64 values using NEON
unsafe fn exp_neon_f64(x: float64x2_t) -> float64x2_t {
    unsafe {
        // Range reduction
        let inv_ln2 = vdupq_n_f64(LOG2_E);
        let ln2_hi = vdupq_n_f64(LN2_HI);
        let ln2_lo = vdupq_n_f64(LN2_LO);

        let x_over_ln2 = vmulq_f64(x, inv_ln2);
        let k = vrndnq_f64(x_over_ln2);

        // Extended precision Cody-Waite reduction
        let hi = vfmsq_f64(x, k, ln2_hi);
        let lo = vmulq_f64(k, ln2_lo);
        let r = vsubq_f64(hi, lo);

        // Polynomial evaluation
        let c1 = vdupq_n_f64(EXP_P[1]);
        let c2 = vdupq_n_f64(EXP_P[2]);
        let c3 = vdupq_n_f64(EXP_P[3]);
        let c4 = vdupq_n_f64(EXP_P[4]);
        let c5 = vdupq_n_f64(EXP_P[5]);
        let one = vdupq_n_f64(1.0);

        // Horner's method
        let mut p = c5;
        p = vfmaq_f64(c4, p, r);
        p = vfmaq_f64(c3, p, r);
        p = vfmaq_f64(c2, p, r);
        p = vfmaq_f64(c1, p, r);
        let exp_r = vfmaq_f64(one, p, r);

        // 2^k scaling
        scale_by_power_of_two_neon(exp_r, k)
    }
}

/// Pure NEON power-of-two scaling
unsafe fn scale_by_power_of_two_neon(value: float64x2_t, exponent: float64x2_t) -> float64x2_t {
    unsafe {
        let k_i64 = vcvtq_s64_f64(exponent);
        let k_shifted = vshlq_n_s64(k_i64, MANTISSA_BITS);
        let value_bits = vreinterpretq_s64_f64(value);
        let result_bits = vaddq_s64(value_bits, k_shifted);
        let result = vreinterpretq_f64_s64(result_bits);

        handle_exp_edge_cases_neon(result, k_i64, value)
    }
}

/// Vectorized edge case handling for exp overflow/underflow
unsafe fn handle_exp_edge_cases_neon(
    normal_result: float64x2_t,
    k_i64: int64x2_t,
    _original_value: float64x2_t,
) -> float64x2_t {
    unsafe {
        let underflow_threshold = vdupq_n_s64(-1022);
        let overflow_threshold = vdupq_n_s64(1023);
        let zero = vdupq_n_f64(0.0);
        let infinity = vdupq_n_f64(f64::INFINITY);

        let underflow_mask = vcltq_s64(k_i64, underflow_threshold);
        let overflow_mask = vcgtq_s64(k_i64, overflow_threshold);

        let with_underflow = vbslq_f64(underflow_mask, zero, normal_result);
        vbslq_f64(overflow_mask, infinity, with_underflow)
    }
}

/// Sigmoid implementation with reciprocal estimation
#[target_feature(enable = "neon")]
#[inline]
pub unsafe fn sigmoid_batch_neon(inputs: &[f64], outputs: &mut [f64]) {
    unsafe {
        let chunks_in = inputs.chunks_exact(2);
        let chunks_out = outputs.chunks_exact_mut(2);

        for (input_chunk, output_chunk) in chunks_in.zip(chunks_out) {
            let x = vld1q_f64(input_chunk.as_ptr());
            let result = sigmoid_neon_f64(x);
            vst1q_f64(output_chunk.as_mut_ptr(), result);
        }

        let remainder_start = inputs.len() - (inputs.len() % 2);
        for i in remainder_start..inputs.len() {
            outputs[i] = sigmoid_scalar_fast(inputs[i]);
        }
    }
}

/// Vectorized sigmoid using reciprocal estimation
unsafe fn sigmoid_neon_f64(x: float64x2_t) -> float64x2_t {
    unsafe {
        let one = vdupq_n_f64(1.0);
        let epsilon = vdupq_n_f64(EPSILON);
        let one_minus_epsilon = vdupq_n_f64(1.0 - EPSILON);

        let neg_x = vnegq_f64(x);
        let exp_neg_x = exp_neon_f64(neg_x);
        let denominator = vaddq_f64(one, exp_neg_x);
        let sigmoid = vectorized_reciprocal_f64(denominator);

        let clamped_low = vmaxq_f64(sigmoid, epsilon);
        vminq_f64(clamped_low, one_minus_epsilon)
    }
}

/// NEON reciprocal estimation with Newton-Raphson refinement
unsafe fn vectorized_reciprocal_f64(x: float64x2_t) -> float64x2_t {
    unsafe {
        let recip_est = vrecpeq_f64(x);
        let two = vdupq_n_f64(2.0);
        let x_times_est = vmulq_f64(x, recip_est);
        let two_minus_prod = vsubq_f64(two, x_times_est);
        vmulq_f64(recip_est, two_minus_prod)
    }
}

/// Fast sigmoid scalar fallback
fn sigmoid_scalar_fast(x: f64) -> f64 {
    let clamped = x.clamp(-20.0, 20.0);
    1.0 / (1.0 + (-clamped).exp())
}

/// Hyperbolic tangent for a batch of values
#[target_feature(enable = "neon")]
#[inline]
pub unsafe fn tanh_batch_neon(inputs: &[f64], outputs: &mut [f64]) {
    unsafe {
        let chunks_in = inputs.chunks_exact(2);
        let chunks_out = outputs.chunks_exact_mut(2);

        for (input_chunk, output_chunk) in chunks_in.zip(chunks_out) {
            let x = vld1q_f64(input_chunk.as_ptr());
            let result = tanh_neon_f64(x);
            vst1q_f64(output_chunk.as_mut_ptr(), result);
        }

        let remainder_start = inputs.len() - (inputs.len() % 2);
        for i in remainder_start..inputs.len() {
            outputs[i] = inputs[i].tanh();
        }
    }
}

/// Vectorized tanh using exp
unsafe fn tanh_neon_f64(x: float64x2_t) -> float64x2_t {
    unsafe {
        let two = vdupq_n_f64(2.0);
        let one = vdupq_n_f64(1.0);

        // Compute exp(2x)
        let two_x = vmulq_f64(x, two);
        let exp_2x = exp_neon_f64(two_x);

        // tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
        let numerator = vsubq_f64(exp_2x, one);
        let denominator = vaddq_f64(exp_2x, one);

        // Use reciprocal estimation for division
        let recip = vectorized_reciprocal_f64(denominator);
        vmulq_f64(numerator, recip)
    }
}

/// Natural logarithm for a batch of values
#[target_feature(enable = "neon")]
#[inline]
pub unsafe fn ln_batch_neon(values: &mut [f64]) {
    // For now, use scalar implementation
    // TODO: Implement vectorized ln using polynomial approximation
    for v in values {
        *v = v.ln();
    }
}
