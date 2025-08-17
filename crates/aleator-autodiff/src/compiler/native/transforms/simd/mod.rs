#![allow(clippy::indexing_slicing)]
#![allow(clippy::undocumented_unsafe_blocks)] // SIMD module uses platform intrinsics

use std::f64;

#[cfg(target_arch = "aarch64")]
pub mod aarch64;

#[cfg(target_arch = "x86_64")]
pub mod x86_64;

/// Mathematical constants for optimized transforms
struct TransformConstants;

impl TransformConstants {
    const INV_LN2: f64 = std::f64::consts::LOG2_E;
    const LN2_HI: f64 = 0.693_147_180_369_123_8;
    const LN2_LO: f64 = 1.908_214_929_270_588e-10;

    // Optimized polynomial coefficients for exp(x) on [-ln(2)/2, ln(2)/2]
    const EXP_P: [f64; 6] = [
        1.0,
        1.0,
        0.5,
        0.166_666_666_666_666_66,
        0.041_666_666_666_666_505,
        0.008_333_333_333_333_321,
    ];

    const EPSILON: f64 = 1e-7;

    // Bit manipulation constants for 2^n scaling
    const MANTISSA_BITS: i32 = 52;
}

/// Batch processing interface that selects the best implementation.
pub struct BatchTransforms;

impl BatchTransforms {
    /// Process multiple exp transforms in parallel.
    #[inline]
    pub fn exp_batch(inputs: &[f64], outputs: &mut [f64]) {
        #[cfg(target_arch = "aarch64")]
        {
            // NEON is always available on ARM64/Apple Silicon
            // All aarch64 processors have NEON as a mandatory feature
            unsafe { aarch64::exp_batch_neon(inputs, outputs) }
        }

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                unsafe { x86_64::exp_batch_avx2(inputs, outputs) }
            } else {
                Self::exp_batch_scalar(inputs, outputs);
            }
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        Self::exp_batch_scalar(inputs, outputs);
    }

    /// Process multiple sigmoid transforms in parallel.
    #[inline]
    pub fn sigmoid_batch(inputs: &[f64], outputs: &mut [f64]) {
        #[cfg(target_arch = "aarch64")]
        {
            // NEON is always available on ARM64/Apple Silicon
            unsafe { aarch64::sigmoid_batch_neon(inputs, outputs) }
        }

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                unsafe { x86_64::sigmoid_batch_avx2(inputs, outputs) }
            } else {
                Self::sigmoid_batch_scalar(inputs, outputs);
            }
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        Self::sigmoid_batch_scalar(inputs, outputs);
    }

    /// Scalar fallback for exp batch processing.
    #[allow(dead_code)]
    fn exp_batch_scalar(inputs: &[f64], outputs: &mut [f64]) {
        for (i, &x) in inputs.iter().enumerate() {
            outputs[i] = x.exp(); // Use std::exp as requested
        }
    }

    /// Scalar fallback for sigmoid batch processing.
    #[allow(dead_code)]
    fn sigmoid_batch_scalar(inputs: &[f64], outputs: &mut [f64]) {
        for (i, &x) in inputs.iter().enumerate() {
            outputs[i] = super::scalar::ScalarTransforms::sigmoid_fast(x);
        }
    }
}
