//! SIMD-accelerated mathematical transforms.
//!
//! Provides vectorized implementations of common mathematical functions
//! with automatic fallback to scalar implementations on unsupported platforms.

#![allow(unsafe_code)] // Allow unsafe operations in SIMD module

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "x86_64")]
mod x86_64;

/// Compute exponential function for a batch of values.
///
/// Automatically selects optimal SIMD implementation for the platform.
///
/// # Panics
/// Panics if input and output lengths don't match.
#[inline]
pub fn exp_batch(inputs: &[f64], outputs: &mut [f64]) {
    assert_eq!(inputs.len(), outputs.len(), "Array length mismatch");

    #[cfg(target_arch = "aarch64")]
    unsafe {
        aarch64::exp_batch_neon(inputs, outputs);
    }

    #[cfg(target_arch = "x86_64")]
    unsafe {
        x86_64::exp_batch_avx(inputs, outputs);
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for (input, output) in inputs.iter().zip(outputs.iter_mut()) {
            *output = input.exp();
        }
    }
}

/// Compute sigmoid function for a batch of values.
///
/// Numerically stable implementation with clamping to avoid exact 0 or 1.
///
/// # Panics
/// Panics if input and output lengths don't match.
#[inline]
pub fn sigmoid_batch(inputs: &[f64], outputs: &mut [f64]) {
    assert_eq!(inputs.len(), outputs.len(), "Array length mismatch");

    #[cfg(target_arch = "aarch64")]
    unsafe {
        aarch64::sigmoid_batch_neon(inputs, outputs);
    }

    #[cfg(target_arch = "x86_64")]
    unsafe {
        x86_64::sigmoid_batch_avx(inputs, outputs);
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for (input, output) in inputs.iter().zip(outputs.iter_mut()) {
            *output = if *input > 0.0 {
                let exp_neg_x = (-input).exp();
                1.0 / (1.0 + exp_neg_x)
            } else {
                let exp_x = input.exp();
                exp_x / (1.0 + exp_x)
            };
        }
    }
}

/// Compute tanh function for a batch of values.
///
/// # Panics
/// Panics if input and output lengths don't match.
#[inline]
pub fn tanh_batch(inputs: &[f64], outputs: &mut [f64]) {
    assert_eq!(inputs.len(), outputs.len(), "Array length mismatch");

    #[cfg(target_arch = "aarch64")]
    unsafe {
        aarch64::tanh_batch_neon(inputs, outputs);
    }

    #[cfg(target_arch = "x86_64")]
    unsafe {
        x86_64::tanh_batch_avx(inputs, outputs);
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for (input, output) in inputs.iter().zip(outputs.iter_mut()) {
            *output = input.tanh();
        }
    }
}

/// Compute natural logarithm for a batch of values in place.
///
/// Modifies the input array directly.
#[inline]
pub fn ln_batch(values: &mut [f64]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        aarch64::ln_batch_neon(values);
    }

    #[cfg(target_arch = "x86_64")]
    unsafe {
        x86_64::ln_batch_avx(values);
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for v in values {
            *v = v.ln();
        }
    }
}
