//! SIMD-accelerated linear algebra operations.
//!
//! Provides vectorized implementations of critical linear algebra operations
//! with automatic fallback to scalar implementations on unsupported platforms.

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use std::arch::aarch64::{vaddq_f64, vdupq_n_f64, vfmaq_f64, vgetq_lane_f64, vld1q_f64, vmulq_f64, vst1q_f64};

    /// SIMD dot product for f64 arrays using NEON.
    /// Processes 2 f64 values at a time.
    #[target_feature(enable = "neon")]
    #[inline]
    pub unsafe fn dot_product_neon(x: &[f64], y: &[f64]) -> f64 {
        debug_assert_eq!(x.len(), y.len());

        let mut sum = vdupq_n_f64(0.0);
        let mut chunks_x = x.chunks_exact(2);
        let mut chunks_y = y.chunks_exact(2);

        // Process 2 elements at a time
        for (chunk_x, chunk_y) in chunks_x.by_ref().zip(chunks_y.by_ref()) {
            let vx = unsafe { vld1q_f64(chunk_x.as_ptr()) };
            let vy = unsafe { vld1q_f64(chunk_y.as_ptr()) };
            sum = vfmaq_f64(sum, vx, vy);
        }

        // Sum the two lanes
        let sum_array = [vgetq_lane_f64(sum, 0), vgetq_lane_f64(sum, 1)];
        let mut result = sum_array[0] + sum_array[1];

        // Handle remainder
        let remainder_x = chunks_x.remainder();
        let remainder_y = chunks_y.remainder();
        for (xi, yi) in remainder_x.iter().zip(remainder_y.iter()) {
            result += xi * yi;
        }

        result
    }

    /// SIMD axpy: y = a*x + b*y using NEON.
    /// Processes 2 f64 values at a time.
    #[target_feature(enable = "neon")]
    #[inline]
    pub unsafe fn axpy_neon(a: f64, x: &[f64], b: f64, y: &mut [f64]) {
        debug_assert_eq!(x.len(), y.len());

        let va = vdupq_n_f64(a);
        let vb = vdupq_n_f64(b);

        let mut chunks_x = x.chunks_exact(2);
        let mut chunks_y = y.chunks_exact_mut(2);

        // Process 2 elements at a time
        for (chunk_x, chunk_y) in chunks_x.by_ref().zip(chunks_y.by_ref()) {
            let vx = unsafe { vld1q_f64(chunk_x.as_ptr()) };
            let vy = unsafe { vld1q_f64(chunk_y.as_ptr()) };

            // y = a*x + b*y
            let ax = vmulq_f64(va, vx);
            let by = vmulq_f64(vb, vy);
            let result = vaddq_f64(ax, by);

            unsafe { vst1q_f64(chunk_y.as_mut_ptr(), result) };
        }

        // Handle remainder
        let remainder_x = chunks_x.remainder();
        let remainder_y = chunks_y.into_remainder();
        for (xi, yi) in remainder_x.iter().zip(remainder_y.iter_mut()) {
            *yi = a.mul_add(*xi, b * *yi);
        }
    }

    /// SIMD scale: x *= a using NEON.
    /// Processes 2 f64 values at a time.
    #[target_feature(enable = "neon")]
    #[inline]
    pub unsafe fn scale_neon(a: f64, x: &mut [f64]) {
        let va = vdupq_n_f64(a);
        let mut chunks = x.chunks_exact_mut(2);

        // Process 2 elements at a time
        for chunk in chunks.by_ref() {
            let vx = unsafe { vld1q_f64(chunk.as_ptr()) };
            let result = vmulq_f64(va, vx);
            unsafe { vst1q_f64(chunk.as_mut_ptr(), result) };
        }

        // Handle remainder
        let remainder = chunks.into_remainder();
        for xi in remainder {
            *xi *= a;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use std::arch::x86_64::*;

    /// SIMD dot product for f64 arrays using AVX.
    /// Processes 4 f64 values at a time with AVX.
    #[target_feature(enable = "avx", enable = "fma")]
    #[inline]
    pub unsafe fn dot_product_avx(x: &[f64], y: &[f64]) -> f64 {
        debug_assert_eq!(x.len(), y.len());

        let mut sum = _mm256_setzero_pd();
        let mut chunks_x = x.chunks_exact(4);
        let mut chunks_y = y.chunks_exact(4);

        // Process 4 elements at a time
        for (chunk_x, chunk_y) in chunks_x.by_ref().zip(chunks_y.by_ref()) {
            let vx = _mm256_loadu_pd(chunk_x.as_ptr());
            let vy = _mm256_loadu_pd(chunk_y.as_ptr());
            sum = _mm256_fmadd_pd(vx, vy, sum);
        }

        // Horizontal sum of the 4 lanes
        let high = _mm256_extractf128_pd(sum, 1);
        let low = _mm256_castpd256_pd128(sum);
        let sum128 = _mm_add_pd(high, low);
        let high64 = _mm_unpackhi_pd(sum128, sum128);
        let result_vec = _mm_add_sd(sum128, high64);
        let mut result = _mm_cvtsd_f64(result_vec);

        // Handle remainder
        let remainder_x = chunks_x.remainder();
        let remainder_y = chunks_y.remainder();
        for (xi, yi) in remainder_x.iter().zip(remainder_y.iter()) {
            result += xi * yi;
        }

        result
    }

    /// SIMD axpy: y = a*x + b*y using AVX.
    /// Processes 4 f64 values at a time.
    #[target_feature(enable = "avx", enable = "fma")]
    #[inline]
    pub unsafe fn axpy_avx(a: f64, x: &[f64], b: f64, y: &mut [f64]) {
        debug_assert_eq!(x.len(), y.len());

        let va = _mm256_set1_pd(a);
        let vb = _mm256_set1_pd(b);

        let mut chunks_x = x.chunks_exact(4);
        let mut chunks_y = y.chunks_exact_mut(4);

        // Process 4 elements at a time
        for (chunk_x, chunk_y) in chunks_x.by_ref().zip(chunks_y.by_ref()) {
            let vx = _mm256_loadu_pd(chunk_x.as_ptr());
            let vy = _mm256_loadu_pd(chunk_y.as_ptr());

            // y = a*x + b*y using FMA
            let by = _mm256_mul_pd(vb, vy);
            let result = _mm256_fmadd_pd(va, vx, by);

            _mm256_storeu_pd(chunk_y.as_mut_ptr(), result);
        }

        // Handle remainder
        let remainder_x = chunks_x.remainder();
        let remainder_y = chunks_y.into_remainder();
        for (xi, yi) in remainder_x.iter().zip(remainder_y.iter_mut()) {
            *yi = a.mul_add(*xi, b * *yi);
        }
    }

    /// SIMD scale: x *= a using AVX.
    /// Processes 4 f64 values at a time.
    #[target_feature(enable = "avx")]
    #[inline]
    pub unsafe fn scale_avx(a: f64, x: &mut [f64]) {
        let va = _mm256_set1_pd(a);
        let mut chunks = x.chunks_exact_mut(4);

        // Process 4 elements at a time
        for chunk in chunks.by_ref() {
            let vx = _mm256_loadu_pd(chunk.as_ptr());
            let result = _mm256_mul_pd(va, vx);
            _mm256_storeu_pd(chunk.as_mut_ptr(), result);
        }

        // Handle remainder
        let remainder = chunks.into_remainder();
        for xi in remainder {
            *xi *= a;
        }
    }
}

// Public API with runtime dispatch

/// Compute dot product of two vectors using SIMD where available.
#[inline]
#[allow(clippy::needless_return)] // Returns in cfg blocks are clearer
pub fn dot_product_simd(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());

    #[cfg(target_arch = "aarch64")]
    {
        // NEON is always available on ARM64 (mandatory in ARMv8)
        return unsafe { aarch64::dot_product_neon(x, y) };
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
            return unsafe { x86_64::dot_product_avx(x, y) };
        }
    }

    // Scalar fallback for other architectures or when AVX is not available
    #[cfg(not(target_arch = "aarch64"))]
    x.iter().zip(y.iter()).map(|(xi, yi)| xi * yi).sum()
}

/// Compute y = a*x + b*y using SIMD where available.
#[inline]
#[allow(clippy::needless_return)] // Returns in cfg blocks are clearer
pub fn axpy_simd(a: f64, x: &[f64], b: f64, y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len());

    #[cfg(target_arch = "aarch64")]
    {
        // NEON is always available on ARM64 (mandatory in ARMv8)
        return unsafe { aarch64::axpy_neon(a, x, b, y) };
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
            return unsafe { x86_64::axpy_avx(a, x, b, y) };
        }
    }

    // Scalar fallback for other architectures or when AVX is not available
    #[cfg(not(target_arch = "aarch64"))]
    for (yi, xi) in y.iter_mut().zip(x.iter()) {
        *yi = a.mul_add(*xi, b * *yi);
    }
}

/// Scale vector by scalar using SIMD where available.
#[inline]
#[allow(clippy::needless_return)] // Returns in cfg blocks are clearer
pub fn scale_simd(a: f64, x: &mut [f64]) {
    #[cfg(target_arch = "aarch64")]
    {
        // NEON is always available on ARM64 (mandatory in ARMv8)
        return unsafe { aarch64::scale_neon(a, x) };
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx") {
            return unsafe { x86_64::scale_avx(a, x) };
        }
    }

    // Scalar fallback for other architectures or when AVX is not available
    #[cfg(not(target_arch = "aarch64"))]
    for xi in x.iter_mut() {
        *xi *= a;
    }
}

/// Compute the sum of squares of a vector using SIMD.
/// Useful for norm computations.
#[inline]
pub fn sum_of_squares_simd(x: &[f64]) -> f64 {
    dot_product_simd(x, x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dot_product() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let y = vec![2.0, 3.0, 4.0, 5.0, 6.0];
        let expected = 5.0f64.mul_add(
            6.0,
            4.0f64.mul_add(5.0, 3.0f64.mul_add(4.0, 1.0f64.mul_add(2.0, 2.0 * 3.0))),
        );

        let result = dot_product_simd(&x, &y);
        assert!((result - expected).abs() < 1e-10);
    }

    #[test]
    fn test_axpy() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let mut y = vec![2.0, 3.0, 4.0, 5.0, 6.0];
        let a = 0.5;
        let b = 0.5;

        axpy_simd(a, &x, b, &mut y);

        let expected = [
            0.5f64.mul_add(1.0, 0.5 * 2.0),
            0.5f64.mul_add(2.0, 0.5 * 3.0),
            0.5f64.mul_add(3.0, 0.5 * 4.0),
            0.5f64.mul_add(4.0, 0.5 * 5.0),
            0.5f64.mul_add(5.0, 0.5 * 6.0),
        ];

        for (yi, ei) in y.iter().zip(expected.iter()) {
            assert!((yi - ei).abs() < 1e-10);
        }
    }

    #[test]
    fn test_scale() {
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let a = 2.5;

        scale_simd(a, &mut x);

        let expected = [2.5, 5.0, 7.5, 10.0, 12.5];

        for (xi, ei) in x.iter().zip(expected.iter()) {
            assert!((xi - ei).abs() < 1e-10);
        }
    }
}
