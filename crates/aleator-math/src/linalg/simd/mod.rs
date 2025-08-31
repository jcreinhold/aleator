//! SIMD-optimized linear algebra operations.
//!
//! Provides SIMD-accelerated implementations of critical operations.
//! Falls back to scalar implementation when SIMD is not available.

#![allow(unsafe_code)] // Allow unsafe operations in SIMD module

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "x86_64")]
mod x86_64;

/// Compute y = a*x + b*y using SIMD acceleration where available.
#[inline]
pub fn axpy_simd(a: f64, x: &[f64], b: f64, y: &mut [f64]) {
    debug_assert_eq!(x.len(), y.len(), "Vector dimension mismatch");

    #[cfg(target_arch = "aarch64")]
    unsafe {
        aarch64::axpy_neon(a, x, b, y);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    unsafe {
        x86_64::axpy_avx(a, x, b, y);
        return;
    }

    // Scalar fallback
    #[allow(unreachable_code)]
    for i in 0..x.len() {
        y[i] = a.mul_add(x[i], b * y[i]);
    }
}

/// Compute dot product using SIMD acceleration where available.
#[inline]
pub fn dot_product_simd(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len(), "Vector dimension mismatch");

    #[cfg(target_arch = "aarch64")]
    unsafe {
        return aarch64::dot_product_neon(x, y);
    }

    #[cfg(target_arch = "x86_64")]
    unsafe {
        return x86_64::dot_product_avx(x, y);
    }

    // Scalar fallback
    #[allow(unreachable_code)]
    x.iter().zip(y.iter()).map(|(a, b)| a * b).sum()
}

/// Scale vector using SIMD acceleration where available.
#[inline]
pub fn scale_simd(a: f64, x: &mut [f64]) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        aarch64::scale_neon(a, x);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    unsafe {
        x86_64::scale_avx(a, x);
        return;
    }

    // Scalar fallback
    #[allow(unreachable_code)]
    for v in x {
        *v *= a;
    }
}

/// Compute sum of squares using SIMD acceleration where available.
#[inline]
pub fn sum_of_squares_simd(x: &[f64]) -> f64 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        return aarch64::sum_of_squares_neon(x);
    }

    #[cfg(target_arch = "x86_64")]
    unsafe {
        return x86_64::sum_of_squares_avx(x);
    }

    // Scalar fallback
    #[allow(unreachable_code)]
    x.iter().map(|v| v * v).sum()
}
