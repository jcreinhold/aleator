//! x86-64 AVX implementations for linear algebra operations.

use std::arch::x86_64::*;

/// Compute y = a*x + b*y using AVX.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub unsafe fn axpy_avx(a: f64, x: &[f64], b: f64, y: &mut [f64]) {
    let a_vec = _mm256_set1_pd(a);
    let b_vec = _mm256_set1_pd(b);

    let chunks_x = x.chunks_exact(4);
    let chunks_y = y.chunks_exact_mut(4);

    for (x_chunk, y_chunk) in chunks_x.zip(chunks_y) {
        let x_vec = _mm256_loadu_pd(x_chunk.as_ptr());
        let y_vec = _mm256_loadu_pd(y_chunk.as_ptr());

        // y = a*x + b*y using FMA
        let by = _mm256_mul_pd(b_vec, y_vec);
        let result = _mm256_fmadd_pd(a_vec, x_vec, by);

        _mm256_storeu_pd(y_chunk.as_mut_ptr(), result);
    }

    // Handle remainder with scalar
    let remainder_start = x.len() - (x.len() % 4);
    for i in remainder_start..x.len() {
        y[i] = a * x[i] + b * y[i];
    }
}

/// Compute dot product using AVX.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub unsafe fn dot_product_avx(x: &[f64], y: &[f64]) -> f64 {
    let mut sum = _mm256_setzero_pd();

    let chunks_x = x.chunks_exact(4);
    let chunks_y = y.chunks_exact(4);

    for (x_chunk, y_chunk) in chunks_x.zip(chunks_y) {
        let x_vec = _mm256_loadu_pd(x_chunk.as_ptr());
        let y_vec = _mm256_loadu_pd(y_chunk.as_ptr());

        // Accumulate x[i] * y[i]
        sum = _mm256_fmadd_pd(x_vec, y_vec, sum);
    }

    // Sum the four elements in the vector
    let mut result = [0.0; 4];
    _mm256_storeu_pd(result.as_mut_ptr(), sum);
    let mut scalar_sum = result[0] + result[1] + result[2] + result[3];

    // Handle remainder with scalar
    let remainder_start = x.len() - (x.len() % 4);
    for i in remainder_start..x.len() {
        scalar_sum += x[i] * y[i];
    }

    scalar_sum
}

/// Scale vector using AVX.
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn scale_avx(a: f64, x: &mut [f64]) {
    let a_vec = _mm256_set1_pd(a);

    let chunks = x.chunks_exact_mut(4);
    let remainder_start = x.len() - (x.len() % 4);

    for chunk in chunks {
        let x_vec = _mm256_loadu_pd(chunk.as_ptr());
        let result = _mm256_mul_pd(a_vec, x_vec);
        _mm256_storeu_pd(chunk.as_mut_ptr(), result);
    }

    // Handle remainder with scalar
    for i in remainder_start..x.len() {
        x[i] *= a;
    }
}

/// Compute sum of squares using AVX.
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub unsafe fn sum_of_squares_avx(x: &[f64]) -> f64 {
    let mut sum = _mm256_setzero_pd();

    let chunks = x.chunks_exact(4);
    let remainder_start = x.len() - (x.len() % 4);

    for chunk in chunks {
        let x_vec = _mm256_loadu_pd(chunk.as_ptr());
        // Accumulate x[i] * x[i]
        sum = _mm256_fmadd_pd(x_vec, x_vec, sum);
    }

    // Sum the four elements in the vector
    let mut result = [0.0; 4];
    _mm256_storeu_pd(result.as_mut_ptr(), sum);
    let mut scalar_sum = result[0] + result[1] + result[2] + result[3];

    // Handle remainder with scalar
    for i in remainder_start..x.len() {
        scalar_sum += x[i] * x[i];
    }

    scalar_sum
}
