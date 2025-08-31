//! ARM NEON implementations for linear algebra operations.

use std::arch::aarch64::{vaddq_f64, vdupq_n_f64, vfmaq_f64, vld1q_f64, vmulq_f64, vst1q_f64};

/// Compute y = a*x + b*y using NEON.
#[target_feature(enable = "neon")]
#[inline]
pub unsafe fn axpy_neon(a: f64, x: &[f64], b: f64, y: &mut [f64]) {
    unsafe {
        let a_vec = vdupq_n_f64(a);
        let b_vec = vdupq_n_f64(b);

        let chunks_x = x.chunks_exact(2);
        let chunks_y = y.chunks_exact_mut(2);

        for (x_chunk, y_chunk) in chunks_x.zip(chunks_y) {
            let x_vec = vld1q_f64(x_chunk.as_ptr());
            let y_vec = vld1q_f64(y_chunk.as_ptr());

            // y = a*x + b*y
            let ax = vmulq_f64(a_vec, x_vec);
            let by = vmulq_f64(b_vec, y_vec);
            let result = vaddq_f64(ax, by);

            vst1q_f64(y_chunk.as_mut_ptr(), result);
        }

        // Handle remainder with scalar
        let remainder_start = x.len() - (x.len() % 2);
        for i in remainder_start..x.len() {
            y[i] = a.mul_add(x[i], b * y[i]);
        }
    }
}

/// Compute dot product using NEON.
#[target_feature(enable = "neon")]
#[inline]
pub unsafe fn dot_product_neon(x: &[f64], y: &[f64]) -> f64 {
    unsafe {
        let mut sum = vdupq_n_f64(0.0);

        let chunks_x = x.chunks_exact(2);
        let chunks_y = y.chunks_exact(2);

        for (x_chunk, y_chunk) in chunks_x.zip(chunks_y) {
            let x_vec = vld1q_f64(x_chunk.as_ptr());
            let y_vec = vld1q_f64(y_chunk.as_ptr());

            // Accumulate x[i] * y[i]
            sum = vfmaq_f64(sum, x_vec, y_vec);
        }

        // Sum the two elements in the vector
        let mut result = [0.0; 2];
        vst1q_f64(result.as_mut_ptr(), sum);
        let mut scalar_sum = result[0] + result[1];

        // Handle remainder with scalar
        let remainder_start = x.len() - (x.len() % 2);
        for i in remainder_start..x.len() {
            scalar_sum += x[i] * y[i];
        }

        scalar_sum
    }
}

/// Scale vector using NEON.
#[target_feature(enable = "neon")]
#[inline]
pub unsafe fn scale_neon(a: f64, x: &mut [f64]) {
    unsafe {
        let a_vec = vdupq_n_f64(a);

        let len = x.len();
        let remainder_start = len - (len % 2);

        let (main_part, remainder) = x.split_at_mut(remainder_start);
        let chunks = main_part.chunks_exact_mut(2);

        for chunk in chunks {
            let x_vec = vld1q_f64(chunk.as_ptr());
            let result = vmulq_f64(a_vec, x_vec);
            vst1q_f64(chunk.as_mut_ptr(), result);
        }

        // Handle remainder with scalar
        for val in remainder {
            *val *= a;
        }
    }
}

/// Compute sum of squares using NEON.
#[target_feature(enable = "neon")]
#[inline]
pub unsafe fn sum_of_squares_neon(x: &[f64]) -> f64 {
    unsafe {
        let mut sum = vdupq_n_f64(0.0);

        let chunks = x.chunks_exact(2);
        let remainder_start = x.len() - (x.len() % 2);

        for chunk in chunks {
            let x_vec = vld1q_f64(chunk.as_ptr());
            // Accumulate x[i] * x[i]
            sum = vfmaq_f64(sum, x_vec, x_vec);
        }

        // Sum the two elements in the vector
        let mut result = [0.0; 2];
        vst1q_f64(result.as_mut_ptr(), sum);
        let mut scalar_sum = result[0] + result[1];

        // Handle remainder with scalar
        for xi in x.iter().skip(remainder_start) {
            scalar_sum += xi.powi(2);
        }

        scalar_sum
    }
}
