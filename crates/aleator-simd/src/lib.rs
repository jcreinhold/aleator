//! SIMD-accelerated mathematical operations.
//!
//! Provides vectorized implementations of hot-path operations with scalar fallbacks.
//! Currently focuses on `ln()` which consumes 40.56% of execution time.
//!
//! ## Design Philosophy
//!
//! - **Transparent optimization**: Drop-in replacements for scalar operations
//! - **No abstraction overhead**: Direct SIMD instructions, no wrappers
//! - **Graceful degradation**: Automatic fallback to scalar on unsupported platforms
//! - **Cache-aware**: Process data in chunks that fit L1 cache

pub mod linalg;
pub mod transforms;
pub mod utils;

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "x86_64")]
mod x86_64;

#[cfg(target_arch = "aarch64")]
pub use aarch64::*;
#[cfg(target_arch = "x86_64")]
pub use x86_64::*;

// Fallback for other architectures
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod fallback {
    /// Compute natural logarithm for a batch of values.
    ///
    /// This is the scalar fallback version.
    #[inline(always)]
    pub fn batch_ln(values: &mut [f64]) {
        for v in values {
            *v = v.ln();
        }
    }

    /// Compute natural logarithm for pairs of values.
    ///
    /// Used in Beta distribution log_prob calculation.
    #[inline(always)]
    pub fn batch_ln_pairs(a: &mut [f64], b: &mut [f64]) {
        for (va, vb) in a.iter_mut().zip(b.iter_mut()) {
            *va = va.ln();
            *vb = vb.ln();
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub use fallback::*;
