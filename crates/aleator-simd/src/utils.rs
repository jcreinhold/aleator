//! Common utilities for SIMD operations.
//!
//! Provides shared functionality used across different SIMD modules,
//! including platform detection, dispatch helpers, and common patterns.

use std::mem;

/// Platform capabilities detection result.
#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)] // Feature flags naturally group as bools
pub struct SimdCapabilities {
    /// ARM NEON support (ARM64)
    pub has_neon: bool,
    /// x86 SSE2 support
    pub has_sse2: bool,
    /// x86 AVX support
    pub has_avx: bool,
    /// x86 AVX2 support
    pub has_avx2: bool,
    /// x86 FMA support
    pub has_fma: bool,
    /// x86 AVX-512F support
    pub has_avx512f: bool,
}

impl SimdCapabilities {
    /// Detect current platform SIMD capabilities.
    #[inline]
    pub fn detect() -> Self {
        Self {
            #[cfg(target_arch = "aarch64")]
            has_neon: true, // NEON is always available on ARM64 (mandatory in ARMv8)
            #[cfg(not(target_arch = "aarch64"))]
            has_neon: false,

            #[cfg(target_arch = "x86_64")]
            has_sse2: true, // SSE2 is always available on x86_64 (mandatory in AMD64/Intel 64)
            #[cfg(not(target_arch = "x86_64"))]
            has_sse2: false,

            #[cfg(target_arch = "x86_64")]
            has_avx: is_x86_feature_detected!("avx"),
            #[cfg(not(target_arch = "x86_64"))]
            has_avx: false,

            #[cfg(target_arch = "x86_64")]
            has_avx2: is_x86_feature_detected!("avx2"),
            #[cfg(not(target_arch = "x86_64"))]
            has_avx2: false,

            #[cfg(target_arch = "x86_64")]
            has_fma: is_x86_feature_detected!("fma"),
            #[cfg(not(target_arch = "x86_64"))]
            has_fma: false,

            #[cfg(target_arch = "x86_64")]
            has_avx512f: is_x86_feature_detected!("avx512f"),
            #[cfg(not(target_arch = "x86_64"))]
            has_avx512f: false,
        }
    }

    /// Get the optimal SIMD width for f64 operations on this platform.
    #[inline]
    pub fn optimal_f64_width(&self) -> usize {
        if self.has_avx512f {
            8 // AVX-512 can process 8 f64 values
        } else if self.has_avx {
            4 // AVX/AVX2 can process 4 f64 values
        } else if self.has_neon || self.has_sse2 {
            2 // NEON and SSE2 can process 2 f64 values
        } else {
            1 // Scalar fallback
        }
    }

    /// Check if any SIMD support is available.
    #[inline]
    pub fn has_simd(&self) -> bool {
        self.has_neon || self.has_sse2 || self.has_avx || self.has_avx2
    }
}

/// Alignment utilities for SIMD operations.
pub mod alignment {
    /// Check if a slice is aligned to the given byte boundary.
    #[inline]
    #[allow(clippy::arithmetic_side_effects)] // Modulo for alignment check is safe
    pub fn is_aligned<T>(slice: &[T], align: usize) -> bool {
        let ptr = slice.as_ptr() as usize;
        ptr.is_multiple_of(align)
    }

    /// Check if a slice is 16-byte aligned (SSE/NEON).
    #[inline]
    pub fn is_aligned_16<T>(slice: &[T]) -> bool {
        is_aligned(slice, 16)
    }

    /// Check if a slice is 32-byte aligned (AVX/AVX2).
    #[inline]
    pub fn is_aligned_32<T>(slice: &[T]) -> bool {
        is_aligned(slice, 32)
    }

    /// Check if a slice is 64-byte aligned (AVX-512).
    #[inline]
    pub fn is_aligned_64<T>(slice: &[T]) -> bool {
        is_aligned(slice, 64)
    }
}

/// Chunking utilities for SIMD operations.
pub mod chunking {
    /// Split a slice into SIMD-width chunks and a remainder.
    ///
    /// Returns (chunks, remainder) where chunks can be processed with SIMD
    /// and remainder needs scalar processing.
    #[inline]
    #[allow(clippy::arithmetic_side_effects)] // Integer division and multiplication for chunking
    pub fn split_simd_chunks<T>(slice: &[T], width: usize) -> (&[T], &[T]) {
        let full_chunks = slice.len() / width * width;
        slice.split_at(full_chunks)
    }

    /// Split a mutable slice into SIMD-width chunks and a remainder.
    #[inline]
    #[allow(clippy::arithmetic_side_effects)] // Integer division and multiplication for chunking
    pub fn split_simd_chunks_mut<T>(slice: &mut [T], width: usize) -> (&mut [T], &mut [T]) {
        let full_chunks = slice.len() / width * width;
        slice.split_at_mut(full_chunks)
    }
}

/// Mathematical constants optimized for SIMD operations.
pub mod constants {
    /// Natural logarithm of 2.
    pub const LN_2: f64 = std::f64::consts::LN_2;

    /// 1 / ln(2).
    #[allow(clippy::approx_constant)] // Intentionally lower precision for SIMD
    pub const INV_LN_2: f64 = 1.442_695_040_888_963_4;

    /// ln(2) / 2.
    pub const LN_2_HALF: f64 = 0.346_573_590_279_972_64;

    /// High precision ln(2) for range reduction.
    pub const LN_2_HI: f64 = 0.693_147_180_369_123_8;
    pub const LN_2_LO: f64 = 1.908_214_929_270_587_7e-10;

    /// Constants for exp polynomial approximation.
    pub mod exp_poly {
        pub const C0: f64 = 1.0;
        pub const C1: f64 = 1.0;
        pub const C2: f64 = 0.5;
        pub const C3: f64 = 0.166_666_666_666_666_66;
        pub const C4: f64 = 0.041_666_666_666_666_664;
        pub const C5: f64 = 0.008_333_333_333_333_333;
        pub const C6: f64 = 0.001_388_888_888_888_889;
    }

    /// Constants for log polynomial approximation.
    pub mod log_poly {
        pub const C1: f64 = 2.0;
        pub const C2: f64 = 0.666_666_666_666_666_6;
        pub const C3: f64 = 0.4;
        pub const C4: f64 = 0.285_714_285_714_285_7;
        pub const C5: f64 = 0.222_222_222_222_222_2;
        pub const C6: f64 = 0.181_818_181_818_181_82;
    }
}

/// Helper macros for SIMD dispatch.
#[macro_export]
macro_rules! dispatch_simd {
    ($scalar_fn:expr, $neon_fn:expr, $avx_fn:expr) => {{
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { $neon_fn };
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx") {
                return unsafe { $avx_fn };
            }
        }

        $scalar_fn
    }};
}

/// Helper for safe transmutation of SIMD types.
///
/// # Safety
///
/// Caller must ensure that `T` and `U` have compatible memory layouts
/// and that the transmutation is valid for the specific types used.
#[inline]
#[allow(clippy::arithmetic_side_effects)] // Compile-time size calculation is safe
pub unsafe fn transmute_array<T, U, const N: usize>(arr: [T; N]) -> [U; N]
where
    T: Copy,
    U: Copy,
{
    debug_assert_eq!(mem::size_of::<T>() * N, mem::size_of::<U>() * N);
    unsafe { mem::transmute_copy(&arr) }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)] // Test module with known sizes
mod tests {
    use super::*;

    #[test]
    fn test_simd_detection() {
        let caps = SimdCapabilities::detect();
        println!("SIMD Capabilities: {caps:?}");

        // At least one of these should be true on modern hardware
        assert!(caps.has_simd() || !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")));

        let width = caps.optimal_f64_width();
        assert!(width >= 1);
        assert!(width <= 8);
    }

    #[test]
    fn test_alignment_check() {
        let aligned_16: Vec<f64> = vec![0.0; 16];
        assert!(alignment::is_aligned_16(&aligned_16) || !cfg!(target_pointer_width = "64"));

        let unaligned = &aligned_16[1..];
        assert!(!alignment::is_aligned_16(unaligned) || !cfg!(target_pointer_width = "64"));
    }

    #[test]
    fn test_chunking() {
        let data = vec![1.0_f64; 17];

        let (chunks, remainder) = chunking::split_simd_chunks(&data, 4);
        assert_eq!(chunks.len(), 16);
        assert_eq!(remainder.len(), 1);

        let (chunks, remainder) = chunking::split_simd_chunks(&data, 2);
        assert_eq!(chunks.len(), 16);
        assert_eq!(remainder.len(), 1);
    }
}
