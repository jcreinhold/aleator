//! SIMD feature detection and configuration.
//!
//! This module provides runtime detection of CPU SIMD capabilities and
//! abstracts platform differences in feature availability.
//!
//! Design rationale: SIMD capabilities are determined at runtime but affect
//! compile-time code generation decisions. We isolate this detection logic
//! because:
//! - Different platforms have different SIMD instruction sets
//! - Feature detection APIs vary between architectures
//! - SIMD optimization strategies differ by instruction set
//! - Testing requires controlled feature simulation

// Import feature detection macros based on target architecture
#[cfg(target_arch = "x86_64")]
use std::arch::is_x86_feature_detected;

#[cfg(target_arch = "aarch64")]
use std::arch::is_aarch64_feature_detected;

/// Detected SIMD features available on the current CPU.
///
/// This provides a platform-independent view of SIMD capabilities,
/// abstracting away the differences between x86_64 and ARM architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SIMDFeatures {
    /// Basic SIMD support (SSE2 on x86_64, NEON on aarch64)
    pub has_basic_simd: bool,

    /// Advanced vector operations (AVX on x86_64, SVE on aarch64)
    pub has_advanced_vectors: bool,

    /// High-performance vector operations (AVX2 on x86_64)
    pub has_fast_vectors: bool,

    /// Experimental/cutting-edge vector support (AVX-512 on x86_64)
    pub has_experimental_vectors: bool,
}

impl SIMDFeatures {
    /// Detect SIMD features available on the current CPU.
    ///
    /// This performs runtime detection using platform-specific CPU feature
    /// queries. The detection is cached since CPU features don't change
    /// during program execution.
    ///
    /// Design choice: We map platform-specific features to our unified
    /// capability model rather than exposing raw feature flags. This allows
    /// instruction compilers to make optimization decisions without knowing
    /// platform details.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self::detect_x86_64()
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self::detect_aarch64()
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            // Fallback for unsupported architectures
            Self::no_simd()
        }
    }

    /// Create a SIMDFeatures with no capabilities.
    ///
    /// Used as a fallback for unsupported platforms or testing scenarios
    /// where SIMD should be disabled.
    pub fn no_simd() -> Self {
        Self {
            has_basic_simd: false,
            has_advanced_vectors: false,
            has_fast_vectors: false,
            has_experimental_vectors: false,
        }
    }

    /// Check if any SIMD capabilities are available.
    ///
    /// This is a convenience method for quick capability checks without
    /// needing to know specific SIMD instruction sets.
    pub fn has_basic_simd(&self) -> bool {
        self.has_basic_simd
    }

    /// Check if advanced vectorization is available.
    ///
    /// Advanced vectorization typically provides wider vector registers
    /// and more sophisticated operations than basic SIMD.
    pub fn supports_advanced_vectorization(&self) -> bool {
        self.has_advanced_vectors
    }

    /// Check if high-performance vectorization is available.
    ///
    /// This indicates the presence of highly optimized vector instructions
    /// suitable for computationally intensive mathematical operations.
    pub fn supports_fast_vectorization(&self) -> bool {
        self.has_fast_vectors
    }

    /// Log detected SIMD capabilities.
    ///
    /// This provides detailed information about available features for
    /// debugging and performance tuning. Only called when SIMD logging
    /// is explicitly enabled to avoid noisy output.
    pub fn log_capabilities(&self) {
        if self.has_basic_simd {
            tracing::debug!("Basic SIMD support detected");
        }

        if self.has_advanced_vectors {
            tracing::debug!("Advanced vector operations available");
        }

        if self.has_fast_vectors {
            tracing::debug!("High-performance vectorization available");
        }

        if self.has_experimental_vectors {
            tracing::debug!("Experimental vector features detected");
        }

        if !self.has_basic_simd {
            tracing::debug!("No SIMD capabilities detected - using scalar operations");
        }

        // Log platform-specific details
        self.log_platform_details();
    }

    /// Detect SIMD features on x86_64 platforms.
    ///
    /// Maps x86_64 SIMD instruction sets to our unified capability model:
    /// - SSE2: Basic SIMD (128-bit vectors, standard on x86_64)
    /// - AVX: Advanced vectors (256-bit vectors)
    /// - AVX2: Fast vectors (256-bit integers, FMA)
    /// - AVX-512: Experimental vectors (512-bit, complex instructions)
    #[cfg(target_arch = "x86_64")]
    fn detect_x86_64() -> Self {
        Self {
            has_basic_simd: is_x86_feature_detected!("sse2"),
            has_advanced_vectors: is_x86_feature_detected!("avx"),
            has_fast_vectors: is_x86_feature_detected!("avx2"),
            has_experimental_vectors: is_x86_feature_detected!("avx512f"),
        }
    }

    /// Detect SIMD features on AArch64 platforms.
    ///
    /// Maps ARM SIMD instruction sets to our unified capability model:
    /// - NEON: Basic SIMD (128-bit vectors, standard on aarch64)
    /// - SVE: Advanced vectors (scalable vector extension)
    #[cfg(target_arch = "aarch64")]
    fn detect_aarch64() -> Self {
        Self {
            // NEON is baseline for aarch64, so it's always available
            has_basic_simd: true,
            has_advanced_vectors: is_aarch64_feature_detected!("sve"),
            // AArch64 doesn't have direct equivalents to AVX2/AVX-512
            // We could detect additional features here as they become available
            has_fast_vectors: false,
            has_experimental_vectors: false,
        }
    }

    /// Log platform-specific SIMD feature details.
    ///
    /// This provides detailed feature information for debugging and
    /// performance analysis. The specific features logged depend on
    /// the target platform.
    fn log_platform_details(&self) {
        #[cfg(target_arch = "x86_64")]
        {
            self.log_x86_64_features();
        }
        #[cfg(target_arch = "aarch64")]
        {
            self.log_aarch64_features();
        }
    }

    /// Log x86_64-specific SIMD features.
    #[cfg(target_arch = "x86_64")]
    fn log_x86_64_features(&self) {
        tracing::debug!("SIMD detection for x86_64 architecture:");

        if is_x86_feature_detected!("sse2") {
            tracing::debug!("  ✓ SSE2 available (128-bit vectors)");
        }
        if is_x86_feature_detected!("avx") {
            tracing::debug!("  ✓ AVX available (256-bit vectors)");
        }
        if is_x86_feature_detected!("avx2") {
            tracing::debug!("  ✓ AVX2 available (256-bit integers + FMA)");
        }
        if is_x86_feature_detected!("avx512f") {
            tracing::debug!("  ✓ AVX-512 available (512-bit vectors)");
        }
        if is_x86_feature_detected!("fma") {
            tracing::debug!("  ✓ FMA available (fused multiply-add)");
        }
    }

    /// Log AArch64-specific SIMD features.
    #[cfg(target_arch = "aarch64")]
    fn log_aarch64_features(&self) {
        tracing::debug!("SIMD detection for aarch64 architecture:");
        tracing::debug!("  ✓ NEON available (128-bit vectors, baseline)");

        if is_aarch64_feature_detected!("neon") {
            tracing::debug!("  ✓ NEON confirmed available");
        }
        if is_aarch64_feature_detected!("sve") {
            tracing::debug!("  ✓ SVE available (scalable vector extension)");
        }
    }
}

impl Default for SIMDFeatures {
    /// Create SIMDFeatures with runtime detection.
    ///
    /// This is equivalent to calling `SIMDFeatures::detect()` but allows
    /// using SIMDFeatures in contexts where Default is required.
    fn default() -> Self {
        Self::detect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_detection() {
        let features = SIMDFeatures::detect();

        // Basic smoke test - detection should complete without panicking
        let _has_simd = features.has_basic_simd();
        let _has_advanced = features.supports_advanced_vectorization();
        let _has_fast = features.supports_fast_vectorization();
    }

    #[test]
    fn test_no_simd() {
        let features = SIMDFeatures::no_simd();

        assert!(!features.has_basic_simd);
        assert!(!features.has_advanced_vectors);
        assert!(!features.has_fast_vectors);
        assert!(!features.has_experimental_vectors);
    }

    #[test]
    fn test_capability_queries() {
        let features = SIMDFeatures::detect();

        // These should not panic regardless of actual capabilities
        features.has_basic_simd();
        features.supports_advanced_vectorization();
        features.supports_fast_vectorization();
    }

    #[test]
    fn test_logging() {
        let features = SIMDFeatures::detect();

        // Should not panic when logging capabilities
        features.log_capabilities();
    }

    #[test]
    fn test_default_equals_detect() {
        let detected = SIMDFeatures::detect();
        let default = SIMDFeatures::default();

        assert_eq!(detected, default);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_x86_64_basic_features() {
        let features = SIMDFeatures::detect();

        // SSE2 should be available on all x86_64 platforms
        assert!(features.has_basic_simd);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_aarch64_basic_features() {
        let features = SIMDFeatures::detect();

        // NEON should always be available on aarch64
        assert!(features.has_basic_simd);
    }
}
