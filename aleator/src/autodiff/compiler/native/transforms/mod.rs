//! Implementations for scalar and SIMD batch transform processing.

/// Scalar transform implementations.
pub mod scalar;

/// SIMD batch transform processing implementations.
pub mod simd;

pub use scalar::ScalarTransforms;
pub use simd::BatchTransforms;

/// Strategy for transform execution
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformStrategy {
    /// Use pre-compiled native functions (fastest)
    Native,
    /// Use SIMD batch processing
    Simd,
    /// Fall back to Cranelift IR (for debugging)
    CraneliftIR,
}
