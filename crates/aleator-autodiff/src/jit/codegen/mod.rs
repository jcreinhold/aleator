//! Code generation utilities shared across differentiation slices.
//!
//! This module provides common code generation infrastructure including
//! Cranelift helpers, SIMD utilities, and native function integration.

pub mod cranelift;
pub mod native;
pub mod simd;

// Re-export commonly used types
pub use cranelift::CraneliftHelpers;
pub use native::NativeIntegration;
pub use simd::SimdStrategy;
