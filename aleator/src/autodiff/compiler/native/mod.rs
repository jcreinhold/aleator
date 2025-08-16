//! Native high-performance transforms for zero compilation overhead.
//!
//! This module provides pre-optimized transform functions using platform-specific
//! SIMD instructions, eliminating the need for IR generation and compilation.

pub mod integration;

/// High-performance native transform implementations.
///
/// This module provides optimized mathematical transforms (exp, sigmoid) with SIMD
/// acceleration for various platforms, eliminating JIT compilation overhead.
pub mod transforms;

pub use integration::{FunctionBuilderExt, TransformIntegration};
pub use transforms::{BatchTransforms, ScalarTransforms, TransformStrategy};
