//! Native high-performance transforms for zero compilation overhead.
//!
//! This module provides pre-optimized transform functions using platform-specific
//! SIMD instructions, eliminating the need for IR generation and compilation.

pub mod integration;
pub mod transforms;

pub use integration::{FunctionBuilderExt, TransformIntegration};
pub use transforms::{BatchTransforms, NativeTransforms, TransformStrategy};
