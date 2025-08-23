//! Runtime execution system for automatic differentiation.
//!
//! This module provides the runtime infrastructure for executing compiled
//! gradient functions efficiently, including memory management,
//! function caching, and execution context.

// cache module removed - dangerous Arc<CompiledFunction> eliminated
pub mod execution;
pub mod memory; // Simplified - custom allocators removed
pub mod simd;

// Re-export commonly used types
pub use execution::ExecutionContext;
pub use simd::{AlignedBuffer, SimdGradientAccumulator};
