//! Runtime execution system for automatic differentiation.
//!
//! This module provides the runtime infrastructure for executing compiled
//! gradient functions efficiently, including memory management,
//! function caching, and execution context.

pub mod cache;
pub mod execution;
pub mod memory;
pub mod simd;

// Re-export commonly used types
pub use cache::{CacheConfig, CacheStats, FunctionCache, ModelSignature};
pub use execution::ExecutionContext;
pub use memory::{ArenaScope, PoolScope, PooledValue, ValueArena, ValuePool};
pub use simd::{AlignedBuffer, SimdGradientAccumulator};
