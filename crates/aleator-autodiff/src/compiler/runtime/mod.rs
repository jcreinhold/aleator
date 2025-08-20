//! Runtime support for compiled autodiff functions.
//!
//! This module provides execution infrastructure including:
//! - Function caching to avoid recompilation
//! - Memory pooling for efficient gradient computation
//! - Profiling and debugging support

pub mod cache;
pub mod memory;

pub use cache::{FunctionCache, ModelSignature, global_cache};
pub use memory::{MemoryPool, Workspace};
