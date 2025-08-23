//! Runtime support for compiled autodiff functions.
//!
//! This module provides execution infrastructure including:
//! - Memory pooling for efficient gradient computation
//! - Profiling and debugging support

// cache module removed - dangerous Arc<CompiledFunction> eliminated
pub mod memory;

pub use memory::{MemoryPool, Workspace};
