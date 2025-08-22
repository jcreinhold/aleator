//! Safe execution contexts for JIT-compiled functions.
//!
//! This module provides memory-safe execution contexts that eliminate the
//! illegal instruction errors caused by shared JIT function pointers.
//!
//! # Design Philosophy
//!
//! Following "Simple Made Easy" principles:
//! - **Simple**: Each context owns its memory exclusively
//! - **Not Complected**: Execution safety separate from performance optimization
//! - **Deep Module**: Complex memory management hidden behind simple API

pub mod context_pool;
pub mod isolated_context;

pub use context_pool::{ExecutionContextPool, PoolConfig, PoolStatistics};
pub use isolated_context::{ExecutionError, IsolatedExecutionContext, MemoryGuard};
