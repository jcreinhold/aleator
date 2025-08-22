//! Smart caching for compilation graphs.
//!
//! This module provides safe caching of compilation graphs (pure data)
//! instead of the dangerous caching of JIT function pointers that caused
//! memory corruption in the previous architecture.
//!
//! # Design Philosophy
//!
//! Following "Simple Made Easy" principles:
//! - **Simple**: Cache only pure data, never function pointers
//! - **Not Complected**: Caching separate from execution safety
//! - **Deep Module**: Complex cache management hidden behind simple API

pub mod smart_cache;
pub mod weighted_lru;

pub use smart_cache::{CacheConfig, CacheStatistics, SmartCompilationCache};
pub use weighted_lru::{EvictionPolicy, WeightedLruCache};
