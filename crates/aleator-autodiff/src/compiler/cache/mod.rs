//! Legacy cache module - content moved to compilation/cache.rs.
//!
//! The smart cache has been moved to compilation/cache.rs as part of the
//! safety-first architecture reorganization.

pub mod weighted_lru;

pub use weighted_lru::{EvictionPolicy, WeightedLruCache};