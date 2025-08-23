//! Generic caching utilities.

pub mod weighted_lru;

pub use weighted_lru::{EvictionPolicy, WeightedLruCache};
