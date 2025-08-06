//! Memory management for automatic differentiation.
//!
//! Provides efficient memory pooling and safe memory operations
//! to minimize allocation overhead during gradient computation.

pub mod pool;
pub mod safety;
