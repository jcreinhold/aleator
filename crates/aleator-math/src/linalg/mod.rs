//! Linear algebra operations.
//!
//! This module provides efficient linear algebra operations optimized for
//! statistical computing and inference algorithms. Each component has one
//! clear responsibility:
//!
//! - `vector`: Vector operations and parameter storage
//! - `matrix`: Matrix operations and covariance storage
//! - `cholesky`: Cholesky decomposition for positive definite matrices
//! - `cholesky_factor`: Specialized Cholesky factor for O(n²) rank-1 updates
//!
//! When the `simd` feature is enabled, operations will automatically use
//! vectorized implementations for better performance.

pub mod cholesky;
pub mod cholesky_factor;
pub mod error;
pub mod matrix;
pub mod vector;
pub mod workspace; // TODO: Make internal after refactoring aleator-nuts

#[cfg(feature = "simd")]
pub mod simd; // Make internal - optimization detail
