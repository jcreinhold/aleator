//! Linear algebra operations.
//!
//! This module provides efficient linear algebra operations optimized for
//! statistical computing and inference algorithms. Each component has one
//! clear responsibility:
//!
//! - `vector`: Vector operations and parameter storage
//! - `matrix`: Matrix operations and covariance storage
//! - `ops`: Pure functions for linear algebra operations
//! - `cholesky`: Cholesky decomposition for positive definite matrices
//!
//! When the `simd` feature is enabled, operations will automatically use
//! vectorized implementations for better performance.

pub mod cholesky;
pub mod error;
pub mod matrix;
pub mod ops;
pub mod vector;
pub mod workspace;

#[cfg(feature = "simd")]
pub mod simd;
