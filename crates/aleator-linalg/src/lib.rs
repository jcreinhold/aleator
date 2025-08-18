//! # Aleator Linear Algebra: High-Performance Matrix Operations
//!
// Linear algebra operations require careful indexing and arithmetic.
// These are performance-critical paths where bounds are verified.
#![allow(clippy::arithmetic_side_effects)] // Matrix operations require arithmetic
#![allow(clippy::indexing_slicing)] // Bounds checked by matrix dimensions
//!
//! This crate provides efficient linear algebra operations optimized for
//! statistical computing and inference algorithms (MCMC, NUTS, SMC, etc.),
//! with purpose-built implementations that avoid unnecessary overhead.
//!
//! ## Why Native Implementation?
//!
//! Analysis showed nalgebra introduced significant overhead:
//! - 50% of runtime in generic matrix multiplication setup
//! - Unnecessary heap allocations for small, fixed-size problems
//! - No specialization for our specific statistical computing patterns
//!
//! ## Design Philosophy
//!
//! Each component has ONE clear responsibility:
//! - `vector`: Holds state values (parameters, gradients, momentum)
//! - `matrix`: Holds covariance data and its decomposition
//! - `ops`: Pure functions for linear algebra operations
//! - `cholesky`: Decomposition algorithm, isolated from matrix type
//!
//! ## Architecture
//!
//! Two-tier system optimized for common cases:
//! - **Small (≤ 32 parameters)**: Stack-allocated, zero heap usage
//! - **Large (> 32 parameters)**: Heap-allocated with pre-allocation
//!
//! Why 32? Fits in 4 cache lines, covers 99% of statistical models.
//!
//! ## Safety and Performance Trade-offs
//!
//! This module uses `expect()` in performance-critical paths where:
//! 1. Bounds are already checked via `debug_assert`
//! 2. The index is guaranteed valid by algorithm invariants
//! 3. The performance cost of Option handling is unacceptable
//!
//! All such uses are documented with their invariants.

#![cfg_attr(not(feature = "std"), no_std)]

pub mod cholesky;
pub mod cholesky_blocked;
pub mod cholesky_updates;
pub mod error;
pub mod matrix;

#[cfg(feature = "simd")]
pub mod ops_simd;

#[cfg(feature = "simd")]
pub use ops_simd as ops;

#[cfg(not(feature = "simd"))]
pub mod ops;

pub mod vector;
pub mod workspace;

// Re-export main types for clean API
pub use error::LinalgError;
pub use matrix::{CovarianceMatrix, CovarianceMatrixView};
pub use vector::{ParameterVector, ParameterVectorView};
