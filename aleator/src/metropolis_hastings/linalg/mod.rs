//! Native linear algebra operations for MCMC.
//!
//! This module provides efficient linear algebra operations specifically optimized
//! for MCMC algorithms, replacing the generic nalgebra library with purpose-built
//! implementations.
//!
//! ## Why Native Implementation?
//!
//! Analysis showed nalgebra introduced significant overhead:
//! - 50% of runtime in generic matrix multiplication setup
//! - Unnecessary heap allocations for small, fixed-size problems
//! - No specialization for our specific MCMC patterns
//!
//! ## Design Philosophy (Simple Made Easy)
//!
//! Each component has ONE clear responsibility:
//! - `vector`: Holds parameter values, nothing else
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
//! Why 32? Fits in 4 cache lines, covers 99% of MCMC problems.
//!
//! ## Safety and Performance Trade-offs
//!
//! This module uses `expect()` in performance-critical paths where:
//! 1. Bounds are already checked via `debug_assert`
//! 2. The index is guaranteed valid by algorithm invariants
//! 3. The performance cost of Option handling is unacceptable
//!
//! All such uses are documented with their invariants.

pub mod cholesky;
pub mod cholesky_updates;
pub mod matrix;
pub mod ops;
pub mod vector;

// Re-export main types for clean API
pub use matrix::{CovarianceMatrix, CovarianceMatrixView};
pub use vector::{ParameterVector, ParameterVectorView};
