//! Sequential Monte Carlo (SMC) / particle filter implementation for Python.
//!
//! This module provides high-performance SMC algorithms with Python bindings,
//! enabling efficient Bayesian inference for sequential and batch problems.

pub mod algorithm;
pub mod config;
pub mod context;
pub mod result;

// Re-export public API
pub use algorithm::PySMC;
pub use config::{PyResamplingMethod, PySMCConfig};
pub use context::PySMCContext;
pub use result::PySMCResult;
