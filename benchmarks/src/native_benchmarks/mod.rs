//! Native Rust benchmarks for Aleator MCMC performance evaluation.
//!
//! This module provides a deep interface for benchmarking MCMC algorithms,
//! hiding the complexity of model implementation, gradient computation, and
//! performance measurement behind a simple, composable API.
//!
//! # Design Philosophy (Deep Module Principle)
//!
//! Following Ousterhout's philosophy, this module provides:
//! - **Simple interface**: Just `run_benchmark()` with a model and config
//! - **Hidden complexity**: Handles autodiff, diagnostics, parallel chains internally
//! - **Optimal defaults**: Smart initialization, intelligent step sizes built-in
//!
//! # Why Native Benchmarks?
//!
//! Python bindings introduce overhead through:
//! - FFI boundary crossings for each sample/observe call
//! - Python object allocation and reference counting
//! - GIL interactions even with free-threaded builds
//!
//! Native benchmarks provide the true performance ceiling for comparison.

pub mod challenging;
pub mod conjugate;
pub mod runner;
pub mod standard;

pub use aleator_diagnostics::ChainDiagnostics;
pub use runner::{BenchmarkConfig, BenchmarkResults, BenchmarkRunner, validate_posterior};
