//! Multi-chain execution and monitoring
//!
//! This module handles production concerns for running NUTS:
//! - Parallel execution of multiple chains
//! - Progress monitoring and callbacks
//! - Chain convergence diagnostics

pub mod monitor;
pub mod parallel;

pub use monitor::{AdaptiveTerminationCallback, PrintProgressCallback, ProgressMonitor, SamplingCallback};
pub use parallel::{ParallelNutsConfig, ParallelNutsResults, run_parallel_nuts};
