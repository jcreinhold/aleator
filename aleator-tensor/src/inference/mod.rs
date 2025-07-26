//! Gradient-based inference algorithms.
//!
//! This module contains HMC and other gradient-based samplers.

pub mod autodiff;
pub mod config;
pub mod diagnostics;
pub mod errors;
pub mod hmc;
pub mod program;
pub mod results;
pub mod transforms;

pub use config::{InferenceConfig, InitMethod, MCMCConfig};
pub use diagnostics::ChainDiagnostics;
pub use errors::InferenceError;
pub use hmc::{HMC, HMCConfig};
pub use program::Program;
pub use results::{InferenceDiagnostics, InferenceResult, MCMCResult};
