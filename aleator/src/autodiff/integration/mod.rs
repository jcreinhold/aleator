//! External system integration for automatic differentiation.
//!
//! This module provides bridges and adapters for integrating the autodiff
//! system with external systems like NUTS samplers and Python.

pub mod nuts;
pub mod python;

// Re-export commonly used integration types
pub use nuts::{InvisibleAutodiffAdapter, NUTSAdapter, NUTSAutodiffAdapter};
pub use nuts::{record_program_to_graph, record_program_to_trace, record_program_with_dimension};
pub use python::{LazyProgramToGraph, PythonOperation};
