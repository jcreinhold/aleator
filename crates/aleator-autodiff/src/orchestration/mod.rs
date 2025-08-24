//! High-level orchestration for compilation and execution.
//!
//! This module coordinates the compilation pipeline and service management
//! for automatic differentiation.

pub(crate) mod adaptive_safety;
pub(crate) mod forward_mode;
pub(crate) mod pipeline;
pub(crate) mod reverse_mode;
pub(crate) mod service;

pub(crate) use service::{CompilationService, DifferentiationMode, ServiceError};
