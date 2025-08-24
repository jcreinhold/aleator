//! High-level orchestration for compilation and execution.
//!
//! This module coordinates the compilation pipeline and service management
//! for automatic differentiation.

pub mod adaptive_safety;
pub mod pipeline;
pub mod service;

pub use adaptive_safety::AdaptiveSafetyConfig;
pub use pipeline::{CompilationPipeline, PipelineConfig, PipelineStatistics, RetryConfig};
pub use service::{CompilationService, CompiledModel, DifferentiationMode, ServiceError};
