//! Safe compilation service - orchestrates JIT compilation pipeline.
//!
//! This module provides the primary interface for safe JIT compilation,
//! managing the compilation pipeline, cache, and safety validation.

use crate::api::reverse_mode::{ReverseModeAlgorithm, ReverseModeConfig};
use crate::compilation::{CompilationGraph, OptimizationMetadata, SmartCache as SmartCompilationCache};
use crate::execution::validator::SafetyLevel;
use crate::infrastructure::ir::Graph;
use crate::infrastructure::signature::ModelSignature;
use crate::jit::{CompiledFunction, DifferentiationMode};
use crate::orchestration::adaptive_safety::AdaptiveSafetyConfig;
use std::sync::Arc;
use std::time::Instant;
use thiserror::Error;
use tracing::{debug, info, instrument};

/// Errors that can occur in the compilation service.
#[derive(Debug, Error)]
pub enum ServiceError {
    #[error("Compilation failed: {0}")]
    CompilationFailed(String),

    #[error("Validation error: {0}")]
    ValidationError(#[from] crate::execution::ValidationError),

    #[error("Execution error: {0}")]
    ExecutionError(String),

    #[error("Autodiff error: {0}")]
    AutodiffError(#[from] crate::infrastructure::errors::AutodiffError),
}

/// Compiled model containing only the safe compilation graph.
/// Execution contexts are created fresh for each use to ensure memory isolation.
pub struct CompiledModel {
    /// The compilation graph (pure data, safe to cache and share).
    pub graph: Arc<CompilationGraph>,
    // NOTE: No function field - we create fresh execution contexts instead
}

/// Main compilation service providing safe JIT compilation.
///
/// Design: Orchestrates compilation with caching and safety validation.
/// Optimized for NUTS sampling workloads.
pub struct SafeCompilationService {
    cache: Arc<SmartCompilationCache>,
    safety_config: Arc<AdaptiveSafetyConfig>,
}

impl SafeCompilationService {
    /// Create a new compilation service optimized for NUTS.
    pub fn new_for_nuts() -> Self {
        // NUTS-optimized cache configuration
        let cache_config = crate::compilation::CacheConfig {
            max_entries: 100,
            max_weight: 1000.0,
            eviction_policy: crate::infrastructure::cache::weighted_lru::EvictionPolicy::WeightedLeastRecentlyUsed,
            enable_statistics: true,
            maintenance_interval: std::time::Duration::from_secs(60),
            enable_tracing: false,
        };
        let cache = Arc::new(SmartCompilationCache::with_config(cache_config));

        // Adaptive safety for production use
        let adaptation_config = crate::orchestration::adaptive_safety::AdaptationConfig {
            max_overhead_percent: 1.0, // Keep overhead minimal for NUTS
            auto_adapt: true,
            ..Default::default()
        };
        let safety_config = Arc::new(AdaptiveSafetyConfig::new(SafetyLevel::Production, adaptation_config));

        Self { cache, safety_config }
    }

    /// Compile a computation graph to a safe `CompilationGraph`.
    /// This only produces the pure data structure, not executable code.
    ///
    /// # Errors
    ///
    /// Returns `ServiceError::CompilationFailed` if graph compilation fails.
    #[instrument(skip(self, graph))]
    pub fn compile_graph(&self, graph: &Graph) -> Result<Arc<CompilationGraph>, ServiceError> {
        let start = Instant::now();

        // Create signature for caching
        let opt_level = crate::infrastructure::config::OptLevel::Maximum;
        let signature = ModelSignature::from_graph(graph, opt_level);

        // Check cache for compilation graph
        if let Some(cached_graph) = self.cache.get(&signature) {
            debug!("Cache hit - returning cached compilation graph");
            return Ok(cached_graph);
        }

        // Full compilation needed (to CompilationGraph only)
        debug!("Cache miss - creating compilation graph");

        // Create compilation graph for caching
        let mut optimization_metadata = OptimizationMetadata::new();
        optimization_metadata.add_pass("reverse_mode".to_string());

        let compilation_duration = start.elapsed();
        let compilation_graph = Arc::new(CompilationGraph::new(
            signature,
            graph.clone(),
            optimization_metadata,
            compilation_duration,
        ));

        // Cache the compilation graph
        self.cache.insert(Arc::<CompilationGraph>::clone(&compilation_graph));

        debug!(
            elapsed_us = compilation_duration.as_micros() as u64,
            "Compilation graph created"
        );

        Ok(compilation_graph)
    }

    /// Create a fresh execution context from a compilation graph.
    /// This ensures memory isolation - each execution gets its own JIT memory.
    ///
    /// # Errors
    ///
    /// Returns `ServiceError::CompilationFailed` if JIT compilation fails.
    /// Returns `ServiceError::AutodiffError` if automatic differentiation fails.
    #[instrument(skip(self, compilation_graph))]
    pub fn create_execution_context(
        &self,
        compilation_graph: &CompilationGraph,
        mode: DifferentiationMode,
    ) -> Result<CompiledFunction, ServiceError> {
        debug!("Creating fresh execution context from compilation graph");

        // Create a fresh compiled function (not shared via Arc!)
        let config = ReverseModeConfig::default();
        let mut algorithm = ReverseModeAlgorithm::new(config);

        // Compile from the IR in the compilation graph
        let function = algorithm.compile(compilation_graph.ir_graph().clone())?;

        Ok(function)
    }

    /// Legacy compile method for backward compatibility.
    ///
    /// # Deprecated
    ///
    /// This method is deprecated. Use `compile_graph` and `create_execution_context` instead
    /// for proper memory isolation.
    ///
    /// # Errors
    ///
    /// Returns `ServiceError::CompilationFailed` if graph compilation fails.
    #[deprecated(note = "Use compile_graph and create_execution_context for memory safety")]
    pub fn compile(&self, graph: &Graph, _mode: DifferentiationMode) -> Result<CompiledModel, ServiceError> {
        let compilation_graph = self.compile_graph(graph)?;

        Ok(CompiledModel {
            graph: compilation_graph,
        })
    }

    /// Execute a compiled model with parameters.
    /// Creates a fresh execution context for memory isolation.
    ///
    /// # Errors
    ///
    /// Returns `ServiceError::ValidationError` if parameter or result validation fails (NaN/infinity).
    /// Returns `ServiceError::ExecutionError` if the JIT-compiled function fails during execution.
    #[instrument(skip(self, model, parameters))]
    pub fn execute(&self, model: &CompiledModel, parameters: &[f64]) -> Result<Vec<f64>, ServiceError> {
        let safety_level = self.safety_config.current_level();

        // Validate parameters ALWAYS (not optional for safety)
        Self::validate_parameters(parameters, safety_level)?;

        // Create a fresh execution context from the compilation graph
        // This ensures memory isolation - no shared JIT pointers!
        let execution_context = self.create_execution_context(&model.graph, DifferentiationMode::Reverse)?;

        // Execute the function using the fresh context
        let (log_prob, gradients) = execution_context.compute(parameters);

        // Combine into result format expected by NUTS: [log_prob, grad_1, grad_2, ...]
        let mut result = Vec::with_capacity(gradients.len() + 1);
        result.push(log_prob);
        result.extend_from_slice(&gradients);

        // Validate results if needed
        if safety_level != SafetyLevel::Production {
            Self::validate_results(&result, safety_level)?;
        }

        Ok(result)
    }

    /// Execute using a compilation graph directly (recommended method).
    /// Always creates a fresh execution context for safety.
    ///
    /// # Errors
    ///
    /// Returns `ServiceError::ValidationError` if parameter or result validation fails.
    /// Returns `ServiceError::ExecutionError` if execution fails.
    #[instrument(skip(self, compilation_graph, parameters))]
    pub fn execute_safe(
        &self,
        compilation_graph: &Arc<CompilationGraph>,
        parameters: &[f64],
    ) -> Result<Vec<f64>, ServiceError> {
        let safety_level = self.safety_config.current_level();

        // Validate parameters ALWAYS
        Self::validate_parameters(parameters, safety_level)?;

        // Create fresh execution context
        let execution_context = self.create_execution_context(compilation_graph, DifferentiationMode::Reverse)?;

        // Execute with fresh context
        let (log_prob, gradients) = execution_context.compute(parameters);

        // Format result
        let mut result = Vec::with_capacity(gradients.len() + 1);
        result.push(log_prob);
        result.extend_from_slice(&gradients);

        // Validate results
        if safety_level != SafetyLevel::Production {
            Self::validate_results(&result, safety_level)?;
        }

        Ok(result)
    }

    /// Validate input parameters.
    fn validate_parameters(parameters: &[f64], level: SafetyLevel) -> Result<(), ServiceError> {
        for (i, &param) in parameters.iter().enumerate() {
            if param.is_nan() || (level == SafetyLevel::Paranoid && param.is_infinite()) {
                return Err(ServiceError::ValidationError(
                    crate::execution::ValidationError::NonFinite { index: i, value: param },
                ));
            }
        }
        Ok(())
    }

    /// Validate output results.
    fn validate_results(results: &[f64], level: SafetyLevel) -> Result<(), ServiceError> {
        for (i, &result) in results.iter().enumerate() {
            if result.is_nan() || (level == SafetyLevel::Paranoid && result.is_infinite()) {
                return Err(ServiceError::ValidationError(
                    crate::execution::ValidationError::NonFinite {
                        index: i,
                        value: result,
                    },
                ));
            }
        }
        Ok(())
    }

    /// Get current safety level.
    pub fn safety_level(&self) -> SafetyLevel {
        self.safety_config.current_level()
    }

    /// Clear the cache.
    pub fn clear_cache(&self) {
        self.cache.clear();
        info!("Cache cleared");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_service_creation() {
        let service = SafeCompilationService::new_for_nuts();
        assert_eq!(service.safety_level(), SafetyLevel::Production);
    }
}
