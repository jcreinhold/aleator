//! Safe compilation service - orchestrates JIT compilation pipeline.
//!
//! This module provides the primary interface for safe JIT compilation,
//! managing the compilation pipeline, cache, and safety validation.

use crate::orchestration::forward_mode::{ForwardModeAlgorithm, ForwardModeConfig};
use crate::orchestration::reverse_mode::{ReverseModeAlgorithm, ReverseModeConfig};
use crate::compilation::{CacheConfig, CompilationCache, CompilationGraph, OptimizationMetadata};
use crate::execution::validator::SafetyLevel;
use crate::infrastructure::cache::EvictionPolicy;
use crate::infrastructure::config::OptLevel;
use crate::infrastructure::ir::Graph;
use crate::infrastructure::signature::ModelSignature;
use crate::orchestration::adaptive_safety::{AdaptationConfig, AdaptiveSafetyConfig};
use std::sync::Arc;
use std::time::Instant;
use thiserror::Error;
use tracing::{debug, info, instrument};

/// Differentiation mode for automatic differentiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DifferentiationMode {
    /// Reverse-mode AD: efficient for many parameters, few outputs (e.g., NUTS).
    Reverse,
    /// Forward-mode AD: efficient for few parameters, many outputs (e.g., Jacobians).
    Forward,
}

impl Default for DifferentiationMode {
    fn default() -> Self {
        Self::Reverse
    }
}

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
/// Supports both forward and reverse mode differentiation.
pub struct CompilationService {
    cache: Arc<CompilationCache>,
    safety_config: Arc<AdaptiveSafetyConfig>,
    reverse_algorithm: ReverseModeAlgorithm,
    forward_algorithm: ForwardModeAlgorithm,
    mode: DifferentiationMode,
}

impl CompilationService {
    /// Create a new compilation service with forward-mode differentiation.
    ///
    /// Use this when you have few parameters and many outputs.
    pub fn new_forward_mode() -> Self {
        let mut service = Self::new_with_defaults();
        service.mode = DifferentiationMode::Forward;
        service
    }

    /// Create a new compilation service with reverse-mode differentiation.
    ///
    /// Use this when you have many parameters and few outputs.
    pub fn new_reverse_mode() -> Self {
        let mut service = Self::new_with_defaults();
        service.mode = DifferentiationMode::Reverse;
        service
    }

    /// Create a new compilation service optimized for NUTS.
    /// This is an alias for `new_reverse_mode()` since NUTS typically has many parameters.
    pub fn new_for_nuts() -> Self {
        Self::new_reverse_mode()
    }

    /// Create a new compilation service with default configuration.
    fn new_with_defaults() -> Self {
        // NUTS-optimized cache configuration
        let cache_config = CacheConfig {
            max_entries: 100,
            max_weight: 1000.0,
            eviction_policy: EvictionPolicy::WeightedLeastRecentlyUsed,
            enable_statistics: true,
            maintenance_interval: std::time::Duration::from_secs(60),
            enable_tracing: false,
        };
        let cache = Arc::new(CompilationCache::with_config(cache_config));

        // Adaptive safety for production use
        let adaptation_config = AdaptationConfig {
            max_overhead_percent: 1.0, // Keep overhead minimal for NUTS
            auto_adapt: true,
            ..Default::default()
        };
        let safety_config = Arc::new(AdaptiveSafetyConfig::new(SafetyLevel::Production, adaptation_config));

        // Create algorithms for both modes
        let reverse_algorithm = ReverseModeAlgorithm::new(ReverseModeConfig::default());
        let forward_algorithm = ForwardModeAlgorithm::new(ForwardModeConfig::default());

        Self {
            cache,
            safety_config,
            reverse_algorithm,
            forward_algorithm,
            mode: DifferentiationMode::Reverse, // Default to reverse for NUTS
        }
    }

    /// Compile a computation graph to a safe `CompilationGraph` using the configured mode.
    /// This only produces the pure data structure, not executable code.
    ///
    /// # Errors
    ///
    /// Returns `ServiceError::CompilationFailed` if graph compilation fails.
    #[instrument(skip(self, graph))]
    pub fn compile_graph(&self, graph: &Graph) -> Result<Arc<CompilationGraph>, ServiceError> {
        self.compile_graph_with_mode(graph, self.mode)
    }

    /// Compile a computation graph with a specific differentiation mode.
    /// This only produces the pure data structure, not executable code.
    ///
    /// # Errors
    ///
    /// Returns `ServiceError::CompilationFailed` if graph compilation fails.
    #[instrument(skip(self, graph))]
    pub fn compile_graph_with_mode(
        &self,
        graph: &Graph,
        mode: DifferentiationMode,
    ) -> Result<Arc<CompilationGraph>, ServiceError> {
        let start = Instant::now();

        // Create signature for caching
        let opt_level = OptLevel::Maximum;
        let signature = ModelSignature::from_graph(graph, opt_level);

        // Check cache for compilation graph
        if let Some(cached_graph) = self.cache.get(&signature) {
            debug!("Cache hit - returning cached compilation graph");
            return Ok(cached_graph);
        }

        // Full compilation needed (to CompilationGraph only)
        debug!("Cache miss - creating compilation graph with {:?} mode", mode);

        // Create compilation graph for caching
        let mut optimization_metadata = OptimizationMetadata::new();
        match mode {
            DifferentiationMode::Reverse => optimization_metadata.add_pass("reverse_mode".to_string()),
            DifferentiationMode::Forward => optimization_metadata.add_pass("forward_mode".to_string()),
        }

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

        // Execute using thread-local caching
        // This ensures memory isolation - no shared JIT pointers!
        let computation_result = match self.mode {
            DifferentiationMode::Reverse => self.reverse_algorithm.execute(&model.graph, parameters)?,
            DifferentiationMode::Forward => self.forward_algorithm.execute(&model.graph, parameters)?,
        };

        // Combine into result format expected by NUTS: [log_prob, grad_1, grad_2, ...]
        let mut result = Vec::with_capacity(computation_result.gradients.len() + 1);
        result.push(computation_result.log_prob);
        result.extend_from_slice(&computation_result.gradients);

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

        // Execute using thread-local caching
        // Each thread gets its own compiled function on first use
        let computation_result = crate::execution::thread_local::execute(compilation_graph, parameters)?;

        // Format result: [log_prob, grad_1, ..., grad_n, constrained_1, ..., constrained_n]
        let mut result =
            Vec::with_capacity(1 + computation_result.gradients.len() + computation_result.constrained_params.len());
        result.push(computation_result.log_prob);
        result.extend_from_slice(&computation_result.gradients);
        result.extend_from_slice(&computation_result.constrained_params);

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
        let service = CompilationService::new_for_nuts();
        assert_eq!(service.safety_level(), SafetyLevel::Production);
    }
}
