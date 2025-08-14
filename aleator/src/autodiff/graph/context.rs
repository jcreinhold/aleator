//! Context integration for the graph-based compiler.
//!
//! This module provides a seamless interface between the graph compiler
//! and the existing `GradientContext` system.

use super::{CompiledGradient, DirectCompiler, DirectTrace};
use crate::autodiff::error::AutodiffError;
use aleator_core::auto;
use std::sync::Arc;

/// Engine adapter that bridges `DirectCompiler` to `GradientContext`.
pub struct DirectCompilerEngine {
    compiler: DirectCompiler,
}

impl Default for DirectCompilerEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl DirectCompilerEngine {
    /// Create a new graph compiler engine.
    pub fn new() -> Self {
        Self {
            compiler: DirectCompiler::new(),
        }
    }

    /// Create with custom optimization config.
    pub fn with_config(config: super::optimizations::OptimizationConfig) -> Self {
        Self {
            compiler: DirectCompiler::with_config(config),
        }
    }

    /// Compile a model function to machine code.
    ///
    /// # Errors
    /// Returns error if model execution or compilation fails
    pub fn compile_model<F>(&mut self, model: F) -> Result<CompiledGradient, AutodiffError>
    where
        F: FnOnce(&mut DirectTrace) -> Result<(), AutodiffError>,
    {
        // Create a trace and execute the model
        let mut trace = DirectTrace::new();
        model(&mut trace)?;

        // Compile the trace
        Ok(self.compiler.compile(&trace))
    }
}

/// Extension trait for `DirectTrace` to work with model functions.
impl DirectTrace {
    /// Sample from a distribution (for model interface).
    ///
    /// # Errors
    /// Returns error if sampling fails
    pub fn sample_dist(&mut self, _name: &str, dist_type: &str, params: Vec<f64>) -> Result<usize, AutodiffError> {
        // Determine transform based on distribution type
        let transform = match dist_type {
            "Gamma" => Some("exp".to_string()),
            "Beta" => Some("sigmoid".to_string()),
            _ => None,
        };

        let idx = self.sample(auto(), dist_type, params, transform);
        Ok(idx)
    }

    /// Observe a value from a distribution.
    ///
    /// # Errors  
    /// Returns error if observation fails
    pub fn observe_dist(
        &mut self,
        _name: &str,
        dist_type: &str,
        param_indices: Vec<usize>,
        observed: f64,
    ) -> Result<(), AutodiffError> {
        self.observe(auto(), dist_type, param_indices, observed);
        Ok(())
    }
}

/// Adapter to make the graph compiler compatible with existing Context system.
pub struct DirectContextAdapter {
    #[allow(dead_code)] // Used for engine compatibility, may be needed later
    engine: Arc<DirectCompilerEngine>,
    compiled: Option<CompiledGradient>,
    params: Vec<f64>,
}

impl Default for DirectContextAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl DirectContextAdapter {
    /// Create a new adapter.
    pub fn new() -> Self {
        Self {
            #[allow(clippy::arc_with_non_send_sync)] // Single-threaded usage in this context
            engine: Arc::new(DirectCompilerEngine::new()),
            compiled: None,
            params: Vec::new(),
        }
    }

    /// Set parameters for gradient computation.
    pub fn set_params(&mut self, params: &[f64]) {
        self.params.clear();
        self.params.extend_from_slice(params);
    }

    /// Get log probability and gradients.
    pub fn get_log_prob_and_gradient(&self, grad_out: &mut [f64]) -> f64 {
        if let Some(compiled) = &self.compiled {
            let (log_prob, grads) = compiled.compute(&self.params);
            grad_out.copy_from_slice(&grads);
            log_prob
        } else {
            0.0
        }
    }

    /// Compile a model if not already compiled.
    ///
    /// # Errors
    /// Returns error if compilation fails
    pub fn ensure_compiled<F>(&mut self, model: F) -> Result<(), AutodiffError>
    where
        F: FnOnce(&mut DirectTrace) -> Result<(), AutodiffError>,
    {
        if self.compiled.is_none() {
            let mut engine = DirectCompilerEngine::new();
            self.compiled = Some(engine.compile_model(model)?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;

    #[test]
    fn test_direct_context_adapter() {
        let mut adapter = DirectContextAdapter::new();

        // Define a simple model
        let model = |trace: &mut DirectTrace| -> Result<(), AutodiffError> {
            let mu_idx = trace.sample_dist("mu", "Normal", vec![0.0, 1.0])?;
            trace.observe_dist("obs", "Normal", vec![mu_idx, 0], 2.5)?;
            Ok(())
        };

        // Compile the model
        adapter.ensure_compiled(model).unwrap();

        // Test gradient computation
        adapter.set_params(&[1.0]);
        let mut grads = vec![0.0; 1];
        let log_prob = adapter.get_log_prob_and_gradient(&mut grads);

        assert!(log_prob.is_finite());
        assert!(grads[0].is_finite());
    }

    #[test]
    fn test_direct_compiler_engine() {
        let mut engine = DirectCompilerEngine::new();

        // Simple Normal model
        let model = |trace: &mut DirectTrace| -> Result<(), AutodiffError> {
            let mu_idx = trace.sample(auto(), "Normal", vec![0.0, 1.0], None);
            trace.observe(auto(), "Normal", vec![mu_idx], 2.5);
            Ok(())
        };

        let compiled = engine.compile_model(model).unwrap();
        let (log_prob, grads) = compiled.compute(&[1.0]);

        assert!(log_prob.is_finite());
        assert_eq!(grads.len(), 1);
        assert!(grads[0].is_finite());
    }
}
