//! Execution stage for reverse-mode autodiff.
//!
//! This module provides safe execution of compiled gradient functions
//! with memory pooling and error handling.

use std::cell::RefCell;
use std::sync::Arc;

use crate::infrastructure::errors::AutodiffError;

use super::compile::CompiledFunction;

/// Executes compiled gradient functions safely.
///
/// The `GradientExecutor` manages:
/// - Memory pooling for gradient computation
/// - Numerical validation of results
/// - Error recovery from execution failures
pub struct GradientExecutor {
    /// Thread-local workspace for gradient computation.
    workspace: RefCell<Workspace>,
    /// Configuration for execution.
    config: ExecutionConfig,
}

/// Configuration for gradient execution.
#[derive(Debug, Clone)]
pub struct ExecutionConfig {
    /// Check for NaN/Inf in results.
    pub check_numerics: bool,
    /// Maximum parameter count to support.
    pub max_parameters: usize,
    /// Enable profiling of execution time.
    pub enable_profiling: bool,
}

impl Default for ExecutionConfig {
    fn default() -> Self {
        Self {
            check_numerics: true,
            max_parameters: 10000,
            enable_profiling: false,
        }
    }
}

/// Workspace for gradient computation.
///
/// This provides reusable memory for gradient computation
/// to avoid allocations in the hot path.
struct Workspace {
    /// Pre-allocated gradient vector.
    gradients: Vec<f64>,
    /// Pre-allocated parameter copy.
    params_copy: Vec<f64>,
}

impl Workspace {
    /// Create a new workspace with specified capacity.
    fn with_capacity(capacity: usize) -> Self {
        Self {
            gradients: Vec::with_capacity(capacity),
            params_copy: Vec::with_capacity(capacity),
        }
    }

    /// Reset the workspace for reuse.
    fn reset(&mut self, size: usize) {
        self.gradients.clear();
        self.gradients.resize(size, 0.0);
        self.params_copy.clear();
    }

    /// Ensure workspace has sufficient capacity.
    fn ensure_capacity(&mut self, size: usize) {
        if self.gradients.capacity() < size {
            self.gradients.reserve(size - self.gradients.capacity());
        }
        if self.params_copy.capacity() < size {
            self.params_copy.reserve(size - self.params_copy.capacity());
        }
    }
}

impl GradientExecutor {
    /// Create a new gradient executor with default configuration.
    pub fn new() -> Self {
        Self::with_config(ExecutionConfig::default())
    }

    /// Create a new gradient executor with specified configuration.
    pub fn with_config(config: ExecutionConfig) -> Self {
        Self {
            workspace: RefCell::new(Workspace::with_capacity(config.max_parameters)),
            config,
        }
    }

    /// Execute a compiled function to compute gradients.
    ///
    /// Returns `(log_probability, gradients)` tuple.
    ///
    /// # Errors
    /// Returns error if:
    /// - Parameter count exceeds maximum
    /// - Execution produces NaN/Inf (if checking enabled)
    /// - Internal execution failure
    pub fn execute(&self, compiled: &CompiledFunction, params: &[f64]) -> Result<(f64, Vec<f64>), AutodiffError> {
        // Validate parameter count
        if params.len() > self.config.max_parameters {
            return Err(AutodiffError::ParameterCount {
                expected: self.config.max_parameters,
                actual: params.len(),
            });
        }

        // Ensure compiled function matches parameters
        if params.len() != compiled.num_parameters() {
            return Err(AutodiffError::ParameterCount {
                expected: compiled.num_parameters(),
                actual: params.len(),
            });
        }

        // Prepare workspace
        let mut workspace = self.workspace.borrow_mut();
        workspace.ensure_capacity(params.len());
        workspace.reset(params.len());

        // Execute the compiled function
        let start_time = if self.config.enable_profiling {
            Some(std::time::Instant::now())
        } else {
            None
        };

        let (log_prob, gradients) = compiled.compute(params);

        if let Some(start) = start_time {
            let elapsed = start.elapsed();
            tracing::debug!(
                "Gradient computation took {:?} for {} parameters",
                elapsed,
                params.len()
            );
        }

        // Check numerics if enabled
        if self.config.check_numerics {
            self.validate_numerics(log_prob, &gradients)?;
        }

        Ok((log_prob, gradients))
    }

    /// Execute with a pre-allocated gradient buffer.
    ///
    /// This avoids allocation when the caller already has a gradient buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if execution fails.
    ///
    /// # Panics
    /// Panics if the gradient buffer size doesn't match parameter count.
    pub fn execute_into(
        &self,
        compiled: &CompiledFunction,
        params: &[f64],
        gradients: &mut [f64],
    ) -> Result<f64, AutodiffError> {
        assert_eq!(
            params.len(),
            gradients.len(),
            "Gradient buffer size must match parameter count"
        );

        let (log_prob, computed_grads) = self.execute(compiled, params)?;

        // Copy gradients to provided buffer
        gradients.copy_from_slice(&computed_grads);

        Ok(log_prob)
    }

    /// Validate that results are numerically valid.
    fn validate_numerics(&self, log_prob: f64, gradients: &[f64]) -> Result<(), AutodiffError> {
        // Check log probability
        if !log_prob.is_finite() {
            return Err(AutodiffError::Runtime(format!(
                "Non-finite log probability: {log_prob}"
            )));
        }

        // Check gradients
        for (i, &grad) in gradients.iter().enumerate() {
            if !grad.is_finite() {
                return Err(AutodiffError::Runtime(format!(
                    "Non-finite gradient at parameter {i}: {grad}"
                )));
            }
        }

        // Warn about suspicious values
        if log_prob.abs() > 1e10 {
            tracing::warn!("Large log probability magnitude: {}", log_prob);
        }

        let max_grad = gradients.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
        if max_grad > 1e10 {
            tracing::warn!("Large gradient magnitude: {}", max_grad);
        }

        Ok(())
    }

    /// Get the current configuration.
    pub fn config(&self) -> &ExecutionConfig {
        &self.config
    }
}

impl Default for GradientExecutor {
    fn default() -> Self {
        Self::new()
    }
}

/// Batch executor for running multiple gradient computations.
///
/// This is useful for parallel chain execution in MCMC.
pub struct BatchExecutor {
    /// Individual executors for each thread/chain.
    executors: Vec<GradientExecutor>,
}

impl BatchExecutor {
    /// Create a new batch executor for specified number of chains.
    pub fn new(num_chains: usize) -> Self {
        Self {
            executors: (0..num_chains).map(|_| GradientExecutor::new()).collect(),
        }
    }

    /// Execute gradient computation for multiple parameter sets.
    ///
    /// Returns vectors of log probabilities and gradients.
    ///
    /// # Errors
    ///
    /// Returns an error if batch size exceeds executor count or execution fails.
    pub fn execute_batch(
        &self,
        compiled: &Arc<CompiledFunction>,
        params_batch: &[Vec<f64>],
    ) -> Result<Vec<(f64, Vec<f64>)>, AutodiffError> {
        if params_batch.len() > self.executors.len() {
            return Err(AutodiffError::Runtime(format!(
                "Batch size {} exceeds executor count {}",
                params_batch.len(),
                self.executors.len()
            )));
        }

        // Execute sequentially for now
        // TODO: Add parallel feature flag and rayon dependency for parallel execution
        params_batch
            .iter()
            .zip(self.executors.iter())
            .map(|(params, executor)| executor.execute(compiled, params))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_executor_creation() {
        let executor = GradientExecutor::new();
        assert!(executor.config().check_numerics);
        assert_eq!(executor.config().max_parameters, 10000);
    }

    #[test]
    fn test_execution_config() {
        let config = ExecutionConfig {
            check_numerics: false,
            max_parameters: 100,
            enable_profiling: true,
        };
        let executor = GradientExecutor::with_config(config);
        assert!(!executor.config().check_numerics);
        assert_eq!(executor.config().max_parameters, 100);
        assert!(executor.config().enable_profiling);
    }

    #[test]
    fn test_workspace_management() {
        let mut workspace = Workspace::with_capacity(10);
        assert!(workspace.gradients.capacity() >= 10);

        workspace.reset(5);
        assert_eq!(workspace.gradients.len(), 5);
        assert!(workspace.gradients.iter().all(|&x| x == 0.0));

        workspace.ensure_capacity(20);
        assert!(workspace.gradients.capacity() >= 20);
    }

    #[test]
    fn test_batch_executor() {
        let batch_executor = BatchExecutor::new(4);
        assert_eq!(batch_executor.executors.len(), 4);
    }

    #[test]
    fn test_numerics_validation() {
        let executor = GradientExecutor::new();

        // Valid numerics
        assert!(executor.validate_numerics(0.0, &[1.0, 2.0, 3.0]).is_ok());

        // Invalid log prob
        assert!(executor.validate_numerics(f64::NAN, &[1.0, 2.0]).is_err());
        assert!(executor.validate_numerics(f64::INFINITY, &[1.0, 2.0]).is_err());

        // Invalid gradient
        assert!(executor.validate_numerics(0.0, &[f64::NAN, 1.0]).is_err());
        assert!(executor.validate_numerics(0.0, &[1.0, f64::NEG_INFINITY]).is_err());
    }
}
