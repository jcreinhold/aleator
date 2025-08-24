//! Owned JIT function wrapper that manages lifetime and safety.
//!
//! This module provides `OwnedJitFunction`, which owns both the compiled
//! function and its executable memory, ensuring proper cleanup and safety.

use cranelift_jit::JITModule;

use super::safe_ffi::JitFunction;
use crate::{api::ComputationResult, infrastructure::errors::AutodiffError};

/// Owns a JIT function and its executable memory.
///
/// This type encapsulates all unsafe operations related to JIT execution
/// and provides a safe interface. When dropped, it automatically cleans up
/// the JIT memory.
///
/// # Safety Invariants
///
/// - The `JITModule` must remain alive as long as the function is used
/// - The function pointer is only valid within this module's lifetime
/// - All unsafe operations are encapsulated in the `execute` method
pub struct OwnedJitFunction {
    /// The JIT function wrapper containing the function pointer.
    function: JitFunction,

    /// The JIT module that owns the executable memory.
    /// We keep this alive to ensure the function pointer remains valid.
    _module: JITModule,

    /// Number of parameters this function expects.
    param_count: usize,
}

impl OwnedJitFunction {
    /// Create a new owned JIT function.
    ///
    /// # Safety
    ///
    /// The caller must ensure that:
    /// - The function was compiled by the provided module
    /// - The `param_count` matches the function's signature
    pub(super) fn new(function: JitFunction, module: JITModule, param_count: usize) -> Self {
        tracing::trace!(param_count = param_count, "Created owned JIT function");

        Self {
            function,
            _module: module,
            param_count,
        }
    }

    /// Execute the JIT function with the given parameters.
    ///
    /// # Returns
    ///
    /// Returns `(log_probability, gradients)` tuple.
    ///
    /// # Errors
    ///
    /// - `ParameterCount`: Wrong number of parameters
    /// - `Runtime`: Non-finite results
    ///
    /// # Safety
    ///
    /// This method is safe to call. All unsafe operations are encapsulated
    /// internally. The function validates inputs and outputs to prevent
    /// undefined behavior.
    pub(crate) fn execute(&self, params: &[f64]) -> Result<ComputationResult, AutodiffError> {
        // Validate parameter count
        if params.len() != self.param_count {
            return Err(AutodiffError::ParameterCount {
                expected: self.param_count,
                actual: params.len(),
            });
        }

        // Prepare gradient and constrained parameter buffers
        let mut gradients = vec![0.0; self.param_count];
        let mut constrained = vec![0.0; self.param_count];

        // Execute the JIT function
        // This is the ONLY unsafe operation in this module
        let log_prob = self.function.call(params, &mut gradients, &mut constrained);

        // Validate results to catch any computation errors
        if !log_prob.is_finite() {
            return Err(AutodiffError::Runtime(format!(
                "Non-finite log probability: {log_prob}"
            )));
        }

        for (i, &grad) in gradients.iter().enumerate() {
            if !grad.is_finite() {
                return Err(AutodiffError::Runtime(format!(
                    "Non-finite gradient at parameter {i}: {grad}"
                )));
            }
        }

        for (i, &const_val) in constrained.iter().enumerate() {
            if !const_val.is_finite() {
                return Err(AutodiffError::Runtime(format!(
                    "Non-finite constrained parameter at index {i}: {const_val}"
                )));
            }
        }

        Ok(ComputationResult::new(log_prob, gradients, constrained))
    }
}

impl Drop for OwnedJitFunction {
    fn drop(&mut self) {
        // The JITModule's Drop implementation handles freeing the executable memory.
        // We just log for debugging purposes.
        tracing::trace!(
            param_count = self.param_count,
            "Dropping JIT function and freeing executable memory"
        );
    }
}
