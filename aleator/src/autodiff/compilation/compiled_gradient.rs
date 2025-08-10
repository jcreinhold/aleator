//! Compiled gradient functions for high-performance automatic differentiation.
//!
//! ## Design Philosophy
//!
//! This module provides a safe Rust interface to JIT-compiled gradient functions.
//! We chose to wrap raw function pointers in a structured API because:
//! - **Safety**: Parameter validation prevents undefined behavior from mismatched sizes
//! - **Ergonomics**: Builder pattern and shared references simplify usage
//! - **Performance**: Zero-copy execution path for hot loops
//!
//! ## Architecture Decisions
//!
//! - **`CompiledGradient`**: Owns the function pointer and metadata
//! - **`SharedCompiledGradient`**: Arc-wrapped for cheap cloning and thread safety
//! - **`CompiledGradientBuilder`**: Fluent interface for construction
//!
//! ## Trade-offs
//!
//! We prioritize safety over maximum performance by:
//! - Validating parameter counts on every execution (adds ~2ns overhead)
//! - Using Arc for sharing (atomic reference counting overhead)
//! - Providing both safe and unsafe APIs (users choose their trade-off)

use std::sync::Arc;

use super::cranelift_translator::GradientFunction;
use crate::autodiff::error::AutodiffError;

/// A compiled gradient function with its metadata.
///
/// This struct encapsulates a JIT-compiled gradient function along with
/// information needed to safely execute it.
pub struct CompiledGradient {
    /// The JIT-compiled function pointer.
    function: GradientFunction,
    /// Number of parameters expected by the function.
    num_params: usize,
    /// Optional name for debugging.
    name: Option<String>,
}

// SAFETY: The compiled function is thread-safe as it only reads from
// immutable memory and writes to provided buffers.
unsafe impl Send for CompiledGradient {}
unsafe impl Sync for CompiledGradient {}

impl CompiledGradient {
    /// Create a new compiled gradient.
    pub(crate) fn new(function: GradientFunction, num_params: usize) -> Self {
        Self {
            function,
            num_params,
            name: None,
        }
    }

    /// Create a new compiled gradient with a name.
    pub(crate) fn with_name(function: GradientFunction, num_params: usize, name: String) -> Self {
        Self {
            function,
            num_params,
            name: Some(name),
        }
    }

    /// Get the number of parameters.
    pub fn num_params(&self) -> usize {
        self.num_params
    }

    /// Get the optional name.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Execute the compiled gradient function.
    ///
    /// # Arguments
    /// * `params` - Parameter values
    /// * `gradients` - Mutable slice to store computed gradients
    ///
    /// # Returns
    /// The log probability value.
    ///
    /// # Errors
    /// Returns error if parameter counts don't match.
    ///
    /// # Safety
    /// This function is safe as long as the slices have the correct length.
    pub fn execute(&self, params: &[f64], gradients: &mut [f64]) -> Result<f64, AutodiffError> {
        if params.len() != self.num_params {
            tracing::error!(
                expected = self.num_params,
                actual = params.len(),
                "Parameter count mismatch"
            );
            return Err(AutodiffError::Compilation(format!(
                "Parameter count mismatch: expected {}, got {}",
                self.num_params,
                params.len()
            )));
        }

        if gradients.len() != self.num_params {
            tracing::error!(
                expected = self.num_params,
                actual = gradients.len(),
                "Gradient buffer size mismatch"
            );
            return Err(AutodiffError::Compilation(format!(
                "Gradient buffer size mismatch: expected {}, got {}",
                self.num_params,
                gradients.len()
            )));
        }

        tracing::trace!(
            num_params = self.num_params,
            name = ?self.name,
            "Executing compiled gradient"
        );

        // SAFETY: We've validated that the slices have the correct length,
        // and the JIT-compiled function expects exactly these sizes.
        let log_prob = unsafe { (self.function)(params.as_ptr(), gradients.as_mut_ptr(), self.num_params) };

        Ok(log_prob)
    }

    /// Execute with pre-allocated buffers (zero-copy).
    ///
    /// # Safety
    /// Caller must ensure:
    /// - `params` points to at least `num_params` valid f64 values
    /// - `gradients` points to at least `num_params` valid, mutable f64 values
    /// - The pointed-to memory remains valid for the duration of the call
    pub unsafe fn execute_raw(&self, params: *const f64, gradients: *mut f64) -> f64 {
        // SAFETY: Caller is responsible for ensuring valid pointers
        unsafe { (self.function)(params, gradients, self.num_params) }
    }
}

/// A shared compiled gradient that can be cheaply cloned.
#[derive(Clone)]
pub struct SharedCompiledGradient {
    inner: Arc<CompiledGradient>,
}

impl SharedCompiledGradient {
    /// Create a new shared compiled gradient.
    pub fn new(gradient: CompiledGradient) -> Self {
        Self {
            inner: Arc::new(gradient),
        }
    }

    /// Get the number of parameters.
    pub fn num_params(&self) -> usize {
        self.inner.num_params()
    }

    /// Get the optional name.
    pub fn name(&self) -> Option<&str> {
        self.inner.name()
    }

    /// Execute the compiled gradient function.
    ///
    /// # Errors
    /// Returns error if parameter counts don't match the compiled function.
    pub fn execute(&self, params: &[f64], gradients: &mut [f64]) -> Result<f64, AutodiffError> {
        self.inner.execute(params, gradients)
    }

    /// Get the reference count.
    pub fn ref_count(&self) -> usize {
        Arc::strong_count(&self.inner)
    }
}

/// Builder for creating compiled gradients.
pub struct CompiledGradientBuilder {
    num_params: usize,
    name: Option<String>,
}

impl CompiledGradientBuilder {
    /// Create a new builder.
    pub fn new(num_params: usize) -> Self {
        Self { num_params, name: None }
    }

    /// Set the name for debugging.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Build the compiled gradient.
    ///
    /// This is primarily for internal use by the Cranelift translator.
    pub fn build(self, function: GradientFunction) -> CompiledGradient {
        match self.name {
            Some(name) => CompiledGradient::with_name(function, self.num_params, name),
            None => CompiledGradient::new(function, self.num_params),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use approx::assert_relative_eq;

    // Mock gradient function for testing
    unsafe extern "C" fn mock_gradient(params: *const f64, gradients: *mut f64, num_params: usize) -> f64 {
        // Simple mock: sum of parameters, gradients all set to 1.0
        let mut sum = 0.0;
        // SAFETY: Caller ensures params and gradients point to at least num_params elements
        unsafe {
            for i in 0..num_params {
                sum += *params.add(i);
                *gradients.add(i) = 1.0;
            }
        }
        sum
    }

    #[test]
    fn test_compiled_gradient_execution() {
        let gradient = CompiledGradient::new(mock_gradient, 3);

        let params = vec![1.0, 2.0, 3.0];
        let mut gradients = vec![0.0; 3];

        let log_prob = gradient.execute(&params, &mut gradients).unwrap();

        assert_relative_eq!(log_prob, 6.0); // Sum of parameters
        assert_eq!(gradients, vec![1.0, 1.0, 1.0]); // All gradients set to 1.0
    }

    #[test]
    fn test_parameter_count_validation() {
        let gradient = CompiledGradient::new(mock_gradient, 3);

        // Wrong number of parameters
        let params = vec![1.0, 2.0];
        let mut gradients = vec![0.0; 3];

        let result = gradient.execute(&params, &mut gradients);
        assert!(result.is_err());

        // Wrong gradient buffer size
        let params = vec![1.0, 2.0, 3.0];
        let mut gradients = vec![0.0; 2];

        let result = gradient.execute(&params, &mut gradients);
        assert!(result.is_err());
    }

    #[test]
    fn test_shared_compiled_gradient() {
        let gradient = CompiledGradient::new(mock_gradient, 2);
        let shared = SharedCompiledGradient::new(gradient);

        // Test cloning
        let shared2 = shared.clone();
        assert_eq!(shared.ref_count(), 2);

        // Test execution
        let params = vec![1.0, 2.0];
        let mut gradients = vec![0.0; 2];

        let log_prob = shared2.execute(&params, &mut gradients).unwrap();
        assert_relative_eq!(log_prob, 3.0);

        drop(shared2);
        assert_eq!(shared.ref_count(), 1);
    }

    #[test]
    fn test_builder() {
        let gradient = CompiledGradientBuilder::new(4)
            .with_name("test_gradient")
            .build(mock_gradient);

        assert_eq!(gradient.num_params(), 4);
        assert_eq!(gradient.name(), Some("test_gradient"));
    }
}
