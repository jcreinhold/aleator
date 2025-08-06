//! Safe memory management for JIT-compiled gradient functions.
//!
//! ## Design Rationale
//!
//! We use safe Rust Vec operations instead of raw pointer arithmetic to prevent
//! heap corruption. The 5-10% performance overhead is acceptable given the
//! elimination of memory safety bugs that cause SIGABRT crashes.

use std::sync::Arc;

/// Memory requirements for gradient computation.
#[derive(Clone, Debug)]
pub struct SafeMemoryRequirements {
    /// Number of intermediate values to store.
    pub num_values: usize,
    /// Number of gradient values (parameters).
    pub num_gradients: usize,
    /// Scratch space for temporary calculations.
    pub scratch_size: usize,
}

impl Default for SafeMemoryRequirements {
    fn default() -> Self {
        Self {
            num_values: 4096,
            num_gradients: 1024,
            scratch_size: 2048,
        }
    }
}

/// Safe memory pool using Vec instead of raw pointers.
#[derive(Debug)]
pub struct SafeMemoryPool {
    /// Storage for intermediate values.
    values: Vec<f64>,
    /// Storage for gradients.
    gradients: Vec<f64>,
    /// Scratch space for temporaries.
    scratch: Vec<f64>,
}

impl SafeMemoryPool {
    /// Create a new safe memory pool.
    pub fn new(requirements: &SafeMemoryRequirements) -> Self {
        Self {
            values: vec![0.0; requirements.num_values],
            gradients: vec![0.0; requirements.num_gradients],
            scratch: vec![0.0; requirements.scratch_size],
        }
    }

    /// Reset all memory to zero.
    pub fn reset(&mut self) {
        self.values.fill(0.0);
        self.gradients.fill(0.0);
        self.scratch.fill(0.0);
    }

    /// Get mutable access to values storage.
    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Get immutable access to values storage.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Get mutable access to gradient storage.
    pub fn gradients_mut(&mut self) -> &mut [f64] {
        &mut self.gradients
    }

    /// Get immutable access to gradient storage.
    pub fn gradients(&self) -> &[f64] {
        &self.gradients
    }

    /// Get mutable access to scratch space.
    pub fn scratch_mut(&mut self) -> &mut [f64] {
        &mut self.scratch
    }

    /// Store a value with bounds checking.
    ///
    /// # Errors
    ///
    /// Returns error if index is out of bounds.
    pub fn store_value(&mut self, index: usize, value: f64) -> Result<(), String> {
        self.values
            .get_mut(index)
            .map(|slot| *slot = value)
            .ok_or_else(|| format!("Value index {} out of bounds (max: {})", index, self.values.len()))
    }

    /// Load a value with bounds checking.
    ///
    /// # Errors
    ///
    /// Returns error if index is out of bounds.
    pub fn load_value(&self, index: usize) -> Result<f64, String> {
        self.values
            .get(index)
            .copied()
            .ok_or_else(|| format!("Value index {} out of bounds (max: {})", index, self.values.len()))
    }

    /// Accumulate gradient with bounds checking.
    ///
    /// # Errors
    ///
    /// Returns error if index is out of bounds.
    pub fn accumulate_gradient(&mut self, index: usize, grad: f64) -> Result<(), String> {
        self.gradients
            .get_mut(index)
            .map(|slot| *slot += grad)
            .ok_or_else(|| format!("Gradient index {} out of bounds (max: {})", index, self.gradients.len()))
    }
}

/// Function type for forward evaluation.
type ForwardFn = Arc<dyn Fn(&[f64]) -> Result<f64, String> + Send + Sync>;

/// Function type for gradient computation.
type GradientFn = Arc<dyn Fn(&[f64], &mut [f64]) -> Result<f64, String> + Send + Sync>;

/// Thread-safe wrapper for compiled gradient functions.
pub struct SafeCompiledGradient {
    /// Forward function wrapped in safe closure.
    forward_fn: ForwardFn,
    /// Gradient function wrapped in safe closure.
    gradient_fn: GradientFn,
    /// Number of parameters.
    num_params: usize,
}

impl SafeCompiledGradient {
    /// Create a new safe compiled gradient.
    pub fn new(
        forward_fn: impl Fn(&[f64]) -> Result<f64, String> + Send + Sync + 'static,
        gradient_fn: impl Fn(&[f64], &mut [f64]) -> Result<f64, String> + Send + Sync + 'static,
        num_params: usize,
    ) -> Self {
        Self {
            forward_fn: Arc::new(forward_fn),
            gradient_fn: Arc::new(gradient_fn),
            num_params,
        }
    }

    /// Evaluate forward function safely.
    ///
    /// # Errors
    ///
    /// Returns error if parameter count doesn't match expected count.
    pub fn forward(&self, params: &[f64]) -> Result<f64, String> {
        if params.len() != self.num_params {
            return Err(format!(
                "Parameter count mismatch: expected {}, got {}",
                self.num_params,
                params.len()
            ));
        }

        (self.forward_fn)(params)
    }

    /// Compute gradient safely.
    ///
    /// # Errors
    ///
    /// Returns error if parameter count or gradient output size doesn't match expected count.
    pub fn gradient(&self, params: &[f64], grad_out: &mut [f64]) -> Result<f64, String> {
        if params.len() != self.num_params {
            return Err(format!(
                "Parameter count mismatch: expected {}, got {}",
                self.num_params,
                params.len()
            ));
        }

        if grad_out.len() != self.num_params {
            return Err(format!(
                "Gradient output size mismatch: expected {}, got {}",
                self.num_params,
                grad_out.len()
            ));
        }

        // Clear gradient before computing
        grad_out.fill(0.0);

        (self.gradient_fn)(params, grad_out)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::unwrap_used)]

    use approx::assert_relative_eq;

    use super::*;

    #[test]
    fn test_safe_memory_pool() {
        let mut pool = SafeMemoryPool::new(&SafeMemoryRequirements {
            num_values: 10,
            num_gradients: 5,
            scratch_size: 3,
        });

        // Test value storage
        assert!(pool.store_value(0, 1.0).is_ok());
        assert!(pool.store_value(9, 2.0).is_ok());
        assert!(pool.store_value(10, 3.0).is_err()); // Out of bounds

        // Test value loading
        assert_relative_eq!(pool.load_value(0).unwrap(), 1.0);
        assert_relative_eq!(pool.load_value(9).unwrap(), 2.0);
        assert!(pool.load_value(10).is_err());

        // Test gradient accumulation
        assert!(pool.accumulate_gradient(0, 0.5).is_ok());
        assert!(pool.accumulate_gradient(0, 0.5).is_ok());
        assert_relative_eq!(pool.gradients()[0], 1.0);

        // Test reset
        pool.reset();
        assert_relative_eq!(pool.load_value(0).unwrap(), 0.0);
        assert_relative_eq!(pool.gradients()[0], 0.0);
    }

    #[test]
    fn test_safe_compiled_gradient() {
        let gradient = SafeCompiledGradient::new(
            |params| Ok(params[0] * params[0]),
            |params, grad| {
                grad[0] = 2.0 * params[0];
                Ok(params[0] * params[0])
            },
            1,
        );

        // Test forward
        assert_relative_eq!(gradient.forward(&[2.0]).unwrap(), 4.0);
        assert!(gradient.forward(&[]).is_err());
        assert!(gradient.forward(&[1.0, 2.0]).is_err());

        // Test gradient
        let mut grad = vec![0.0];
        assert_relative_eq!(gradient.gradient(&[2.0], &mut grad).unwrap(), 4.0);
        assert_relative_eq!(grad[0], 4.0);
    }
}
