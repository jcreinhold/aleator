//! Optimized API for NUTS integration.
//!
//! This module provides high-performance gradient computation specifically
//! optimized for NUTS sampling, using memory pooling and other optimizations
//! for repeated evaluation.

use crate::autodiff::{
    error::{AutodiffError, AutodiffResult},
    memory_pool::TapePool,
    variable::Variable,
};
use std::cell::RefCell;
use std::rc::Rc;

/// High-performance gradient computation optimized for NUTS sampling
///
/// Uses memory pooling and other optimizations for repeated evaluation.
/// This is the recommended interface for NUTS implementations.
pub struct OptimizedGradientFunction<F> {
    /// The differentiable function
    function: F,
    /// Memory pool for tape reuse
    tape_pool: RefCell<TapePool>,
    /// Expected number of parameters (for validation)
    parameter_count: usize,
}

impl<F> OptimizedGradientFunction<F>
where
    F: Fn(&[Variable]) -> AutodiffResult<Variable> + Send + Sync,
{
    /// Create new optimized gradient function
    ///
    /// # Arguments
    /// * `function` - The differentiable function
    /// * `parameter_count` - Expected number of parameters
    ///
    /// # Returns
    /// New optimized gradient function
    pub fn new(function: F, parameter_count: usize) -> Self {
        // Pre-allocate tape pool based on expected usage
        let pool_size = 4; // Keep a few tapes ready
        let tape_capacity = parameter_count.saturating_mul(20); // Estimate operations per gradient

        Self {
            function,
            tape_pool: RefCell::new(TapePool::new(pool_size, tape_capacity)),
            parameter_count,
        }
    }

    /// Compute value and gradient with memory pooling optimization
    ///
    /// This is the main method for NUTS to call repeatedly during sampling.
    /// It reuses memory across calls for optimal performance.
    ///
    /// # Arguments
    /// * `params` - Parameter values at which to evaluate
    ///
    /// # Returns
    /// Tuple of (`function_value`, `gradient_vector`)
    ///
    /// # Errors
    /// Returns error if parameter count mismatches or computation fails
    pub fn evaluate(&self, params: &[f64]) -> AutodiffResult<(f64, Vec<f64>)> {
        if params.len() != self.parameter_count {
            return Err(AutodiffError::InvalidInput {
                message: format!("Expected {} parameters, got {}", self.parameter_count, params.len()),
            });
        }

        // Get tape from pool
        let mut pool = self.tape_pool.borrow_mut();
        let mut tape = pool.acquire();
        drop(pool);

        // Perform computation
        let (function_value, gradients) = {
            let tape_rc = Rc::new(RefCell::new(tape));

            // Create input variables
            let variables: Result<Vec<Variable>, _> = params
                .iter()
                .map(|&val| Variable::new(val, Rc::clone(&tape_rc)))
                .collect();
            let variables = variables?;

            // Forward pass
            let result = (self.function)(&variables)?;
            let function_value = result.value();
            let result_index = result.tape_index();

            // Drop variables to release tape references
            drop(variables);
            drop(result);

            // Backward pass
            let gradients = {
                let mut tape_mut = tape_rc.borrow_mut();
                tape_mut.compute_gradients(result_index)?
            };

            // Extract tape for return to pool
            tape = Rc::try_unwrap(tape_rc)
                .map_err(|_| AutodiffError::InvalidInput {
                    message: "Tape still has references".to_string(),
                })?
                .into_inner();

            (function_value, gradients)
        };

        // Return tape to pool
        let mut pool = self.tape_pool.borrow_mut();
        pool.release(tape);

        Ok((function_value, gradients))
    }

    /// Pre-warm the function with test parameters to optimize first call
    ///
    /// This method runs the function once to populate the memory pool
    /// and ensure optimal performance for subsequent calls.
    ///
    /// # Arguments
    /// * `test_params` - Test parameter values (should be same length as expected parameters)
    ///
    /// # Errors
    /// Returns error if warm-up evaluation fails
    pub fn warm_up(&self, test_params: &[f64]) -> AutodiffResult<()> {
        let _ = self.evaluate(test_params)?;
        Ok(())
    }

    /// Get the expected parameter count
    pub const fn parameter_count(&self) -> usize {
        self.parameter_count
    }

    /// Get current memory pool statistics (for monitoring/debugging)
    ///
    /// # Returns
    /// Tuple of (`pool_size`, `max_pool_size`)
    pub fn pool_stats(&self) -> (usize, usize) {
        let pool = self.tape_pool.borrow();
        (pool.size(), 8) // max_pool_size is hardcoded in TapePool::new
    }

    /// Clear the memory pool (for testing or memory management)
    pub fn clear_pool(&self) {
        self.tape_pool.borrow_mut().clear();
    }
}

/// Create optimized gradient function for NUTS
///
/// Convenience function for creating optimized gradient functions.
/// This is the recommended way to create gradient functions for NUTS.
///
/// # Arguments
/// * `function` - The differentiable function
/// * `parameter_count` - Expected number of parameters
///
/// # Returns
/// Optimized gradient function ready for NUTS
///
/// # Examples
/// ```rust
/// use aleator::autodiff::{create_nuts_gradient, Variable};
///
/// let quadratic = |vars: &[Variable]| -> Result<Variable, _> {
///     let x = vars[0].clone();
///     let term1 = (x.clone() * x.clone())?;
///     let term2 = (x * 2.0)?;
///     let sum = (term1 + term2)?;
///     sum + Variable::constant(1.0)
/// };
///
/// let grad_fn = create_nuts_gradient(quadratic, 1);
///
/// // Use in NUTS sampling loop
/// for _ in 0..1000 {
///     let (value, gradient) = grad_fn.evaluate(&[3.0]).unwrap();
///     // ... NUTS dynamics using value and gradient
/// }
/// ```
pub fn create_nuts_gradient<F>(function: F, parameter_count: usize) -> OptimizedGradientFunction<F>
where
    F: Fn(&[Variable]) -> AutodiffResult<Variable> + Send + Sync,
{
    OptimizedGradientFunction::new(function, parameter_count)
}

/// Batch gradient computation for multiple parameter sets
///
/// Useful for parallel NUTS chains or ensemble methods.
/// Each evaluation uses its own tape from the pool.
///
/// # Arguments
/// * `function` - The differentiable function
/// * `parameter_sets` - Vector of parameter vectors to evaluate
///
/// # Returns
/// Vector of (value, gradient) tuples
///
/// # Errors
/// Returns error if any evaluation fails
pub fn batch_gradients<F>(function: F, parameter_sets: &[Vec<f64>]) -> AutodiffResult<Vec<(f64, Vec<f64>)>>
where
    F: Fn(&[Variable]) -> AutodiffResult<Variable> + Send + Sync,
{
    if parameter_sets.is_empty() {
        return Ok(Vec::new());
    }

    let parameter_count = parameter_sets
        .first()
        .ok_or_else(|| AutodiffError::InvalidInput {
            message: "No parameter sets provided".to_string(),
        })?
        .len();
    let grad_fn = create_nuts_gradient(function, parameter_count);

    parameter_sets.iter().map(|params| grad_fn.evaluate(params)).collect()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_optimized_gradient_function() {
        let quadratic = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let x = vars[0].clone();
            let term1 = (x.clone() * x.clone())?;
            let term2 = (x * 2.0)?;
            let sum = (term1 + term2)?;
            sum + Variable::constant(1.0)
        };

        let grad_fn = create_nuts_gradient(quadratic, 1);

        let (value, gradient) = grad_fn.evaluate(&[3.0]).unwrap();
        assert_relative_eq!(value, 16.0); // 3^2 + 2*3 + 1 = 16
        assert_eq!(gradient.len(), 1);
        assert_relative_eq!(gradient[0], 8.0); // 2*3 + 2 = 8
    }

    #[test]
    fn test_parameter_count_validation() {
        let quadratic = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let x = vars[0].clone();
            x.clone() * x
        };

        let grad_fn = create_nuts_gradient(quadratic, 1);

        // Correct parameter count should work
        assert!(grad_fn.evaluate(&[2.0]).is_ok());

        // Wrong parameter count should fail
        assert!(grad_fn.evaluate(&[1.0, 2.0]).is_err());
        assert!(grad_fn.evaluate(&[]).is_err());
    }

    #[test]
    fn test_memory_pool_reuse() {
        let simple_fn = |vars: &[Variable]| -> AutodiffResult<Variable> { Ok(vars[0].clone()) };

        let grad_fn = create_nuts_gradient(simple_fn, 1);

        // Check initial pool state
        let (initial_size, _) = grad_fn.pool_stats();

        // Multiple evaluations should reuse memory
        for i in 1..=5 {
            let (value, gradient) = grad_fn.evaluate(&[f64::from(i)]).unwrap();
            assert_relative_eq!(value, f64::from(i));
            assert_relative_eq!(gradient[0], 1.0);
        }

        // Pool should have grown (tapes returned after use)
        let (final_size, _) = grad_fn.pool_stats();
        assert!(final_size >= initial_size);
    }

    #[test]
    fn test_warm_up() {
        let exponential = |vars: &[Variable]| -> AutodiffResult<Variable> { vars[0].clone().exp() };

        let grad_fn = create_nuts_gradient(exponential, 1);

        // Warm up should succeed
        assert!(grad_fn.warm_up(&[0.0]).is_ok());

        // Wrong parameter count for warm up should fail
        assert!(grad_fn.warm_up(&[0.0, 1.0]).is_err());
    }

    #[test]
    fn test_normal_log_probability_optimized() {
        let normal_log_prob = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let mu = vars[0].clone();
            let sigma = vars[1].clone();
            let x = Variable::constant(1.5); // Observed value

            let diff = (x - mu)?;
            let sigma_sq = (sigma.clone() * sigma)?;
            let two_pi_sigma_sq = (Variable::constant(2.0 * std::f64::consts::PI) * sigma_sq.clone())?;

            let diff_sq = (diff.clone() * diff)?;
            let sigma_term = (diff_sq / sigma_sq)?;
            let log_term = two_pi_sigma_sq.ln()?;
            let combined = (sigma_term + log_term)?;
            let log_prob = (Variable::constant(-0.5) * combined)?;

            Ok(log_prob)
        };

        let grad_fn = create_nuts_gradient(normal_log_prob, 2);
        let (_value, gradient) = grad_fn.evaluate(&[0.0, 1.0]).unwrap(); // mu=0, sigma=1

        // Check against analytical derivatives
        let x = 1.5;
        let mu = 0.0;
        let sigma = 1.0_f64;

        #[allow(clippy::suspicious_operation_groupings)]
        let expected_grad_mu = (x - mu) / (sigma * sigma);
        let expected_grad_sigma = -1.0 / sigma + (x - mu).powi(2) / (sigma.powi(3));

        assert_eq!(gradient.len(), 2);
        assert_relative_eq!(gradient[0], expected_grad_mu, epsilon = 1e-10);
        assert_relative_eq!(gradient[1], expected_grad_sigma, epsilon = 1e-10);
    }

    #[test]
    fn test_batch_gradients() {
        let quadratic = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let x = vars[0].clone();
            x.clone() * x
        };

        let parameter_sets = vec![vec![1.0], vec![2.0], vec![3.0]];

        let results = batch_gradients(quadratic, &parameter_sets).unwrap();

        assert_eq!(results.len(), 3);

        // Check each result
        for (i, (value, gradient)) in results.iter().enumerate() {
            let x = (i + 1) as f64;
            assert_relative_eq!(*value, x * x);
            assert_eq!(gradient.len(), 1);
            assert_relative_eq!(gradient[0], 2.0 * x);
        }
    }

    #[test]
    fn test_repeated_evaluations_performance() {
        let complex_fn = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let x = vars[0].clone();
            let y = vars[1].clone();

            // Complex computation to test memory reuse
            let term1 = x.clone().exp()?;
            let term2 = y.clone().ln()?;
            let term3 = (x * y)?.sin()?;

            let combined = (term1 + term2)?;
            combined * term3
        };

        let grad_fn = create_nuts_gradient(complex_fn, 2);

        // Warm up
        grad_fn.warm_up(&[1.0, 1.0]).unwrap();

        // Many repeated evaluations (simulating NUTS)
        for i in 1..=100 {
            let x = f64::from(i).mul_add(0.01, 0.5);
            let y = f64::from(i).mul_add(0.02, 1.0);

            let result = grad_fn.evaluate(&[x, y]);
            assert!(result.is_ok());

            let (value, gradient) = result.unwrap();
            assert!(value.is_finite());
            assert_eq!(gradient.len(), 2);
            assert!(gradient[0].is_finite());
            assert!(gradient[1].is_finite());
        }

        // Check that pool is being used
        let (pool_size, _) = grad_fn.pool_stats();
        assert!(pool_size > 0);
    }
}
