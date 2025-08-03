//! High-level function transformation API for automatic differentiation.
//!
//! This module provides the main public API for users to create differentiable
//! functions and compute gradients. It abstracts away the low-level tape operations
//! and provides convenient interfaces for NUTS integration.

use crate::autodiff::{
    error::{AutodiffError, AutodiffResult},
    tape::ComputationTape,
    variable::Variable,
};
use std::cell::RefCell;
use std::rc::Rc;

/// Transform a function to compute both value and gradient
///
/// This is the main public API for users to create gradient functions.
/// The returned function can be called multiple times with different parameters.
///
/// # Arguments
/// * `f` - Function that takes variables and returns a variable
///
/// # Returns
/// Function that computes both value and gradient for given parameters
///
/// # Examples
/// ```rust
/// use aleator::autodiff::{grad, Variable};
///
/// let quadratic = |vars: &[Variable]| -> Result<Variable, _> {
///     let x = vars[0].clone();
///     let term1 = (x.clone() * x.clone())?;
///     let term2 = (x * 2.0)?;
///     let sum = (term1 + term2)?;
///     sum + Variable::constant(1.0)
/// };
///
/// let grad_fn = grad(quadratic);
/// let (value, gradient) = grad_fn(&[3.0]).unwrap();
/// // value = 16.0, gradient = [8.0] for f(x) = x^2 + 2x + 1 at x=3
/// ```
pub fn grad<F>(f: F) -> impl Fn(&[f64]) -> AutodiffResult<(f64, Vec<f64>)>
where
    F: Fn(&[Variable]) -> AutodiffResult<Variable>,
{
    move |params: &[f64]| compute_value_and_gradient(&f, params)
}

/// Compute both function value and gradient efficiently
///
/// This function performs the forward and backward passes of automatic
/// differentiation to compute both the function value and its gradient.
///
/// # Arguments
/// * `f` - Function to differentiate
/// * `params` - Parameter values at which to evaluate
///
/// # Returns
/// Tuple of (`function_value`, `gradient_vector`)
///
/// # Errors
/// Returns error if function evaluation or gradient computation fails
pub fn compute_value_and_gradient<F>(f: &F, params: &[f64]) -> AutodiffResult<(f64, Vec<f64>)>
where
    F: Fn(&[Variable]) -> AutodiffResult<Variable>,
{
    // Create computation tape with appropriate capacity
    let capacity = params.len().saturating_mul(16); // Estimate 16 operations per parameter
    let tape = Rc::new(RefCell::new(ComputationTape::with_capacity(capacity)));

    // Create input variables
    let variables: Result<Vec<Variable>, AutodiffError> =
        params.iter().map(|&val| Variable::new(val, Rc::clone(&tape))).collect();
    let variables = variables?;

    // Forward pass: evaluate function
    let result = f(&variables)?;
    let function_value = result.value();

    // Backward pass: compute gradients
    let mut tape_mut = tape.borrow_mut();
    let gradients = tape_mut.compute_gradients(result.tape_index())?;

    Ok((function_value, gradients))
}

/// Specialized gradient computation for scalar functions (common in probability)
///
/// Optimized version for single-parameter functions.
///
/// # Arguments
/// * `f` - Scalar function to differentiate
/// * `x` - Point at which to evaluate
///
/// # Returns
/// Tuple of (`function_value`, derivative)
///
/// # Errors
/// Returns error if function evaluation or gradient computation fails
pub fn scalar_gradient<F>(f: F, x: f64) -> AutodiffResult<(f64, f64)>
where
    F: Fn(Variable) -> AutodiffResult<Variable>,
{
    let tape = Rc::new(RefCell::new(ComputationTape::new()));
    let variable = Variable::new(x, Rc::clone(&tape))?;

    let result = f(variable)?;
    let function_value = result.value();

    let mut tape_mut = tape.borrow_mut();
    let gradients = tape_mut.compute_gradients(result.tape_index())?;

    if gradients.len() != 1 {
        return Err(AutodiffError::InvalidInput {
            message: "Expected single gradient for scalar function".to_string(),
        });
    }

    Ok((
        function_value,
        *gradients.first().ok_or_else(|| AutodiffError::InvalidInput {
            message: "Expected single gradient for scalar function".to_string(),
        })?,
    ))
}

/// Helper for creating differentiable models that work with existing samplers
///
/// This struct provides a clean interface for integrating autodiff with
/// existing MCMC and future NUTS implementations.
pub struct DifferentiableModel<F> {
    /// The differentiable function
    function: F,
}

impl<F> DifferentiableModel<F>
where
    F: Fn(&[Variable]) -> AutodiffResult<Variable> + Send + Sync,
{
    /// Create a new differentiable model
    ///
    /// # Arguments
    /// * `function` - Function that defines the model
    ///
    /// # Returns
    /// New differentiable model instance
    pub const fn new(function: F) -> Self {
        Self { function }
    }

    /// Evaluate function with regular f64 parameters (for existing MCMC/SMC)
    ///
    /// This method allows existing samplers to use differentiable models
    /// without any changes to their code.
    ///
    /// # Arguments
    /// * `params` - Parameter values
    ///
    /// # Returns
    /// Function value only (no gradient)
    ///
    /// # Errors
    /// Returns error if function evaluation fails
    pub fn evaluate(&self, params: &[f64]) -> AutodiffResult<f64> {
        let (value, _) = compute_value_and_gradient(&self.function, params)?;
        Ok(value)
    }

    /// Evaluate function with gradient computation (for NUTS)
    ///
    /// This method provides both function value and gradient, which is
    /// exactly what NUTS needs for Hamiltonian dynamics.
    ///
    /// # Arguments
    /// * `params` - Parameter values
    ///
    /// # Returns
    /// Tuple of (`function_value`, `gradient_vector`)
    ///
    /// # Errors
    /// Returns error if function evaluation or gradient computation fails
    pub fn evaluate_with_gradient(&self, params: &[f64]) -> AutodiffResult<(f64, Vec<f64>)> {
        compute_value_and_gradient(&self.function, params)
    }
}

/// Convenience macro for creating differentiable probability models
///
/// This macro provides a clean syntax for defining models that work
/// with both existing samplers and future NUTS implementation.
///
/// # Examples
/// ```rust
/// # use aleator::{differentiable_model, autodiff::{Variable, AutodiffResult}};
///
/// differentiable_model!(normal_model, |params: &[Variable]| {
///     let mu = params[0].clone();
///     let sigma = params[1].clone();
///     let x = Variable::constant(1.5); // observed data
///
///     let diff = (x - mu)?;
///     let sigma_sq = (sigma.clone() * sigma)?;
///     let diff_sq = (diff.clone() * diff)?;
///     let ratio = (diff_sq / sigma_sq)?;
///     let log_prob = (Variable::constant(-0.5) * ratio)?;
///
///     Ok(log_prob)
/// });
///
/// // Usage
/// let (value, gradient) = normal_model(&[0.0, 1.0]).unwrap();
/// ```
#[macro_export]
macro_rules! differentiable_model {
    ($name:ident, |$params:ident: &[Variable]| $body:block) => {
        fn $name(params: &[f64]) -> $crate::autodiff::AutodiffResult<(f64, Vec<f64>)> {
            let model = |$params: &[$crate::autodiff::Variable]| -> $crate::autodiff::AutodiffResult<$crate::autodiff::Variable> { $body };
            $crate::autodiff::compute_value_and_gradient(&model, params)
        }
    };
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_basic_gradient() {
        // Test x^2 + 2x + 1
        let quadratic = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let x = vars[0].clone();
            let term1 = (x.clone() * x.clone())?;
            let term2 = (x * 2.0)?;
            let sum = (term1 + term2)?;
            sum + Variable::constant(1.0)
        };

        let grad_fn = grad(quadratic);
        let (value, gradient) = grad_fn(&[3.0]).unwrap();

        assert_relative_eq!(value, 16.0); // 3^2 + 2*3 + 1 = 16
        assert_eq!(gradient.len(), 1);
        assert_relative_eq!(gradient[0], 8.0); // 2*3 + 2 = 8
    }

    #[test]
    fn test_multivariate_gradient() {
        // Test f(x,y) = x*y + x^2
        let multivariate = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let x = vars[0].clone();
            let y = vars[1].clone();
            let term1 = (x.clone() * y)?;
            let term2 = (x.clone() * x)?;
            term1 + term2
        };

        let grad_fn = grad(multivariate);
        let (value, gradient) = grad_fn(&[2.0, 3.0]).unwrap();

        assert_relative_eq!(value, 10.0); // 2*3 + 2^2 = 10
        assert_eq!(gradient.len(), 2);
        assert_relative_eq!(gradient[0], 7.0); // df/dx = y + 2x = 3 + 4 = 7
        assert_relative_eq!(gradient[1], 2.0); // df/dy = x = 2
    }

    #[test]
    fn test_scalar_gradient() {
        // Test f(x) = x^3
        let cubic = |x: Variable| -> AutodiffResult<Variable> { x.powi(3) };

        let (value, derivative) = scalar_gradient(cubic, 2.0).unwrap();

        assert_relative_eq!(value, 8.0); // 2^3 = 8
        assert_relative_eq!(derivative, 12.0); // 3*2^2 = 12
    }

    #[test]
    fn test_exponential_and_logarithm() {
        // Test f(x) = exp(x) + ln(x)
        let exp_ln = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let x = vars[0].clone();
            let term1 = x.clone().exp()?;
            let term2 = x.ln()?;
            term1 + term2
        };

        let grad_fn = grad(exp_ln);
        let (value, gradient) = grad_fn(&[1.0]).unwrap();

        let expected_value = 1.0_f64.exp() + 1.0_f64.ln(); // e + 0 = e
        let expected_gradient = 1.0_f64.exp() + 1.0; // e + 1

        assert_relative_eq!(value, expected_value);
        assert_eq!(gradient.len(), 1);
        assert_relative_eq!(gradient[0], expected_gradient);
    }

    #[test]
    fn test_normal_log_probability() {
        // Test normal distribution log probability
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

        let grad_fn = grad(normal_log_prob);
        let (_value, gradient) = grad_fn(&[0.0, 1.0]).unwrap(); // mu=0, sigma=1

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
    fn test_differentiable_model() {
        let model_fn = |vars: &[Variable]| -> AutodiffResult<Variable> {
            let x = vars[0].clone();
            Variable::constant(-0.5) * x.square()?
        };

        let model = DifferentiableModel::new(model_fn);

        // Test evaluate (for existing MCMC)
        let params = vec![2.0];
        let log_prob = model.evaluate(&params).unwrap();
        assert_relative_eq!(log_prob, -2.0); // -0.5 * 4 = -2

        // Test evaluate_with_gradient (for NUTS)
        let (value, gradient) = model.evaluate_with_gradient(&params).unwrap();
        assert_relative_eq!(value, -2.0);
        assert_eq!(gradient.len(), 1);
        assert_relative_eq!(gradient[0], -2.0); // d(-0.5*x^2)/dx = -x = -2
    }

    // Note: Removed test_finite_difference_comparison due to compiler crash
    // This is a known issue with complex closures in the current Rust version
}
