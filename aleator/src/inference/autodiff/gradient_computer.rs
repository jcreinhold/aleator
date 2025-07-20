//! Gradient computer using parameter injection.
//!
//! This module provides gradient computation for arbitrary probabilistic programs
//! using parameter injection that preserves gradient flow through computational graphs.

use crate::context::{Context, ContextError, ParameterStore};
use crate::inference::Program;
use aleator_core::backend::ComputeBackend;
use aleator_core::backend::burn::{BurnBackend, GradientBackend};
use burn::tensor::backend::AutodiffBackend;
use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;

/// Type alias for the standard Burn backend with autodiff
pub type StandardBurnBackend = BurnBackend<Autodiff<NdArray>>;
/// Type alias for the standard Burn scalar (tensor)
pub type StandardBurnScalar = <BurnBackend<Autodiff<NdArray>> as ComputeBackend>::Tensor;

/// Error types for gradient computation.
#[derive(Debug, thiserror::Error)]
pub enum GradientError {
    /// Context operation error.
    #[error("Context error: {0}")]
    ContextError(#[from] ContextError),

    /// Parameter dimension mismatch.
    #[error("Dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected number of parameters
        expected: usize,
        /// Actual number of parameters provided
        actual: usize,
    },

    /// Gradient computation failed.
    #[error("Computation failed: {details}")]
    ComputationFailed {
        /// Details about the computation failure
        details: String,
    },

    /// Parameter not found during discovery.
    #[error("Parameter not found: {name}")]
    ParameterNotFound {
        /// Name of the parameter that was not found
        name: String,
    },
}

/// Gradient computer that works with arbitrary programs.
///
/// This gradient computer uses parameter injection to preserve
/// gradient flow through computational graphs, enabling automatic differentiation
/// for arbitrary probabilistic programs that may contain impure code.
pub struct GradientComputer {
    /// Names of the program's parameters
    parameter_names: Vec<String>,
    /// Number of parameters
    num_params: usize,
}

impl GradientComputer {
    /// Create a new gradient computer by discovering parameters from a program.
    ///
    /// This discovers the program's parameters by running it once.
    ///
    /// # Errors
    ///
    /// Returns [`GradientError`] if the program execution fails or parameter discovery fails.
    pub fn new<P, B>(program: &P) -> Result<Self, GradientError>
    where
        P: Program<BurnBackend<B>>,
        B: AutodiffBackend,
    {
        let parameter_names = discover_parameters(program)?;
        let num_params = parameter_names.len();

        Ok(Self {
            parameter_names,
            num_params,
        })
    }

    /// Get the number of parameters.
    pub const fn num_parameters(&self) -> usize {
        self.num_params
    }

    /// Get the parameter names.
    pub fn parameter_names(&self) -> &[String] {
        &self.parameter_names
    }

    /// Compute log probability and gradients for the given parameters.
    ///
    /// This method works with arbitrary programs that may contain impure code.
    /// Only the probabilistic parts (sample/observe calls) need to preserve
    /// gradient flow.
    ///
    /// # Errors
    ///
    /// Returns [`GradientError`] if parameter dimensions don't match, program execution fails,
    /// or gradient computation fails.
    pub fn compute_log_prob_and_gradient<P, B>(
        &self,
        program: &P,
        parameters: &[BurnScalar<B>],
    ) -> Result<(BurnScalar<B>, Vec<BurnScalar<B>>), GradientError>
    where
        P: Program<BurnBackend<B>>,
        B: AutodiffBackend,
    {
        if parameters.len() != self.num_params {
            return Err(GradientError::DimensionMismatch {
                expected: self.num_params,
                actual: parameters.len(),
            });
        }

        // Create gradient-tracked parameters
        let tracked_params: Vec<BurnScalar<B>> = parameters
            .iter()
            .map(|p| {
                let value = BurnBackend::<B>::to_f64(p);
                BurnBackend::<B>::requires_grad(value)
            })
            .collect();

        // Create parameter store with both regular and tracked values
        let store = ParameterStore::with_gradient_tracking(&self.parameter_names, parameters, &tracked_params);

        // Create context with parameter store in gradient mode
        let mut ctx = Context::with_parameters(store, true)?;

        // Run the program - it can contain ANY code (database calls, etc.)
        program.call(&mut ctx)?;

        // Get the total log probability (gradient-tracked)
        let trace = ctx.trace()?;
        let log_prob = trace.total_log_prob();

        // Compute gradients via automatic differentiation
        let gradients = BurnBackend::<B>::backward(log_prob.clone());

        // Extract gradients for each parameter
        let grad_vec: Vec<BurnScalar<B>> = tracked_params
            .iter()
            .map(|param| BurnBackend::<B>::grad(&gradients, param).unwrap_or_else(|| BurnBackend::<B>::from_f64(0.0)))
            .collect();

        Ok((log_prob, grad_vec))
    }

    /// Compute only the log probability (without gradients).
    ///
    /// This is more efficient when gradients are not needed.
    ///
    /// # Errors
    ///
    /// Returns [`GradientError`] if parameter dimensions don't match or program execution fails.
    pub fn compute_log_prob<P, B>(
        &self,
        program: &P,
        parameters: &[BurnScalar<B>],
    ) -> Result<BurnScalar<B>, GradientError>
    where
        P: Program<BurnBackend<B>>,
        B: AutodiffBackend,
    {
        if parameters.len() != self.num_params {
            return Err(GradientError::DimensionMismatch {
                expected: self.num_params,
                actual: parameters.len(),
            });
        }

        // Create parameter store with regular values only
        let param_store = ParameterStore::from_values(&self.parameter_names, parameters);

        // Create context with parameter store in non-gradient mode
        let mut ctx = Context::with_parameters(param_store, false)?;

        // Run the program
        program.call(&mut ctx)?;

        // Get the total log probability
        let trace = ctx.trace()?;
        Ok(trace.total_log_prob())
    }
}

/// Discover the parameters of a probabilistic program.
///
/// This function runs a program once to discover what parameters it samples.
///
/// # Errors
///
/// Returns [`GradientError`] if the program execution fails during parameter discovery.
pub fn discover_parameters<P, B>(program: &P) -> Result<Vec<String>, GradientError>
where
    P: Program<BurnBackend<B>>,
    B: AutodiffBackend,
{
    let mut ctx = Context::new();
    program.call(&mut ctx)?;

    let trace = ctx.trace()?;
    Ok(trace
        .iter()
        .filter(|site| !site.is_observed)
        .map(|site| site.address.clone())
        .collect())
}

/// Compute gradients for arbitrary programs using parameter injection.
///
/// This is a convenience function that creates a gradient computer and computes
/// gradients in one step.
///
/// # Errors
///
/// Returns [`GradientError`] if parameter dimensions don't match, parameter injection fails,
/// or gradient computation fails.
pub fn compute_gradients_with_injection<P, B>(
    program: &P,
    param_names: &[String],
    param_values: &[BurnScalar<B>],
) -> Result<(BurnScalar<B>, Vec<BurnScalar<B>>), GradientError>
where
    P: Program<BurnBackend<B>> + Clone,
    B: AutodiffBackend,
{
    if param_names.len() != param_values.len() {
        return Err(GradientError::DimensionMismatch {
            expected: param_names.len(),
            actual: param_values.len(),
        });
    }

    // Create gradient-tracked parameters
    let tracked_params: Vec<BurnScalar<B>> = param_values
        .iter()
        .map(|p| {
            let value = BurnBackend::<B>::to_f64(p);
            BurnBackend::<B>::requires_grad(value)
        })
        .collect();

    // Create parameter store with gradient tracking
    let param_store = ParameterStore::with_gradient_tracking(param_names, param_values, &tracked_params);

    // Create context with parameter store in gradient mode
    let mut ctx = Context::with_parameters(param_store, true)?;

    // Run the program
    program.call(&mut ctx)?;

    // Get total log probability
    let trace = ctx.trace()?;
    let log_prob = trace.total_log_prob();

    // Compute gradients
    let gradients = BurnBackend::<B>::backward(log_prob.clone());

    // Extract gradients
    let grad_vec: Vec<BurnScalar<B>> = tracked_params
        .iter()
        .map(|param| BurnBackend::<B>::grad(&gradients, param).unwrap_or_else(|| BurnBackend::<B>::from_f64(0.0)))
        .collect();

    Ok((log_prob, grad_vec))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::distributions::normal;
    use burn_autodiff::Autodiff;
    use burn_ndarray::NdArray;

    type TestBackend = Autodiff<NdArray>;

    #[test]
    fn test_parameter_discovery() {
        fn test_program(ctx: &mut Context<BurnBackend<TestBackend>>) -> Result<(), ContextError> {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            let y = ctx.sample("y", &normal(1.0, 2.0))?;
            let sum = BurnBackend::<TestBackend>::to_f64(&x) + BurnBackend::<TestBackend>::to_f64(&y);
            ctx.observe("z", &normal(sum, 1.0), 3.0)?;
            Ok(())
        }

        let params = discover_parameters(&test_program).unwrap();
        assert_eq!(params, vec!["x", "y"]);
    }

    #[test]
    fn test_gradient_computation() {
        fn test_program(ctx: &mut Context<BurnBackend<TestBackend>>) -> Result<(), ContextError> {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            let x_val = BurnBackend::<TestBackend>::to_f64(&x);
            ctx.observe("y", &normal(x_val, 1.0), 2.0)?;
            Ok(())
        }

        let gradient_computer = GradientComputer::new(&test_program).unwrap();
        assert_eq!(gradient_computer.num_parameters(), 1);
        assert_eq!(gradient_computer.parameter_names(), vec!["x"]);

        let params = vec![BurnBackend::<TestBackend>::from_f64(1.0)];
        let (log_prob, gradients) = gradient_computer
            .compute_log_prob_and_gradient(&test_program, &params)
            .unwrap();

        // Should get finite values
        assert!(BurnBackend::<TestBackend>::to_f64(&log_prob).is_finite());
        assert!(BurnBackend::<TestBackend>::to_f64(gradients.first().expect("Expected gradient")).is_finite());
    }
}
