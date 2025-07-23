//! Gradient computer using parameter injection.
//!
//! This module provides gradient computation for arbitrary probabilistic programs
//! using parameter injection that preserves gradient flow through computational graphs.

use crate::context::{Context, ContextError, ParameterStore};
use crate::inference::Program;
use aleator_core::backend::ComputeBackend;
use aleator_core::backend::burn::{BurnBackend, GradientBackend};
use aleator_core::backend::float_type::AleatorFloat;
use burn::backend::{Autodiff, NdArray};
use burn::tensor::backend::AutodiffBackend;

/// Type alias for the standard Burn backend with autodiff
pub type StandardBurnBackend = BurnBackend<Autodiff<NdArray>>;
/// Type alias for the standard Burn tensor
pub type StandardBurnTensor = <BurnBackend<Autodiff<NdArray>> as ComputeBackend>::Tensor;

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
    /// Distribution types for each parameter
    distribution_types: Vec<String>,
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
    pub fn new<P, B>(program: &P, backend: &BurnBackend<B>) -> Result<Self, GradientError>
    where
        P: Program<BurnBackend<B>>,
        B: AutodiffBackend,
        B::FloatElem: AleatorFloat,
    {
        let (parameter_names, distribution_types) = discover_parameters(program, backend)?;
        let num_params = parameter_names.len();

        Ok(Self {
            parameter_names,
            distribution_types,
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

    /// Get the distribution types for each parameter.
    pub fn distribution_types(&self) -> &[String] {
        &self.distribution_types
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
    ///
    /// # Panics
    ///
    /// Panics if trace is not unwrappable.
    pub fn compute_log_prob_and_gradient<P, B>(
        &self,
        program: &P,
        backend: &BurnBackend<B>,
        parameters: &[<BurnBackend<B> as ComputeBackend>::Tensor],
    ) -> Result<
        (
            <BurnBackend<B> as ComputeBackend>::Tensor,
            Vec<<BurnBackend<B> as ComputeBackend>::Tensor>,
        ),
        GradientError,
    >
    where
        P: Program<BurnBackend<B>>,
        B: AutodiffBackend,
        B::FloatElem: aleator_core::backend::float_type::AleatorFloat,
    {
        if parameters.len() != self.num_params {
            return Err(GradientError::DimensionMismatch {
                expected: self.num_params,
                actual: parameters.len(),
            });
        }

        // Create gradient-tracked parameters
        let tracked_params: Vec<<BurnBackend<B> as ComputeBackend>::Tensor> =
            parameters.iter().map(|p| backend.requires_grad(p.clone())).collect();

        // Create parameter store with tracked values
        let mut store = ParameterStore::new();
        for (name, param) in self.parameter_names.iter().zip(&tracked_params) {
            store.insert(name.clone(), param.clone());
        }

        // Create context with parameter store
        let mut ctx = Context::with_parameters(backend.clone(), store);

        // Run the program - it can contain ANY code (database calls, etc.)
        program.call(&mut ctx)?;

        // Get the total log probability (gradient-tracked)
        let trace = ctx.trace();
        let log_prob = trace.read().unwrap().total_log_prob().clone();

        // Compute gradients via automatic differentiation
        let gradients = backend.backward(log_prob.clone());

        // Extract gradients for each parameter
        let grad_vec: Vec<<BurnBackend<B> as ComputeBackend>::Tensor> = tracked_params
            .iter()
            .map(|param| {
                backend.grad(&gradients, param).unwrap_or_else(|| {
                    backend.scalar(<B::FloatElem as aleator_core::backend::float_type::AleatorFloat>::zero())
                })
            })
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
    ///
    /// # Panics
    ///
    /// Panics if trace is not unwrappable.
    pub fn compute_log_prob<P, B>(
        &self,
        program: &P,
        backend: &BurnBackend<B>,
        parameters: &[<BurnBackend<B> as ComputeBackend>::Tensor],
    ) -> Result<<BurnBackend<B> as ComputeBackend>::Tensor, GradientError>
    where
        P: Program<BurnBackend<B>>,
        B: AutodiffBackend,
        B::FloatElem: AleatorFloat,
    {
        if parameters.len() != self.num_params {
            return Err(GradientError::DimensionMismatch {
                expected: self.num_params,
                actual: parameters.len(),
            });
        }

        // Create parameter store with regular values only
        let mut param_store = ParameterStore::new();
        for (name, param) in self.parameter_names.iter().zip(parameters) {
            param_store.insert(name.clone(), param.clone());
        }

        // Create context with parameter store
        let mut ctx = Context::with_parameters(backend.clone(), param_store);

        // Run the program
        program.call(&mut ctx)?;

        // Get the total log probability
        let trace = ctx.trace();
        Ok(trace.read().unwrap().total_log_prob().clone())
    }
}

/// Discover the parameters of a probabilistic program.
///
/// This function runs a program once to discover what parameters it samples.
///
/// # Errors
///
/// Returns [`GradientError`] if the program execution fails during parameter discovery.
///
/// # Panics
///
/// Panics if trace is not unwrappable.
pub fn discover_parameters<P, B>(
    program: &P,
    backend: &BurnBackend<B>,
) -> Result<(Vec<String>, Vec<String>), GradientError>
where
    P: Program<BurnBackend<B>>,
    B: AutodiffBackend,
    B::FloatElem: AleatorFloat,
{
    let mut ctx = Context::new(backend.clone());
    program.call(&mut ctx)?;

    let trace = ctx.trace();
    let trace_guard = trace.read().unwrap();
    let sites = trace_guard.sites();

    // Collect parameter info as (name, distribution_type) pairs
    let mut param_info: Vec<(String, String)> = sites
        .values()
        .filter(|site| !site.as_ref().is_observed)
        .map(|site| {
            let site_ref = site.as_ref();
            (format!("{}", site_ref.address), site_ref.distribution_type.clone())
        })
        .collect();
    drop(trace_guard);

    // Sort by parameter names to ensure consistent ordering
    param_info.sort_by(|a, b| a.0.cmp(&b.0));

    // Split into separate vectors
    let (param_names, dist_types): (Vec<_>, Vec<_>) = param_info.into_iter().unzip();

    Ok((param_names, dist_types))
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
///
/// # Panics
///
/// Panics if trace is not unwrappable.
pub fn compute_gradients_with_injection<P, B>(
    program: &P,
    backend: &BurnBackend<B>,
    param_names: &[String],
    param_values: &[<BurnBackend<B> as ComputeBackend>::Tensor],
) -> Result<
    (
        <BurnBackend<B> as ComputeBackend>::Tensor,
        Vec<<BurnBackend<B> as ComputeBackend>::Tensor>,
    ),
    GradientError,
>
where
    P: Program<BurnBackend<B>> + Clone,
    B: AutodiffBackend,
    B::FloatElem: AleatorFloat,
{
    if param_names.len() != param_values.len() {
        return Err(GradientError::DimensionMismatch {
            expected: param_names.len(),
            actual: param_values.len(),
        });
    }

    // Create gradient-tracked parameters
    let tracked_params: Vec<<BurnBackend<B> as ComputeBackend>::Tensor> =
        param_values.iter().map(|p| backend.requires_grad(p.clone())).collect();

    // Create parameter store with tracked values
    let mut param_store = ParameterStore::new();
    for (name, param) in param_names.iter().zip(&tracked_params) {
        param_store.insert(name.clone(), param.clone());
    }

    // Create context with parameter store
    let mut ctx = Context::with_parameters(backend.clone(), param_store);

    // Run the program
    program.call(&mut ctx)?;

    // Get total log probability
    let trace = ctx.trace();
    let log_prob = trace.read().unwrap().total_log_prob().clone();

    // Compute gradients
    let gradients = backend.backward(log_prob.clone());

    // Extract gradients
    let grad_vec: Vec<<BurnBackend<B> as ComputeBackend>::Tensor> = tracked_params
        .iter()
        .map(|param| {
            backend.grad(&gradients, param).unwrap_or_else(|| {
                backend.scalar(<B::FloatElem as aleator_core::backend::float_type::AleatorFloat>::zero())
            })
        })
        .collect();

    Ok((log_prob, grad_vec))
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::TensorOps;
    use aleator_core::distributions::normal;
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = Autodiff<NdArray<f64>>;

    #[test]
    fn test_parameter_discovery() {
        let backend = BurnBackend::<TestBackend>::new();

        fn test_program(ctx: &mut Context<BurnBackend<TestBackend>>) -> Result<(), ContextError> {
            let backend = ctx.backend().clone();
            // Using concrete f64 since TestBackend = Autodiff<NdArray<f64>>
            let x = ctx.sample("x", &normal(&backend, 0.0, 1.0))?;
            let y = ctx.sample("y", &normal(&backend, 1.0, 2.0))?;
            let sum = backend.add(&x, &y);
            let sum_val = sum.as_scalar();
            ctx.observe("z", &normal(&backend, sum_val, 1.0), backend.scalar(3.0))?;
            Ok(())
        }

        let (param_names, dist_types) = discover_parameters(&test_program, &backend).unwrap();
        assert_eq!(param_names, vec!["x", "y"]);
        assert_eq!(dist_types, vec!["Normal", "Normal"]);
    }

    #[test]
    fn test_gradient_computation() {
        let backend = BurnBackend::<TestBackend>::new();

        fn test_program(ctx: &mut Context<BurnBackend<TestBackend>>) -> Result<(), ContextError> {
            let backend = ctx.backend().clone();
            let x = ctx.sample("x", &normal(&backend, 0.0, 1.0))?;
            let x_val = x.as_scalar();
            ctx.observe("y", &normal(&backend, x_val, 1.0), backend.scalar(2.0))?;
            Ok(())
        }

        let gradient_computer = GradientComputer::new(&test_program, &backend).unwrap();
        assert_eq!(gradient_computer.num_parameters(), 1);
        assert_eq!(gradient_computer.parameter_names(), vec!["x"]);
        assert_eq!(gradient_computer.distribution_types(), vec!["Normal"]);

        let params = vec![backend.scalar(1.0)];
        let (log_prob, gradients) = gradient_computer
            .compute_log_prob_and_gradient(&test_program, &backend, &params)
            .unwrap();

        // Should get finite values
        assert!(log_prob.as_scalar().is_finite());
        assert!(gradients.first().expect("Expected gradient").as_scalar().is_finite());
    }
}
