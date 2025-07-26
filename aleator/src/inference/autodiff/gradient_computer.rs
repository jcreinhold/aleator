//! Gradient computer using parameter injection.
//!
//! This module provides gradient computation for arbitrary probabilistic programs
//! using parameter injection that preserves gradient flow through computational graphs.
//!
//! # Design Philosophy
//!
//! The `GradientComputer` serves as the boundary between inference algorithms (like HMC, NUTS)
//! and probabilistic programs. This design follows the principle of "Simple Made Easy" - each
//! component has one clear responsibility:
//!
//! - **Inference algorithms** work in unconstrained space (ℝⁿ) for mathematical correctness
//! - **Probabilistic programs** work with constrained parameters for user-friendliness
//! - **GradientComputer** handles the transformation between these spaces transparently
//!
//! ## Why Handle Transforms Here?
//!
//! 1. **Centralization**: All transform logic lives in one place, not scattered across algorithms
//! 2. **Transparency**: Users write programs with natural constraints (e.g., probabilities in [0,1])
//! 3. **Correctness**: Autodiff automatically handles the chain rule through transforms
//! 4. **Reusability**: All gradient-based algorithms (HMC, NUTS, VI) benefit automatically
//!
//! ## Transform Flow
//!
//! ```text
//! Inference Algorithm              GradientComputer                    Probabilistic Program
//! (unconstrained space)                                               (constrained space)
//!        │                                                                     │
//!        ├──── parameters ───────────►│                                       │
//!        │     (e.g., y ∈ ℝ)          │──── inverse_transform ───────────────►│
//!        │                            │     (e.g., x = exp(y) > 0)           │
//!        │                            │                                       │
//!        │                            │◄──── compute log p(x|data) ──────────┤
//!        │                            │                                       │
//!        │                            │ Add Jacobian correction:             │
//!        │                            │ log p(y|data) = log p(x|data) + log|det(∂x/∂y)|
//!        │                            │                                       │
//!        │◄─── ∇log p(y|data) ───────┤ Autodiff handles chain rule          │
//!              (gradients w.r.t. y)   │ automatically via backpropagation    │
//! ```
//!
//! ## Mathematical Details
//!
//! For a parameter x with constraint C (e.g., x > 0), we use a transform T: ℝ → C.
//! When the inference algorithm works with unconstrained y ∈ ℝ:
//!
//! - Forward: x = T(y) (e.g., x = exp(y) for positivity constraint)
//! - Log probability: log p(y|data) = log p(T(y)|data) + log|det(J_T(y))|
//! - Gradient: ∇_y log p(y|data) computed automatically by autodiff
//!
//! The Jacobian correction ensures the change of variables is mathematically correct.

#![allow(clippy::doc_markdown)]

use crate::context::{Context, ContextError, ParameterStore};
use crate::inference::Program;
use crate::inference::transforms::{
    IdentityTransform, LogTransform, LogitTransform, ParameterTransform, transform_for_distribution,
};
use aleator_core::backend::ComputeBackend;
use aleator_core::backend::burn::{BurnBackend, GradientBackend};
use aleator_core::backend::float_type::AleatorFloat;
use burn::backend::{Autodiff, NdArray};
use burn::tensor::backend::AutodiffBackend;
use std::sync::Arc;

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
///
/// # Key Responsibilities
///
/// 1. **Parameter Discovery**: Identifies all sampled parameters in a probabilistic program
/// 2. **Transform Management**: Determines and applies appropriate transforms based on distribution constraints
/// 3. **Gradient Computation**: Computes gradients of log probability w.r.t. unconstrained parameters
/// 4. **Jacobian Correction**: Ensures mathematical correctness when working with transformed parameters
///
/// # Usage by Inference Algorithms
///
/// Inference algorithms (HMC, NUTS, etc.) work in unconstrained space but need gradients
/// of the log probability. The `GradientComputer` bridges this gap:
///
/// ```text
/// HMC provides: y ∈ ℝⁿ (unconstrained parameters)
/// GradientComputer:
///   1. Transforms y → x (constrained space) via inverse_transform
///   2. Evaluates program with x
///   3. Adds Jacobian correction to log p(x)
///   4. Returns ∇_y log p(y) via autodiff
/// ```
#[derive(Clone)]
pub struct GradientComputer {
    /// Names of the program's parameters in discovery order
    parameter_names: Vec<String>,
    /// Distribution types for each parameter (e.g., "Beta", "Gamma", "Normal")
    /// Used to determine appropriate transforms
    distribution_types: Vec<String>,
    /// Number of parameters (cached for efficiency)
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
    /// This method is the core of the gradient computation system and handles the
    /// complexity of parameter transforms transparently. It works with arbitrary
    /// programs that may contain impure code - only the probabilistic parts
    /// (sample/observe calls) need to preserve gradient flow.
    ///
    /// # Parameter Transform Handling
    ///
    /// This method automatically detects and handles parameter transformations:
    ///
    /// 1. **Transform Detection**: Based on distribution types discovered during initialization
    /// 2. **Unconstrained → Constrained**: When transforms exist, assumes input is unconstrained
    /// 3. **Jacobian Correction**: Adds log|det(∂x/∂y)| to ensure correct change of variables
    /// 4. **Gradient Computation**: Autodiff handles chain rule through transforms automatically
    ///
    /// ## Example Transform Flow
    ///
    /// For a Gamma-distributed parameter (positive constraint):
    /// ```text
    /// Input: y = 1.5 (unconstrained)
    /// Transform: x = exp(1.5) ≈ 4.48 (constrained > 0)
    /// Program sees: x = 4.48
    /// Jacobian: log|det(∂x/∂y)| = log(exp(y)) = y = 1.5
    /// Final log p(y) = log p(x) + 1.5
    /// Gradient: ∇_y via autodiff (includes transform chain rule)
    /// ```
    ///
    /// # Arguments
    ///
    /// * `program` - The probabilistic program to evaluate
    /// * `parameters` - Parameter values (assumed unconstrained if transforms apply)
    /// * `backend` - The autodiff backend for computation
    ///
    /// # Returns
    ///
    /// Tuple of (log_probability, gradients) where gradients are w.r.t. input parameters
    ///
    /// # Errors
    ///
    /// Returns [`GradientError`] if:
    /// - Parameter dimensions don't match expected
    /// - Program execution fails
    /// - Gradient computation fails
    ///
    /// # Panics
    ///
    /// Panics if trace lock is poisoned (indicates severe concurrency bug)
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

        // Create transforms for each parameter based on distribution type
        // DESIGN DECISION: We determine transforms based on distribution types discovered
        // during initialization. This ensures consistency between discovery and computation.
        let transforms: Vec<Arc<dyn ParameterTransform<BurnBackend<B>>>> = self
            .distribution_types
            .iter()
            .map(|dist_type| -> Arc<dyn ParameterTransform<BurnBackend<B>>> {
                match transform_for_distribution(dist_type) {
                    "logit" => Arc::new(LogitTransform), // For Beta, bounded distributions
                    "log" => Arc::new(LogTransform),     // For Gamma, positive distributions
                    _ => Arc::new(IdentityTransform),    // For unconstrained (e.g., Normal)
                }
            })
            .collect();

        // Create gradient-tracked parameters
        // These are the input parameters that we'll compute gradients w.r.t.
        let tracked_params: Vec<<BurnBackend<B> as ComputeBackend>::Tensor> =
            parameters.iter().map(|p| backend.requires_grad(p.clone())).collect();

        // Check if we have any non-identity transforms
        // CRITICAL: This determines our interpretation of the input parameters
        let has_transforms = self
            .distribution_types
            .iter()
            .any(|dist_type| transform_for_distribution(dist_type) != "identity");

        // DESIGN DECISION: When any parameter has a transform, we assume ALL parameters
        // are provided in unconstrained space. This is because inference algorithms
        // (HMC, NUTS) work entirely in unconstrained space for mathematical correctness.
        //
        // This assumption is safe because:
        // 1. Identity transform is f(x) = x, so unconstrained = constrained
        // 2. Inference algorithms should always provide unconstrained parameters
        // 3. This makes the API consistent - no mixing of spaces
        let (constrained_params, needs_jacobian) = if has_transforms {
            // Apply inverse transforms: unconstrained → constrained
            // Example: y (ℝ) → x = exp(y) (ℝ⁺) for Gamma distribution
            let params: Vec<_> = tracked_params
                .iter()
                .zip(&transforms)
                .map(|(param, transform)| transform.inverse_transform(backend, param))
                .collect();
            (params, true)
        } else {
            // No transforms needed - all distributions are unconstrained (e.g., all Normal)
            (tracked_params.clone(), false)
        };

        // Create parameter store with constrained values
        let mut store = ParameterStore::new();
        for (name, param) in self.parameter_names.iter().zip(&constrained_params) {
            store.insert(name.clone(), param.clone());
        }

        // Create context with parameter store
        let mut ctx = Context::with_parameters(backend.clone(), store);

        // Run the program - it gets constrained values as expected
        program.call(&mut ctx)?;

        // Get the total log probability
        let trace = ctx.trace();
        let mut log_prob = trace.read().unwrap().total_log_prob().clone();

        // Add Jacobian correction if we transformed parameters
        // MATHEMATICAL NECESSITY: When we change variables from constrained (x) to
        // unconstrained (y), the probability density must be adjusted by the Jacobian
        // of the transformation to maintain mathematical correctness.
        //
        // Change of variables formula:
        // p(y) = p(x) * |det(∂x/∂y)|
        // log p(y) = log p(x) + log|det(∂x/∂y)|
        //
        // Example for log transform (y = log(x), x = exp(y)):
        // - Jacobian: ∂x/∂y = ∂exp(y)/∂y = exp(y) = x
        // - Log absolute determinant: log|x| = log(exp(y)) = y
        // - So we add y to the log probability
        if needs_jacobian {
            // Compute log|det(Jacobian)| for each transformed parameter
            let jacobian_correction: <BurnBackend<B> as ComputeBackend>::Tensor = tracked_params
                .iter()
                .zip(&transforms)
                .map(|(param, transform)| transform.log_abs_det_jacobian(backend, param))
                .fold(
                    backend.scalar(<B::FloatElem as aleator_core::backend::float_type::AleatorFloat>::zero()),
                    |acc, jacobian| backend.add(&acc, &jacobian), // Sum log determinants
                );

            // Apply the correction to get log p(y) from log p(x)
            log_prob = backend.add(&log_prob, &jacobian_correction);
        }

        // Compute gradients via automatic differentiation
        // CRITICAL: Autodiff automatically handles the chain rule through transforms!
        // When we computed log_prob using transformed parameters, the computational
        // graph includes the transform operations. Autodiff will correctly propagate
        // gradients through: y → x = transform(y) → log p(x) → log p(y)
        //
        // This is why we work at the GradientComputer level - autodiff does the
        // heavy lifting of computing ∇_y log p(y) correctly, including all the
        // complex chain rule calculations through the transforms.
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
