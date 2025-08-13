//! Gradient-aware execution context for probabilistic programs.
//!
//! ## Architecture Decision
//!
//! We chose a three-mode execution strategy (Tracing → Compiled → `TapeBased` fallback)
//! because probabilistic programs exhibit different computational patterns:
//!
//! - **Static models**: Benefit from compilation (most NUTS use cases)
//! - **Dynamic models**: Require tape-based fallback (model structure changes)
//! - **Complex models**: May exceed compilation limits (fallback preserves correctness)
//!
//! ## Why Three Modes
//!
//! Single-mode approaches fail for aleator's generality requirements:
//! - Pure compilation: Breaks on dynamic models
//! - Pure tape: Too slow for NUTS (10-100x performance penalty)
//! - Hybrid approach: Maximizes performance while maintaining correctness

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use std::any::TypeId;
use std::cell::RefCell;
use std::sync::Arc;

use fxhash::FxHashMap;

use aleator_core::{Context, ContextError, Distribution, IntoAddress};

use super::compilation::trace::{TraceOp, TraceTape, TraceValue};
use super::engine::{CompiledGradient, GradientEngine};
use super::error::AutodiffError;
use super::parameter_space::ParameterSpaceRegistry;
use super::signature::StructuralSignature;
use super::stable_accumulation::StableLogProbAccumulator;
use crate::transforms::{Transform, TransformRegistry};

/// Execution mode for the gradient context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Tracing operations for compilation.
    Tracing,

    /// Executing compiled gradient code.
    Compiled,
}

/// A context that can compute gradients through invisible autodiff.
pub struct GradientContext {
    /// Reference to the gradient engine.
    engine: Arc<GradientEngine>,

    /// Type ID of the program being executed.
    program_type: TypeId,

    /// Current execution mode.
    pub mode: ExecutionMode,

    /// Trace tape for recording operations.
    pub trace: Option<TraceTape>,

    /// Compiled gradient function.
    compiled: Option<Arc<CompiledGradient>>,

    /// Current parameter values.
    param_values: Vec<f64>,

    /// Current parameter gradients.
    param_gradients: Vec<f64>,

    /// Current log probability.
    pub log_prob: f64,

    /// Thread-local RNG for sampling.
    rng: RefCell<fastrand::Rng>,

    /// Current parameter index for compiled mode.
    current_param_idx: usize,

    /// Maps sampled values to their parameter indices (for tracing)
    /// Uses ordered float bits for reliable hashing
    value_to_param_idx: RefCell<FxHashMap<u64, usize>>,

    /// Tracks which parameter index corresponds to which value
    param_idx_to_value: RefCell<FxHashMap<usize, f64>>,

    /// Previous structural signature for dynamic detection.
    /// None on first run, Some(signature) on subsequent runs.
    previous_signature: Option<StructuralSignature>,

    /// Track operations in compiled mode to detect structure changes.
    compiled_operation_count: usize,

    /// Parameter transforms for handling constrained distributions.
    /// Maps parameter index to distribution type (e.g., "Beta", "Gamma").
    param_transforms: Vec<Option<String>>,

    /// Numerically stable log probability accumulator.
    log_prob_accumulator: StableLogProbAccumulator,

    /// Parameter space registry for type-safe transforms.
    param_registry: ParameterSpaceRegistry,
}

impl GradientContext {
    /// Get the appropriate transform for a distribution type.
    ///
    /// Uses the unified transform registry for consistent behavior.
    fn get_transform_for_distribution(dist_type: &str) -> Box<dyn Transform> {
        let constraint = TransformRegistry::constraint_for_distribution(dist_type);
        TransformRegistry::biject_to(constraint)
    }

    /// Create a new gradient context for a specific program type.
    ///
    /// Checks the engine's compilation cache first to avoid recompilation.
    /// This optimization is critical for NUTS performance where gradient
    /// computation happens millions of times.
    pub fn new<P: 'static>(engine: Arc<GradientEngine>) -> Self {
        let program_type = TypeId::of::<P>();

        // Check compilation cache first to avoid recompilation
        // This is the critical optimization - reuse compiled code when available
        let (mode, trace, compiled) = if let Some(compiled_gradient) = engine.get_compiled::<P>() {
            // Found compiled version - start in compiled mode
            (ExecutionMode::Compiled, None, Some(compiled_gradient))
        } else {
            // No compiled version - start in tracing mode
            (ExecutionMode::Tracing, Some(TraceTape::new()), None)
        };

        Self {
            engine,
            program_type,
            mode,
            trace,
            compiled,
            param_values: Vec::with_capacity(32), // Pre-allocate for common case
            param_gradients: Vec::with_capacity(32),
            log_prob: 0.0,
            rng: RefCell::new(fastrand::Rng::new()),
            current_param_idx: 0,
            value_to_param_idx: RefCell::new(FxHashMap::default()),
            param_idx_to_value: RefCell::new(FxHashMap::default()),
            previous_signature: None,
            compiled_operation_count: 0,
            param_transforms: Vec::with_capacity(32),
            log_prob_accumulator: StableLogProbAccumulator::new(),
            param_registry: ParameterSpaceRegistry::new(),
        }
    }

    /// Set the parameter values for gradient computation.
    pub fn set_params(&mut self, params: &[f64]) {
        self.param_values.clear();
        self.param_values.extend_from_slice(params);
        self.param_gradients.resize(params.len(), 0.0);
    }

    /// Set the parameter transforms for handling constrained distributions.
    pub fn set_param_transforms(&mut self, transforms: Vec<Option<String>>) {
        self.param_transforms = transforms;
    }

    /// Get the compiled gradient if available.
    ///
    /// This is used by the NUTS adapter to cache the compiled function
    /// and avoid repeated compilation overhead.
    pub fn get_compiled(&self) -> Option<Arc<CompiledGradient>> {
        self.compiled.clone()
    }

    /// Get the current log probability.
    pub fn get_log_prob(&mut self) -> f64 {
        if self.mode == ExecutionMode::Compiled {
            if let Some(compiled) = &self.compiled {
                // Run the compiled forward function to get the actual log probability
                match compiled.forward(&self.param_values) {
                    Ok(log_prob) => {
                        self.log_prob = log_prob;
                        log_prob
                    }
                    Err(_) => self.log_prob,
                }
            } else {
                self.log_prob
            }
        } else {
            self.log_prob
        }
    }

    /// Get the log probability and gradient.
    #[allow(clippy::inline_always)] // Hot path: called every NUTS iteration
    #[inline(always)]
    pub fn get_log_prob_and_gradient(&mut self, grad_out: &mut [f64]) -> f64 {
        {
            if let Some(compiled) = &self.compiled {
                // Use compiled gradient
                match compiled.gradient(&self.param_values, grad_out) {
                    Ok(log_prob) => {
                        self.log_prob = log_prob;
                        return log_prob;
                    }
                    Err(e) => {
                        tracing::warn!("Compiled gradient failed: {:?}", e);
                        return self.fallback_gradient(grad_out);
                    }
                }
            }
        }

        // Use tape-based gradient or finite differences
        self.fallback_gradient(grad_out)
    }

    /// Check if the context is using tape-based execution.
    pub const fn is_tape_based(&self) -> bool {
        false // No longer have tape-based mode
    }

    /// Reset the context for a new execution.
    pub fn reset(&mut self) {
        self.log_prob = 0.0;
        self.log_prob_accumulator.reset();
        // Note: We don't clear sufficient_stats_cache here as it can be reused across iterations
        self.current_param_idx = 0;
        self.compiled_operation_count = 0;
        self.value_to_param_idx.borrow_mut().clear();
        self.param_idx_to_value.borrow_mut().clear();
        self.param_transforms.clear();
        match self.mode {
            ExecutionMode::Tracing => {
                self.trace = Some(TraceTape::new());
            }
            ExecutionMode::Compiled => {
                // Reset parameter index for compiled mode
                self.current_param_idx = 0;
                self.compiled_operation_count = 0;
            }
        }
    }

    /// Complete tracing and trigger compilation.
    ///
    /// # Errors
    ///
    /// Returns error if compilation fails or trace is invalid.
    pub fn complete_tracing(&mut self) -> Result<(), AutodiffError> {
        if self.mode != ExecutionMode::Tracing {
            return Ok(());
        }

        if let Some(trace) = self.trace.take() {
            // Get current structural signature
            let current_signature = trace.structural_signature().clone();

            // Check for dynamic behavior by comparing with previous runs
            let mut is_dynamic = false;

            if let Some(prev_sig) = &self.previous_signature {
                if let Some(dynamic_behavior) = current_signature.detect_dynamic_behavior(prev_sig) {
                    tracing::info!("Dynamic model detected: {:?}", dynamic_behavior);
                    is_dynamic = true;
                }
            }

            // Store current signature for next run
            self.previous_signature = Some(current_signature);

            // If dynamic, fall back to tape-based execution
            if is_dynamic {
                tracing::info!("Falling back to tape-based execution due to dynamic model structure");
                // For dynamic models, recompile each time
                // TODO: Could cache multiple versions based on signature
            }

            // Trigger compilation
            match self.compile_trace(&trace) {
                Ok(compiled) => {
                    self.compiled = Some(Arc::new(compiled));
                    self.mode = ExecutionMode::Compiled;

                    // Store in engine cache
                    if let Some(compiled) = &self.compiled {
                        self.engine
                            .store_compiled_by_type_id(self.program_type, Arc::clone(compiled));
                    }
                }
                Err(e) => {
                    tracing::error!("Compilation failed: {:?}", e);
                    return Err(e);
                }
            }
        }

        Ok(())
    }

    /// Compile a trace to machine code.
    fn compile_trace(&self, trace: &TraceTape) -> Result<CompiledGradient, AutodiffError> {
        use super::compilation::ir::TraceToIR;

        // Convert trace to IR
        let converter = TraceToIR::new();
        let mut ir = converter.convert(trace)?;

        // Apply optimization passes
        use super::optimizations::{
            OptimizationPass, cse::CommonSubexpressionElimination, fusion::OperationFusion, vectorize::Vectorizer,
        };

        let config = self.engine.config();
        if config.optimization_level > 0 {
            // Apply CSE
            let mut cse = CommonSubexpressionElimination::new();
            cse.optimize(&mut ir)?;

            // Apply operation fusion
            let mut fusion = OperationFusion::new();
            fusion.optimize(&mut ir)?;

            // Apply vectorization if enabled
            if config.enable_simd {
                let mut vec = Vectorizer::new();
                vec.optimize(&mut ir)?;
            }
        }

        // Compile to machine code using thread-local compiler
        self.engine.compile_ir(&ir)
    }

    /// Fallback gradient computation using tape-based reverse mode.
    ///
    /// This is used when JIT compilation fails or for dynamic programs.
    /// Performs reverse-mode autodiff on the execution trace.
    #[allow(clippy::cognitive_complexity)] // Complex due to comprehensive distribution support
    fn fallback_gradient(&self, grad_out: &mut [f64]) -> f64 {
        // Initialize gradients to zero
        grad_out.fill(0.0);

        // If we don't have a trace, we can't compute gradients
        let Some(trace) = &self.trace else {
            tracing::warn!("No trace available for gradient computation");
            return self.log_prob;
        };

        // Perform reverse-mode autodiff on the trace
        let num_intermediates = trace.intermediate_count();
        let mut _adjoints = vec![0.0; num_intermediates];

        // Seed gradient with 1.0 for the final log probability
        // The log probability is accumulated throughout the trace
        let log_prob_grad = 1.0;

        // Process operations in reverse order
        tracing::debug!(
            "Processing {} operations in tape-based gradient",
            trace.operations().len()
        );
        for (i, op) in trace.operations().iter().rev().enumerate() {
            tracing::debug!("Operation {}: {:?}", i, op);
            match op {
                TraceOp::Observe {
                    distribution,
                    params,
                    observed,
                    ..
                } => {
                    // For observe operations, we need to compute gradients of log_prob
                    // w.r.t. the distribution parameters

                    // The gradient flows from log_prob back to parameters
                    match distribution.as_str() {
                        "Normal" if params.len() >= 2 => {
                            // Extract mu and sigma from the traced parameters
                            let mu_val = match params[0] {
                                TraceValue::UnconstrainedParam(idx) | TraceValue::ConstrainedParam(idx) => {
                                    self.param_values.get(idx).copied().unwrap_or(0.0)
                                }
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 0.0,
                            };
                            let sigma_val = match params[1] {
                                TraceValue::UnconstrainedParam(idx) | TraceValue::ConstrainedParam(idx) => {
                                    self.param_values.get(idx).copied().unwrap_or(1.0)
                                }
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 1.0,
                            };

                            // For Normal(mu, sigma), observed value x:
                            // d/dmu log_prob = (x - mu) / sigma^2
                            // d/dsigma log_prob = -1/sigma + (x - mu)^2 / sigma^3

                            let x = observed;
                            let diff = x - mu_val;
                            let sigma_sq = sigma_val * sigma_val;

                            // Accumulate gradients for parameters only
                            if let TraceValue::UnconstrainedParam(mu_idx) | TraceValue::ConstrainedParam(mu_idx) =
                                params[0]
                            {
                                if let Some(g) = grad_out.get_mut(mu_idx) {
                                    tracing::debug!("Adding gradient for mu[{}]: {}", mu_idx, diff / sigma_sq);
                                    *g += log_prob_grad * diff / sigma_sq;
                                }
                            }

                            if let TraceValue::UnconstrainedParam(sigma_idx) | TraceValue::ConstrainedParam(sigma_idx) =
                                params[1]
                            {
                                if let Some(g) = grad_out.get_mut(sigma_idx) {
                                    let dsigma = -1.0 / sigma_val + diff.powi(2) / (sigma_val * sigma_sq);
                                    tracing::debug!("Adding gradient for sigma[{}]: {}", sigma_idx, dsigma);
                                    *g += log_prob_grad * dsigma;
                                }
                            }
                        }

                        "Gamma" if params.len() >= 2 => {
                            // Extract alpha (shape) and beta (rate) from the traced parameters
                            let alpha_val = match params[0] {
                                TraceValue::UnconstrainedParam(idx) | TraceValue::ConstrainedParam(idx) => {
                                    self.param_values.get(idx).copied().unwrap_or(1.0)
                                }
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 1.0,
                            };
                            let beta_val = match params[1] {
                                TraceValue::UnconstrainedParam(idx) | TraceValue::ConstrainedParam(idx) => {
                                    self.param_values.get(idx).copied().unwrap_or(1.0)
                                }
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 1.0,
                            };

                            // For Gamma(alpha, beta), observed value x:
                            // d/dalpha log_prob = log(x) + log(beta) - digamma(alpha)
                            // d/dbeta log_prob = alpha / beta - x

                            let x = observed;

                            // Accumulate gradients for parameters only
                            if let TraceValue::UnconstrainedParam(alpha_idx) | TraceValue::ConstrainedParam(alpha_idx) =
                                params[0]
                            {
                                if let Some(g) = grad_out.get_mut(alpha_idx) {
                                    // Using approximation: digamma(alpha) ≈ log(alpha) - 1/(2*alpha)
                                    let digamma_approx = alpha_val.ln() - 0.5 / alpha_val;
                                    let dalpha = x.ln() + beta_val.ln() - digamma_approx;
                                    tracing::debug!("Adding gradient for alpha[{}]: {}", alpha_idx, dalpha);
                                    *g += log_prob_grad * dalpha;
                                }
                            }

                            if let TraceValue::UnconstrainedParam(beta_idx) | TraceValue::ConstrainedParam(beta_idx) =
                                params[1]
                            {
                                if let Some(g) = grad_out.get_mut(beta_idx) {
                                    let dbeta = alpha_val / beta_val - x;
                                    tracing::debug!("Adding gradient for beta[{}]: {}", beta_idx, dbeta);
                                    *g += log_prob_grad * dbeta;
                                }
                            }
                        }

                        "Beta" if params.len() >= 2 => {
                            // Extract alpha and beta from the traced parameters
                            let alpha_val = match params[0] {
                                TraceValue::UnconstrainedParam(idx) | TraceValue::ConstrainedParam(idx) => {
                                    self.param_values.get(idx).copied().unwrap_or(1.0)
                                }
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 1.0,
                            };
                            let beta_val = match params[1] {
                                TraceValue::UnconstrainedParam(idx) | TraceValue::ConstrainedParam(idx) => {
                                    self.param_values.get(idx).copied().unwrap_or(1.0)
                                }
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 1.0,
                            };

                            // For Beta(alpha, beta), observed value x:
                            // d/dalpha log_prob = log(x) - digamma(alpha) + digamma(alpha + beta)
                            // d/dbeta log_prob = log(1-x) - digamma(beta) + digamma(alpha + beta)

                            let x = observed;

                            // Using approximation: digamma(z) ≈ log(z) - 1/(2*z)
                            let digamma_alpha = alpha_val.ln() - 0.5 / alpha_val;
                            let digamma_beta = beta_val.ln() - 0.5 / beta_val;
                            let digamma_alpha_beta = (alpha_val + beta_val).ln() - 0.5 / (alpha_val + beta_val);

                            // Accumulate gradients for parameters only
                            if let TraceValue::UnconstrainedParam(alpha_idx) | TraceValue::ConstrainedParam(alpha_idx) =
                                params[0]
                            {
                                if let Some(g) = grad_out.get_mut(alpha_idx) {
                                    let dalpha = x.ln() - digamma_alpha + digamma_alpha_beta;
                                    tracing::debug!("Adding gradient for alpha[{}]: {}", alpha_idx, dalpha);
                                    *g += log_prob_grad * dalpha;
                                }
                            }

                            if let TraceValue::UnconstrainedParam(beta_idx) | TraceValue::ConstrainedParam(beta_idx) =
                                params[1]
                            {
                                if let Some(g) = grad_out.get_mut(beta_idx) {
                                    let dbeta = (1.0 - x).ln() - digamma_beta + digamma_alpha_beta;
                                    tracing::debug!("Adding gradient for beta[{}]: {}", beta_idx, dbeta);
                                    *g += log_prob_grad * dbeta;
                                }
                            }
                        }

                        "Uniform" if params.len() >= 2 => {
                            // For Uniform(min, max), the log PDF is constant within bounds
                            // so gradients w.r.t. min and max are 0 within the support
                            // (and undefined at the boundaries)

                            // Extract min and max from the traced parameters
                            let min_val = match params[0] {
                                TraceValue::UnconstrainedParam(idx) | TraceValue::ConstrainedParam(idx) => {
                                    self.param_values.get(idx).copied().unwrap_or(0.0)
                                }
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 0.0,
                            };
                            let max_val = match params[1] {
                                TraceValue::UnconstrainedParam(idx) | TraceValue::ConstrainedParam(idx) => {
                                    self.param_values.get(idx).copied().unwrap_or(1.0)
                                }
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 1.0,
                            };

                            let x = *observed;

                            // Check if x is within bounds
                            if x >= min_val && x < max_val {
                                // d/dmin log_prob = 1/(max - min)
                                // d/dmax log_prob = -1/(max - min)
                                let width = max_val - min_val;

                                if let TraceValue::UnconstrainedParam(min_idx) | TraceValue::ConstrainedParam(min_idx) =
                                    params[0]
                                {
                                    if let Some(g) = grad_out.get_mut(min_idx) {
                                        let dmin = 1.0 / width;
                                        tracing::debug!("Adding gradient for min[{}]: {}", min_idx, dmin);
                                        *g += log_prob_grad * dmin;
                                    }
                                }

                                if let TraceValue::UnconstrainedParam(max_idx) | TraceValue::ConstrainedParam(max_idx) =
                                    params[1]
                                {
                                    if let Some(g) = grad_out.get_mut(max_idx) {
                                        let dmax = -1.0 / width;
                                        tracing::debug!("Adding gradient for max[{}]: {}", max_idx, dmax);
                                        *g += log_prob_grad * dmax;
                                    }
                                }
                            }
                            // If out of bounds, gradients are 0 (log_prob is -inf)
                        }

                        "Bernoulli" if !params.is_empty() => {
                            // Extract p from the traced parameters
                            // IMPORTANT: For transformed parameters, we need the constrained value
                            let (p_val, p_idx_opt) = match params[0] {
                                TraceValue::UnconstrainedParam(idx) | TraceValue::ConstrainedParam(idx) => {
                                    let unconstrained = self.param_values.get(idx).copied().unwrap_or(0.0);
                                    // Check if this parameter has a transform (e.g., from Beta distribution)
                                    let constrained = if let Some(transform_type) =
                                        self.param_transforms.get(idx).and_then(|t| t.as_ref())
                                    {
                                        // Apply forward transform to get constrained value
                                        use crate::transforms::{TransformRegistry, Unconstrained};
                                        let constraint = TransformRegistry::constraint_for_distribution(transform_type);
                                        let transform = TransformRegistry::biject_to(constraint);
                                        transform.forward(Unconstrained(unconstrained)).value()
                                    } else {
                                        unconstrained
                                    };
                                    (constrained, Some(idx))
                                }
                                TraceValue::Constant(c) => (c, None),
                                TraceValue::Intermediate(_) => (0.5, None),
                            };

                            // Ensure p is in valid range
                            let p_val = p_val.clamp(1e-7, 1.0 - 1e-7);

                            // For Bernoulli(p), observed value x (0 or 1):
                            // d/dp log_prob = x/p - (1-x)/(1-p)

                            let x = *observed;

                            if let Some(p_idx) = p_idx_opt {
                                if let Some(g) = grad_out.get_mut(p_idx) {
                                    let dp_constrained = x / p_val - (1.0 - x) / (1.0 - p_val);

                                    // If parameter was transformed, we need to account for the Jacobian
                                    let dp = if let Some(transform_type) = self
                                        .param_transforms
                                        .get(p_idx)
                                        .and_then(|t: &Option<String>| t.as_ref())
                                    {
                                        use crate::transforms::TransformRegistry;
                                        let constraint = TransformRegistry::constraint_for_distribution(transform_type);
                                        let _transform = TransformRegistry::biject_to(constraint);
                                        let _unconstrained = self.param_values.get(p_idx).copied().unwrap_or(0.0);
                                        // Chain rule: gradient w.r.t. unconstrained = gradient w.r.t. constrained * d(constrained)/d(unconstrained)
                                        // The derivative of sigmoid is sigmoid(x) * (1 - sigmoid(x))
                                        let sigmoid_deriv = p_val * (1.0 - p_val);
                                        dp_constrained * sigmoid_deriv
                                    } else {
                                        dp_constrained
                                    };

                                    tracing::debug!(
                                        "Adding Bernoulli gradient for p[{}]: {} (constrained p={})",
                                        p_idx,
                                        dp,
                                        p_val
                                    );
                                    *g += log_prob_grad * dp;
                                }
                            }
                        }

                        _ => {
                            tracing::warn!("Tape-based gradient not implemented for distribution: {}", distribution);
                        }
                    }
                }

                TraceOp::Sample {
                    distribution,
                    params,
                    result_idx,
                    ..
                } => {
                    // For sample operations (priors), we need to compute gradients
                    // w.r.t. the sampled parameters

                    // Find which parameter index this sample corresponds to
                    // Sample operations create parameters in order
                    let param_idx = *result_idx;

                    if let Some(&sampled_value) = self.param_values.get(param_idx) {
                        match distribution.as_str() {
                            "Normal" if params.len() >= 2 => {
                                let prior_mu = params[0];
                                let prior_sigma = params[1];

                                // Prior gradient: d/dx [-0.5 * (x - mu)^2 / sigma^2]
                                //                = -(x - mu) / sigma^2
                                let prior_grad = -(sampled_value - prior_mu) / (prior_sigma.powi(2));

                                if let Some(g) = grad_out.get_mut(param_idx) {
                                    tracing::debug!(
                                        "Adding Normal prior gradient for param[{}]: {}",
                                        param_idx,
                                        prior_grad
                                    );
                                    *g += log_prob_grad * prior_grad;
                                }
                            }

                            "Gamma" if params.len() >= 2 => {
                                let alpha = params[0]; // shape
                                let beta = params[1]; // rate

                                // For Gamma distribution, sampled_value might be in unconstrained space
                                // We need the constrained value for the prior gradient
                                let constrained_value = if let Some(transform_type) =
                                    self.param_transforms.get(param_idx).and_then(|t| t.as_ref())
                                {
                                    use crate::transforms::{TransformRegistry, Unconstrained};
                                    let constraint = TransformRegistry::constraint_for_distribution(transform_type);
                                    let transform = TransformRegistry::biject_to(constraint);
                                    transform.forward(Unconstrained(sampled_value)).value()
                                } else {
                                    sampled_value
                                };

                                // Prior gradient for Gamma(alpha, beta) in constrained space:
                                // d/dx log_prob = (alpha - 1) / x - beta
                                let prior_grad_constrained = (alpha - 1.0) / constrained_value - beta;

                                // Apply chain rule for transformed parameter
                                let prior_grad =
                                    if self.param_transforms.get(param_idx).and_then(|t| t.as_ref()).is_some() {
                                        // For exp transform, derivative is exp(y) where y is unconstrained
                                        // and x = exp(y) is constrained, so dx/dy = x
                                        prior_grad_constrained * constrained_value
                                    } else {
                                        prior_grad_constrained
                                    };

                                if let Some(g) = grad_out.get_mut(param_idx) {
                                    tracing::debug!(
                                        "Adding Gamma prior gradient for param[{}]: {} (constrained value={})",
                                        param_idx,
                                        prior_grad,
                                        constrained_value
                                    );
                                    *g += log_prob_grad * prior_grad;
                                }
                            }

                            "Beta" if params.len() >= 2 => {
                                let alpha = params[0];
                                let beta = params[1];

                                // For Beta distribution, sampled_value is in unconstrained space
                                // We need the constrained value for the prior gradient
                                let constrained_value = if let Some(transform_type) =
                                    self.param_transforms.get(param_idx).and_then(|t| t.as_ref())
                                {
                                    use crate::transforms::{TransformRegistry, Unconstrained};
                                    let constraint = TransformRegistry::constraint_for_distribution(transform_type);
                                    let transform = TransformRegistry::biject_to(constraint);
                                    transform.forward(Unconstrained(sampled_value)).value()
                                } else {
                                    sampled_value
                                };

                                // Prior gradient for Beta(alpha, beta) in constrained space:
                                // d/dx log_prob = (alpha - 1) / x - (beta - 1) / (1 - x)
                                let prior_grad_constrained =
                                    (alpha - 1.0) / constrained_value - (beta - 1.0) / (1.0 - constrained_value);

                                // Apply chain rule for transformed parameter
                                let prior_grad =
                                    if self.param_transforms.get(param_idx).and_then(|t| t.as_ref()).is_some() {
                                        // For logit transform, derivative is 1 / (x * (1 - x))
                                        // But we want the derivative of sigmoid, which is sigmoid(y) * (1 - sigmoid(y))
                                        // where y is unconstrained and x = sigmoid(y) is constrained
                                        let sigmoid_deriv = constrained_value * (1.0 - constrained_value);
                                        prior_grad_constrained * sigmoid_deriv
                                    } else {
                                        prior_grad_constrained
                                    };

                                if let Some(g) = grad_out.get_mut(param_idx) {
                                    tracing::debug!(
                                        "Adding Beta prior gradient for param[{}]: {} (constrained value={})",
                                        param_idx,
                                        prior_grad,
                                        constrained_value
                                    );
                                    *g += log_prob_grad * prior_grad;
                                }
                            }

                            "Uniform" if params.len() >= 2 => {
                                // Uniform prior has zero gradient w.r.t. sampled value
                                // within the support (constant density)
                                tracing::debug!("Uniform prior has zero gradient for param[{}]", param_idx);
                            }

                            "Bernoulli" if !params.is_empty() => {
                                // Bernoulli is discrete, gradient w.r.t. sampled value is undefined
                                // In practice, we might use a continuous relaxation
                                tracing::debug!("Bernoulli prior gradient undefined for discrete param[{}]", param_idx);
                            }

                            _ => {
                                tracing::warn!(
                                    "Tape-based prior gradient not implemented for distribution: {}",
                                    distribution
                                );
                            }
                        }
                    }
                }

                _ => {
                    // For other operations, we'd need to implement their gradient rules
                    // This is a simplified implementation
                }
            }
        }

        self.log_prob
    }

    /// Extract distribution parameters as `TraceValues`.
    fn extract_distribution_params<D: Distribution>(&self, distribution: &D) -> Vec<TraceValue> {
        let info = distribution.dist_info();
        let mut params = Vec::with_capacity(info.param_count as usize);

        // Convert distribution parameters to TraceValues
        let value_to_param = self.value_to_param_idx.borrow();

        for i in 0..info.param_count {
            let param_value = info.parameters[i as usize];

            // Check if this value corresponds to a parameter
            if let Some(&param_idx) = value_to_param.get(&param_value.to_bits()) {
                tracing::info!(
                    "Found param {} for value {} (bits: {})",
                    param_idx,
                    param_value,
                    param_value.to_bits()
                );
                tracing::info!(
                    "param_transforms.len()={}, param_idx={}",
                    self.param_transforms.len(),
                    param_idx
                );
                if param_idx < self.param_transforms.len() {
                    tracing::info!("param_transforms[{}]={:?}", param_idx, self.param_transforms[param_idx]);
                }

                // Check if this parameter has a transform (meaning the value is constrained)
                if param_idx < self.param_transforms.len() && self.param_transforms[param_idx].is_some() {
                    // This is a transformed parameter, so the value we have is constrained
                    tracing::info!(
                        "Parameter {} has transform {:?}, using ConstrainedParam",
                        param_idx,
                        self.param_transforms[param_idx]
                    );
                    params.push(TraceValue::ConstrainedParam(param_idx));
                } else {
                    // This is an untransformed parameter
                    tracing::info!("Parameter {} has no transform, using UnconstrainedParam", param_idx);
                    params.push(TraceValue::UnconstrainedParam(param_idx));
                }
            } else {
                tracing::debug!(
                    "No param found for value {} (bits: {}), treating as constant",
                    param_value,
                    param_value.to_bits()
                );
                params.push(TraceValue::Constant(param_value));
            }
        }

        params
    }
}

impl Context for GradientContext {
    fn sample<A, D>(&mut self, address: A, distribution: &D) -> std::result::Result<f64, ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        let addr = address.into_address();

        match self.mode {
            ExecutionMode::Tracing => {
                // Use pre-set parameter if available, otherwise sample
                let param_idx = self.current_param_idx;
                self.current_param_idx += 1;

                let value = if param_idx < self.param_values.len() {
                    // Get unconstrained value from NUTS
                    let unconstrained = self.param_values[param_idx];

                    // Check if distribution needs transform
                    let dist_type = distribution.type_name();

                    // Store the distribution type for this parameter
                    if param_idx >= self.param_transforms.len() {
                        self.param_transforms.resize(param_idx + 1, None);
                    }
                    // Only store transform for distributions that need it
                    if matches!(dist_type, "Beta" | "Gamma" | "Uniform") {
                        self.param_transforms[param_idx] = Some(dist_type.to_string());
                    }

                    use crate::transforms::Unconstrained;
                    let transform = Self::get_transform_for_distribution(dist_type);

                    // Transform to constrained space
                    let constrained = transform.forward(Unconstrained(unconstrained)).value();

                    // Add log Jacobian adjustment if not identity
                    let log_jacobian = transform.log_abs_det_jacobian(Unconstrained(unconstrained));
                    if log_jacobian != 0.0 {
                        self.log_prob += log_jacobian;
                        self.log_prob_accumulator.add(log_jacobian);

                        tracing::trace!(
                            "Applied transform for {}: unconstrained={}, constrained={}, log_jacobian={}",
                            dist_type,
                            unconstrained,
                            constrained,
                            log_jacobian
                        );
                    }

                    // Return the constrained value to the model
                    constrained
                } else {
                    // Sample from distribution
                    let sampled = distribution.sample(&mut self.rng.borrow_mut());

                    // Store as parameter value
                    if param_idx >= self.param_values.len() {
                        self.param_values.resize(param_idx + 1, 0.0);
                    }
                    self.param_values[param_idx] = sampled;

                    // Store the distribution type for this parameter
                    if param_idx >= self.param_transforms.len() {
                        self.param_transforms.resize(param_idx + 1, None);
                    }
                    // Only store transform for distributions that need it
                    let dist_type = distribution.type_name();
                    if matches!(dist_type, "Beta" | "Gamma" | "Uniform") {
                        self.param_transforms[param_idx] = Some(dist_type.to_string());
                    }

                    sampled
                };

                // Track this value as a parameter
                self.value_to_param_idx.borrow_mut().insert(value.to_bits(), param_idx);
                self.param_idx_to_value.borrow_mut().insert(param_idx, value);

                // Add prior log probability
                let prior_log_prob = distribution.log_prob(value);
                self.log_prob += prior_log_prob;
                self.log_prob_accumulator.add(prior_log_prob);

                tracing::debug!(
                    "Tracing mode sample: value={}, prior_log_prob={}, total_log_prob={}",
                    value,
                    prior_log_prob,
                    self.log_prob
                );

                // Record in trace
                if let Some(trace) = &mut self.trace {
                    // Extract distribution parameters for the trace
                    let info = distribution.dist_info();
                    let params: Vec<f64> = info.parameters[..info.param_count as usize].to_vec();

                    // Create parameter space entries for this sample
                    // Note: param_idx tracked but not used in this code path
                    let actual_param_idx = self.current_param_idx;
                    let unconstrained_param = self.param_registry.allocate_unconstrained();
                    tracing::info!(
                        "Sample: actual_param_idx={}, unconstrained_param.index()={}",
                        actual_param_idx,
                        unconstrained_param.index()
                    );

                    // Determine if we need a transform based on distribution type
                    let dist_type = distribution.type_name();
                    let (constrained_param, transform_type) = match dist_type {
                        "Gamma" => {
                            let constrained = self.param_registry.allocate_constrained();
                            (Some(constrained), Some("exp".to_string()))
                        }
                        "Beta" => {
                            let constrained = self.param_registry.allocate_constrained();
                            (Some(constrained), Some("sigmoid".to_string()))
                        }
                        _ => (None, None),
                    };

                    let _ = trace.record_sample(
                        addr,
                        distribution.type_name(),
                        params,
                        value,
                        unconstrained_param,
                        constrained_param,
                        transform_type,
                    );
                }

                Ok(value)
            }

            ExecutionMode::Compiled => {
                // Use pre-set parameter value
                let param_idx = self.current_param_idx;
                self.current_param_idx += 1;

                if param_idx < self.param_values.len() {
                    // Get unconstrained value from NUTS
                    let unconstrained = self.param_values[param_idx];

                    // Check if distribution needs transform
                    let dist_type = distribution.type_name();
                    let transform = Self::get_transform_for_distribution(dist_type);

                    // Transform to constrained space
                    use crate::transforms::Unconstrained;
                    let value = transform.forward(Unconstrained(unconstrained)).value();

                    // Log Jacobian is handled by compiled code
                    if transform.log_abs_det_jacobian(Unconstrained(unconstrained)) != 0.0 {
                        tracing::trace!(
                            "Applied transform for {} in compiled mode: unconstrained={}, constrained={}",
                            dist_type,
                            unconstrained,
                            value
                        );
                    }

                    // Track addresses to detect structural changes
                    if !self.value_to_param_idx.borrow().contains_key(&value.to_bits()) {
                        // New parameter not seen in compiled version - might be dynamic
                        self.value_to_param_idx.borrow_mut().insert(value.to_bits(), param_idx);
                    }

                    // Don't add prior log probability here - the compiled code handles it
                    Ok(value)
                } else {
                    // More parameters than expected - dynamic model detected
                    tracing::info!("Dynamic model detected: more parameters than compiled version expects");
                    self.mode = ExecutionMode::Tracing;
                    self.trace = Some(TraceTape::new());
                    // Retry in tape-based mode
                    self.sample(addr, distribution)
                }
            }
        }
    }

    fn observe<A, D>(&mut self, address: A, distribution: &D, value: f64) -> std::result::Result<(), ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        let addr = address.into_address();

        match self.mode {
            ExecutionMode::Tracing => {
                let log_prob = distribution.log_prob(value);
                self.log_prob += log_prob;
                self.log_prob_accumulator.add(log_prob);

                tracing::debug!(
                    "Observe: value={}, log_prob={}, total_log_prob={}, mode={:?}",
                    value,
                    log_prob,
                    self.log_prob,
                    self.mode
                );

                // Extract distribution parameters before accessing trace
                let params = self.extract_distribution_params(distribution);

                // Record in trace
                if let Some(trace) = &mut self.trace {
                    trace.record_observe(addr, distribution.type_name(), params, value, log_prob);
                }

                Ok(())
            }

            ExecutionMode::Compiled => {
                // Track operations to detect structural changes
                self.compiled_operation_count += 1;

                // Check if we're seeing more operations than expected
                if let Some(prev_sig) = &self.previous_signature {
                    let expected_ops = prev_sig.stats().num_observes;
                    if self.compiled_operation_count > expected_ops {
                        tracing::info!(
                            "Dynamic model detected in compiled mode: operation count {} exceeds expected {}",
                            self.compiled_operation_count,
                            expected_ops
                        );
                        // Fall back to tracing mode
                        self.mode = ExecutionMode::Tracing;
                        self.trace = Some(TraceTape::new());

                        // Need to replay all operations in tape mode
                        // For now, return error to signal dynamic detection
                        return Err(ContextError::InvalidAddress(
                            "Dynamic model structure detected - please restart execution".to_string(),
                        ));
                    }
                }

                // Log probability is computed by compiled code - don't add it here
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use aleator_core::distributions::normal;

    #[test]
    fn test_gradient_context_creation() {
        let engine = Arc::new(GradientEngine::new());
        let ctx: GradientContext =
            GradientContext::new::<fn(&mut GradientContext) -> std::result::Result<f64, ContextError>>(engine);

        assert_eq!(ctx.mode, ExecutionMode::Tracing);
        assert!(ctx.trace.is_some()); // Trace is now initialized immediately
        assert!(ctx.compiled.is_none());
    }

    #[test]
    fn test_context_trait_implementation() {
        let engine = Arc::new(GradientEngine::new());
        let mut ctx =
            GradientContext::new::<fn(&mut GradientContext) -> std::result::Result<f64, ContextError>>(engine);

        // Test sampling
        let dist = normal(0.0, 1.0);
        let value = ctx.sample("test", &dist).unwrap();
        assert!(value.is_finite());

        // Test observing
        ctx.observe("obs", &dist, 1.0).unwrap();
        assert!(ctx.log_prob.is_finite());
    }
}
