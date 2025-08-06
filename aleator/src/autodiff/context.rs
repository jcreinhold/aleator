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
use super::signature::StructuralSignature;

/// Execution mode for the gradient context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionMode {
    /// First execution - check cache or start tracing.
    Initial,

    /// Tracing operations for compilation.
    Tracing,

    /// Executing compiled gradient code.
    Compiled,

    /// Fallback for complex/dynamic programs.
    TapeBased,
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
}

impl GradientContext {
    /// Create a new gradient context for a specific program type.
    pub fn new<P: 'static>(engine: Arc<GradientEngine>) -> Self {
        Self {
            engine,
            program_type: TypeId::of::<P>(),
            mode: ExecutionMode::Initial,
            trace: None,
            compiled: None,
            param_values: Vec::new(),
            param_gradients: Vec::new(),
            log_prob: 0.0,
            rng: RefCell::new(fastrand::Rng::new()),
            current_param_idx: 0,
            value_to_param_idx: RefCell::new(FxHashMap::default()),
            param_idx_to_value: RefCell::new(FxHashMap::default()),
            previous_signature: None,
            compiled_operation_count: 0,
        }
    }

    /// Get the transform type needed for a distribution.
    ///
    /// This determines which transform to apply when NUTS provides
    /// unconstrained parameters but the distribution needs constrained values.
    fn get_transform_for_distribution(dist_type: &str) -> super::transforms::TransformType {
        use super::transforms::TransformType;
        match dist_type {
            "Gamma" => TransformType::Exp,    // exp: R → R+ (positive support)
            "Beta" => TransformType::Sigmoid, // sigmoid: R → (0,1) support
            _ => TransformType::Identity,     // No transform needed
        }
    }

    /// Set the parameter values for gradient computation.
    pub fn set_params(&mut self, params: &[f64]) {
        self.param_values.clear();
        self.param_values.extend_from_slice(params);
        self.param_gradients.resize(params.len(), 0.0);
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
        matches!(self.mode, ExecutionMode::TapeBased)
    }

    /// Reset the context for a new execution.
    pub fn reset(&mut self) {
        self.log_prob = 0.0;
        self.current_param_idx = 0;
        self.compiled_operation_count = 0;
        self.value_to_param_idx.borrow_mut().clear();
        self.param_idx_to_value.borrow_mut().clear();
        match self.mode {
            ExecutionMode::Tracing | ExecutionMode::TapeBased => {
                self.trace = Some(TraceTape::new());
            }
            ExecutionMode::Compiled => {
                // Reset parameter index for compiled mode
                self.current_param_idx = 0;
                self.compiled_operation_count = 0;
            }
            ExecutionMode::Initial => {
                // Check if we have a compiled version
                if let Some(compiled) = self.engine.get_compiled_by_type_id(self.program_type) {
                    self.mode = ExecutionMode::Compiled;
                    self.compiled = Some(compiled);
                } else {
                    self.mode = ExecutionMode::Tracing;
                    self.trace = Some(TraceTape::new());
                }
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
                self.mode = ExecutionMode::TapeBased;
                self.trace = Some(trace); // Keep trace for tape-based execution
                return Ok(());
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
                    tracing::warn!("Compilation failed: {:?}", e);
                    self.mode = ExecutionMode::TapeBased;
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
        self.engine.compile_ir(ir)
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
                                TraceValue::Param(idx) => self.param_values.get(idx).copied().unwrap_or(0.0),
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 0.0,
                            };
                            let sigma_val = match params[1] {
                                TraceValue::Param(idx) => self.param_values.get(idx).copied().unwrap_or(1.0),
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
                            if let TraceValue::Param(mu_idx) = params[0] {
                                if let Some(g) = grad_out.get_mut(mu_idx) {
                                    tracing::debug!("Adding gradient for mu[{}]: {}", mu_idx, diff / sigma_sq);
                                    *g += log_prob_grad * diff / sigma_sq;
                                }
                            }

                            if let TraceValue::Param(sigma_idx) = params[1] {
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
                                TraceValue::Param(idx) => self.param_values.get(idx).copied().unwrap_or(1.0),
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 1.0,
                            };
                            let beta_val = match params[1] {
                                TraceValue::Param(idx) => self.param_values.get(idx).copied().unwrap_or(1.0),
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 1.0,
                            };

                            // For Gamma(alpha, beta), observed value x:
                            // d/dalpha log_prob = log(x) + log(beta) - digamma(alpha)
                            // d/dbeta log_prob = alpha / beta - x

                            let x = observed;

                            // Accumulate gradients for parameters only
                            if let TraceValue::Param(alpha_idx) = params[0] {
                                if let Some(g) = grad_out.get_mut(alpha_idx) {
                                    // Using approximation: digamma(alpha) ≈ log(alpha) - 1/(2*alpha)
                                    let digamma_approx = alpha_val.ln() - 0.5 / alpha_val;
                                    let dalpha = x.ln() + beta_val.ln() - digamma_approx;
                                    tracing::debug!("Adding gradient for alpha[{}]: {}", alpha_idx, dalpha);
                                    *g += log_prob_grad * dalpha;
                                }
                            }

                            if let TraceValue::Param(beta_idx) = params[1] {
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
                                TraceValue::Param(idx) => self.param_values.get(idx).copied().unwrap_or(1.0),
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 1.0,
                            };
                            let beta_val = match params[1] {
                                TraceValue::Param(idx) => self.param_values.get(idx).copied().unwrap_or(1.0),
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
                            if let TraceValue::Param(alpha_idx) = params[0] {
                                if let Some(g) = grad_out.get_mut(alpha_idx) {
                                    let dalpha = x.ln() - digamma_alpha + digamma_alpha_beta;
                                    tracing::debug!("Adding gradient for alpha[{}]: {}", alpha_idx, dalpha);
                                    *g += log_prob_grad * dalpha;
                                }
                            }

                            if let TraceValue::Param(beta_idx) = params[1] {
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
                                TraceValue::Param(idx) => self.param_values.get(idx).copied().unwrap_or(0.0),
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 0.0,
                            };
                            let max_val = match params[1] {
                                TraceValue::Param(idx) => self.param_values.get(idx).copied().unwrap_or(1.0),
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 1.0,
                            };

                            let x = *observed;

                            // Check if x is within bounds
                            if x >= min_val && x < max_val {
                                // d/dmin log_prob = 1/(max - min)
                                // d/dmax log_prob = -1/(max - min)
                                let width = max_val - min_val;

                                if let TraceValue::Param(min_idx) = params[0] {
                                    if let Some(g) = grad_out.get_mut(min_idx) {
                                        let dmin = 1.0 / width;
                                        tracing::debug!("Adding gradient for min[{}]: {}", min_idx, dmin);
                                        *g += log_prob_grad * dmin;
                                    }
                                }

                                if let TraceValue::Param(max_idx) = params[1] {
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
                            let p_val = match params[0] {
                                TraceValue::Param(idx) => self.param_values.get(idx).copied().unwrap_or(0.5),
                                TraceValue::Constant(c) => c,
                                TraceValue::Intermediate(_) => 0.5,
                            };

                            // For Bernoulli(p), observed value x (0 or 1):
                            // d/dp log_prob = x/p - (1-x)/(1-p)

                            let x = *observed;

                            if let TraceValue::Param(p_idx) = params[0] {
                                if let Some(g) = grad_out.get_mut(p_idx) {
                                    let dp = x / p_val - (1.0 - x) / (1.0 - p_val);
                                    tracing::debug!("Adding gradient for p[{}]: {}", p_idx, dp);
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

                                // Prior gradient for Gamma(alpha, beta):
                                // d/dx log_prob = (alpha - 1) / x - beta
                                let prior_grad = (alpha - 1.0) / sampled_value - beta;

                                if let Some(g) = grad_out.get_mut(param_idx) {
                                    tracing::debug!(
                                        "Adding Gamma prior gradient for param[{}]: {}",
                                        param_idx,
                                        prior_grad
                                    );
                                    *g += log_prob_grad * prior_grad;
                                }
                            }

                            "Beta" if params.len() >= 2 => {
                                let alpha = params[0];
                                let beta = params[1];

                                // Prior gradient for Beta(alpha, beta):
                                // d/dx log_prob = (alpha - 1) / x - (beta - 1) / (1 - x)
                                let prior_grad = (alpha - 1.0) / sampled_value - (beta - 1.0) / (1.0 - sampled_value);

                                if let Some(g) = grad_out.get_mut(param_idx) {
                                    tracing::debug!(
                                        "Adding Beta prior gradient for param[{}]: {}",
                                        param_idx,
                                        prior_grad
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
                params.push(TraceValue::Param(param_idx));
            } else {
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
            ExecutionMode::Initial => {
                self.reset();
                self.sample(addr, distribution)
            }

            ExecutionMode::Tracing => {
                // Use pre-set parameter if available, otherwise sample
                let param_idx = self.current_param_idx;
                self.current_param_idx += 1;

                let value = if param_idx < self.param_values.len() {
                    // Get unconstrained value from NUTS
                    let unconstrained = self.param_values[param_idx];

                    // Check if distribution needs transform
                    let dist_type = distribution.type_name();
                    let transform = Self::get_transform_for_distribution(dist_type);

                    #[allow(clippy::if_not_else)]
                    if !matches!(transform, super::transforms::TransformType::Identity) {
                        // Transform to constrained space
                        // IMPORTANT: This transforms the value so that the model sees constrained values
                        // while NUTS works in unconstrained space for better geometry
                        let constrained = transform.forward(unconstrained);

                        // Add log Jacobian adjustment for change of variables
                        let log_jacobian = transform.log_abs_jacobian(constrained);
                        self.log_prob += log_jacobian;

                        tracing::trace!(
                            "Applied transform for {}: unconstrained={}, constrained={}, log_jacobian={}",
                            dist_type,
                            unconstrained,
                            constrained,
                            log_jacobian
                        );

                        // Record transform in trace if needed
                        if let Some(trace) = &mut self.trace {
                            trace.record_transform(param_idx, unconstrained, constrained, transform);
                        }

                        // Return the constrained value to the model
                        constrained
                    } else {
                        unconstrained
                    }
                } else {
                    // Sample from distribution
                    let sampled = distribution.sample(&mut self.rng.borrow_mut());

                    // Store as parameter value
                    if param_idx >= self.param_values.len() {
                        self.param_values.resize(param_idx + 1, 0.0);
                    }
                    self.param_values[param_idx] = sampled;
                    sampled
                };

                // Track this value as a parameter
                self.value_to_param_idx.borrow_mut().insert(value.to_bits(), param_idx);
                self.param_idx_to_value.borrow_mut().insert(param_idx, value);

                // Add prior log probability
                let prior_log_prob = distribution.log_prob(value);
                self.log_prob += prior_log_prob;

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

                    let _ = trace.record_sample(addr, distribution.type_name(), params, value);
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

                    #[allow(clippy::if_not_else)]
                    let value = if !matches!(transform, super::transforms::TransformType::Identity) {
                        // Transform to constrained space
                        let constrained = transform.forward(unconstrained);

                        // Log Jacobian is handled by compiled code
                        tracing::trace!(
                            "Applied transform for {} in compiled mode: unconstrained={}, constrained={}",
                            dist_type,
                            unconstrained,
                            constrained
                        );

                        constrained
                    } else {
                        unconstrained
                    };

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
                    self.mode = ExecutionMode::TapeBased;
                    self.trace = Some(TraceTape::new());
                    // Retry in tape-based mode
                    self.sample(addr, distribution)
                }
            }

            ExecutionMode::TapeBased => {
                // Similar to tracing but without compilation intent
                // Use pre-set parameter if available, otherwise sample
                let param_idx = self.current_param_idx;
                self.current_param_idx += 1;

                let value = if param_idx < self.param_values.len() {
                    // Get unconstrained value from NUTS
                    let unconstrained = self.param_values[param_idx];

                    // Check if distribution needs transform
                    let dist_type = distribution.type_name();
                    let transform = Self::get_transform_for_distribution(dist_type);

                    #[allow(clippy::if_not_else)]
                    if !matches!(transform, super::transforms::TransformType::Identity) {
                        // Transform to constrained space
                        let constrained = transform.forward(unconstrained);

                        // Add log Jacobian adjustment
                        let log_jacobian = transform.log_abs_jacobian(constrained);
                        self.log_prob += log_jacobian;

                        tracing::trace!(
                            "Applied transform for {} in tape mode: unconstrained={}, constrained={}, log_jacobian={}",
                            dist_type,
                            unconstrained,
                            constrained,
                            log_jacobian
                        );

                        // Record transform in trace if needed
                        if let Some(trace) = &mut self.trace {
                            trace.record_transform(param_idx, unconstrained, constrained, transform);
                        }

                        constrained
                    } else {
                        unconstrained
                    }
                } else {
                    // Sample from distribution
                    let sampled = distribution.sample(&mut self.rng.borrow_mut());

                    // Store as parameter value
                    if param_idx >= self.param_values.len() {
                        self.param_values.resize(param_idx + 1, 0.0);
                    }
                    self.param_values[param_idx] = sampled;
                    sampled
                };

                // Track this value as a parameter
                self.value_to_param_idx.borrow_mut().insert(value.to_bits(), param_idx);
                self.param_idx_to_value.borrow_mut().insert(param_idx, value);

                // Add prior log probability
                let prior_log_prob = distribution.log_prob(value);
                self.log_prob += prior_log_prob;

                // Record in trace
                if let Some(trace) = &mut self.trace {
                    // Extract distribution parameters for the trace
                    let info = distribution.dist_info();
                    let params: Vec<f64> = info.parameters[..info.param_count as usize].to_vec();

                    let _ = trace.record_sample(addr, distribution.type_name(), params, value);
                }

                Ok(value)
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
            ExecutionMode::Initial => {
                self.reset();
                self.observe(addr, distribution, value)
            }

            ExecutionMode::Tracing => {
                let log_prob = distribution.log_prob(value);
                self.log_prob += log_prob;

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
                        // Fall back to tape-based mode
                        self.mode = ExecutionMode::TapeBased;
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

            ExecutionMode::TapeBased => {
                let log_prob = distribution.log_prob(value);
                self.log_prob += log_prob;

                // Extract distribution parameters before accessing trace
                let params = self.extract_distribution_params(distribution);

                // Record in trace for tape-based gradient
                if let Some(trace) = &mut self.trace {
                    trace.record_observe(addr, distribution.type_name(), params, value, log_prob);
                }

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

        assert_eq!(ctx.mode, ExecutionMode::Initial);
        assert!(ctx.trace.is_none());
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
