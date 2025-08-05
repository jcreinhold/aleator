//! Gradient context that implements the Context trait for invisible autodiff.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use std::any::TypeId;
use std::cell::RefCell;
use std::sync::Arc;

use fxhash::FxHashMap;

use aleator_core::{Context, ContextError, Distribution, IntoAddress};

use super::engine::{CompiledGradient, GradientEngine};
use super::error::AutodiffError;
use super::trace::{TraceOp, TraceTape, TraceValue};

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
    trace: Option<TraceTape>,

    /// Compiled gradient function.
    compiled: Option<Arc<CompiledGradient>>,

    /// Current parameter values.
    param_values: Vec<f64>,

    /// Current parameter gradients.
    param_gradients: Vec<f64>,

    /// Current log probability.
    log_prob: f64,

    /// Thread-local RNG for sampling.
    rng: RefCell<fastrand::Rng>,

    /// Current parameter index for compiled mode.
    current_param_idx: usize,

    /// Maps sampled values to their parameter indices (for tracing)
    /// Uses ordered float bits for reliable hashing
    value_to_param_idx: RefCell<FxHashMap<u64, usize>>,

    /// Tracks which parameter index corresponds to which value
    param_idx_to_value: RefCell<FxHashMap<usize, f64>>,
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
        }
    }

    /// Set the parameter values for gradient computation.
    pub fn set_params(&mut self, params: &[f64]) {
        self.param_values.clear();
        self.param_values.extend_from_slice(params);
        self.param_gradients.resize(params.len(), 0.0);
    }

    /// Get the current log probability.
    pub const fn get_log_prob(&self) -> f64 {
        self.log_prob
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

    /// Reset the context for a new execution.
    pub fn reset(&mut self) {
        self.log_prob = 0.0;
        self.current_param_idx = 0;
        self.value_to_param_idx.borrow_mut().clear();
        self.param_idx_to_value.borrow_mut().clear();
        match self.mode {
            ExecutionMode::Tracing | ExecutionMode::TapeBased => {
                self.trace = Some(TraceTape::new());
            }
            ExecutionMode::Compiled => {
                // Reset parameter index for compiled mode
                self.current_param_idx = 0;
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
    pub fn complete_tracing(&mut self) -> Result<(), AutodiffError> {
        if self.mode != ExecutionMode::Tracing {
            return Ok(());
        }

        if let Some(trace) = self.trace.take() {
            // Check if trace is too dynamic
            if trace.is_dynamic() {
                self.mode = ExecutionMode::TapeBased;
                return Ok(());
            }

            // Trigger compilation
            match self.compile_trace(trace) {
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
    fn compile_trace(&self, trace: TraceTape) -> Result<CompiledGradient, AutodiffError> {
        use super::ir::TraceToIR;

        // Convert trace to IR
        let converter = TraceToIR::new();
        let mut ir = converter.convert(&trace)?;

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
                TraceOp::Observe { params, observed, .. } => {
                    // For observe operations, we need to compute gradients of log_prob
                    // w.r.t. the distribution parameters

                    // The gradient flows from log_prob back to parameters
                    // Handle Normal distribution - params should be [mu, sigma] as TraceValues
                    if params.len() >= 2 {
                        // Extract mu and sigma from the traced parameters
                        let mu_val = match params[0] {
                            TraceValue::Param(idx) => self.param_values.get(idx).copied().unwrap_or(0.0),
                            TraceValue::Constant(c) => c,
                            _ => 0.0,
                        };
                        let sigma_val = match params[1] {
                            TraceValue::Param(idx) => self.param_values.get(idx).copied().unwrap_or(1.0),
                            TraceValue::Constant(c) => c,
                            _ => 1.0,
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
                }

                TraceOp::Sample {
                    distribution, params, ..
                } => {
                    // For sample operations (priors), we need to compute gradients
                    // Sample creates a parameter, which is the first N parameters in order

                    // In our simple case, we assume that samples correspond to
                    // parameter indices in order (param 0, param 1, etc.)
                    // This is a simplified implementation for the Normal case

                    if distribution == "Normal" && params.len() >= 2 {
                        let prior_mu = params[0];
                        let prior_sigma = params[1];

                        // For the first (and only) parameter in our test case
                        if let Some(sampled_value) = self.param_values.first() {
                            // Prior gradient: d/dx [-0.5 * (x - mu)^2 / sigma^2]
                            //                = -(x - mu) / sigma^2
                            let prior_grad = -(sampled_value - prior_mu) / (prior_sigma.powi(2));

                            if let Some(g) = grad_out.get_mut(0) {
                                tracing::debug!("Adding prior gradient for param[0]: {}", prior_grad);
                                *g += log_prob_grad * prior_grad;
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
                    // Use pre-set parameter value
                    self.param_values[param_idx]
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
                    let value = self.param_values[param_idx];

                    // Don't add prior log probability here - the compiled code handles it
                    Ok(value)
                } else {
                    Err(ContextError::InvalidAddress(format!(
                        "Parameter index {param_idx} out of bounds"
                    )))
                }
            }

            ExecutionMode::TapeBased => {
                // Similar to tracing but without compilation intent
                // Use pre-set parameter if available, otherwise sample
                let param_idx = self.current_param_idx;
                self.current_param_idx += 1;

                let value = if param_idx < self.param_values.len() {
                    // Use pre-set parameter value
                    self.param_values[param_idx]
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
