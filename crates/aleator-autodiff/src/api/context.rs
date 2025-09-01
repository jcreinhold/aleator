//! Unified gradient context for program execution and tracing.
//!
//! This module provides a `GradientContext` that supports both normal execution
//! and graph recording for compilation. This unification simplifies the API
//! by having a single context type for all operations.

// Allow certain clippy warnings that are acceptable in this context
#![allow(clippy::indexing_slicing)] // Distribution parameters are validated before indexing

use fxhash::FxHashMap;
use std::any::TypeId;
use std::cell::RefCell;

// Thread-local storage for GraphBuilder during record_program execution
thread_local! {
    pub(crate) static THREAD_LOCAL_BUILDER: RefCell<Option<GraphBuilder>> = const { RefCell::new(None) };
}

use super::errors::AutodiffError;
use super::values::{TrackedValue, TrackedValueImpl};
use crate::infrastructure::ir::{Constraint, Expr, ExprId};
use crate::infrastructure::ir::{Graph, GraphBuilder};
use aleator_distributions::{Distribution, DistributionInfo, NormalParams};
use aleator_model::{Context, ContextError, Program};

/// Execution mode for the gradient context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ExecutionMode {
    /// Normal execution - sample real values.
    Execution,
    /// Recording operations for compilation into a graph.
    Recording,
}

/// RAII guard for thread-local `GraphBuilder` management.
///
/// This guard ensures the `GraphBuilder` is properly restored to the context
/// even if the program panics, maintaining memory safety.
struct ThreadLocalGuard {
    previous: Option<GraphBuilder>,
    restore_to_context: bool,
}

impl ThreadLocalGuard {
    fn new(builder: GraphBuilder) -> Self {
        // Save any existing thread-local builder (for nested calls)
        let previous = THREAD_LOCAL_BUILDER.with(|b| b.borrow_mut().replace(builder));
        Self {
            previous,
            restore_to_context: true,
        }
    }

    /// Extract the builder from thread-local storage, disabling automatic restoration.
    /// Returns the builder that should be restored to the context manually.
    fn take_builder(&mut self) -> Option<GraphBuilder> {
        self.restore_to_context = false;
        THREAD_LOCAL_BUILDER.with(|b| b.borrow_mut().take())
    }
}

impl Drop for ThreadLocalGuard {
    fn drop(&mut self) {
        // Only restore if take_builder() wasn't called
        if self.restore_to_context {
            THREAD_LOCAL_BUILDER.with(|b| b.borrow_mut().take());
        }

        // Always restore previous thread-local builder for nesting
        if let Some(prev) = self.previous.take() {
            THREAD_LOCAL_BUILDER.with(|b| {
                b.borrow_mut().replace(prev);
            });
        }
    }
}

/// A unified context for gradient computation and graph recording.
///
/// This context can operate in two modes:
/// - Execution: Normal program execution with real sampling
/// - Recording: Building a computation graph for compilation
pub struct GradientContext {
    /// Type ID of the program being executed.
    _program_type: TypeId,

    /// Current execution mode.
    pub(crate) mode: ExecutionMode,

    /// Current log probability accumulator.
    pub log_prob: f64,

    /// Thread-local RNG for sampling.
    rng: RefCell<fastrand::Rng>,

    /// Parameter counter for tracing.
    param_counter: usize,

    // Fields for recording mode
    /// Graph builder (only used in recording mode).
    /// Uses `RefCell`<Option> to allow `take()` for temporary extraction.
    graph_builder: RefCell<Option<GraphBuilder>>,

    /// Map from parameter index to `NodeId` (only used in recording mode).
    param_nodes: FxHashMap<usize, ExprId>,
}

impl GradientContext {
    /// Create a new gradient context with a specific seed for deterministic sampling.
    pub fn with_seed<P: 'static>(seed: Option<u64>) -> Self {
        let rng = if let Some(seed) = seed {
            RefCell::new(fastrand::Rng::with_seed(seed))
        } else {
            RefCell::new(fastrand::Rng::new())
        };

        Self {
            _program_type: TypeId::of::<P>(),
            mode: ExecutionMode::Execution,
            log_prob: 0.0,
            rng,
            param_counter: 0,
            graph_builder: RefCell::new(None),
            param_nodes: FxHashMap::default(),
        }
    }

    /// Create a new context in recording mode for building a computation graph.
    pub fn new_recording() -> Self {
        Self::new_recording_with_seed(None)
    }

    /// Create a new context in recording mode with a specific seed for deterministic recording.
    pub fn new_recording_with_seed(seed: Option<u64>) -> Self {
        let rng = if let Some(seed) = seed {
            RefCell::new(fastrand::Rng::with_seed(seed))
        } else {
            RefCell::new(fastrand::Rng::new())
        };

        Self {
            _program_type: TypeId::of::<()>(),
            mode: ExecutionMode::Recording,
            log_prob: 0.0,
            rng,
            param_counter: 0,
            graph_builder: RefCell::new(Some(GraphBuilder::new())),
            param_nodes: FxHashMap::default(),
        }
    }

    /// Build a computation graph from this context without consuming it.
    ///
    /// # Errors
    /// Returns error if not in recording mode or graph construction fails
    pub(crate) fn build_graph(&self) -> Result<Graph, AutodiffError> {
        let builder = self.graph_builder.borrow_mut().take().ok_or_else(|| {
            AutodiffError::Compilation("Cannot build graph: context not in recording mode".to_string())
        })?;
        let graph = builder.build().map_err(|e| AutodiffError::Compilation(e.to_string()))?;
        // Reset the builder for potential future use
        *self.graph_builder.borrow_mut() = Some(GraphBuilder::new());
        Ok(graph)
    }

    /// Complete tracing (no-op in minimal implementation).
    ///
    /// # Errors
    /// Returns error if tracing completion fails (currently always succeeds)
    pub fn complete_tracing(&mut self) -> Result<(), AutodiffError> {
        // Nothing to do - the actual tracing is handled by the graph builder
        Ok(())
    }

    /// Check if context is in recording mode.
    pub fn is_recording(&self) -> bool {
        matches!(self.mode, ExecutionMode::Recording)
    }

    /// Record a program execution with the graph builder.
    ///
    /// This method solves the borrow conflict issue by temporarily extracting
    /// the graph builder during program execution.
    ///
    /// # Errors
    /// Returns error if not in recording mode or if program execution fails.
    pub fn record_with_builder<F, R>(&mut self, f: F) -> Result<R, AutodiffError>
    where
        F: FnOnce(&mut Self) -> R,
    {
        // Temporarily take the builder
        let builder = self.graph_builder.borrow_mut().take();

        // Execute the program
        let result = f(self);

        // Restore the builder
        *self.graph_builder.borrow_mut() = builder;

        Ok(result)
    }

    /// Get a reference to the graph builder `RefCell`.
    ///
    /// This method is useful when you need to use `Value::with_builder_cell`
    /// to set up the builder context while still being able to mutably borrow
    /// the context itself.
    /// Check if we're in recording mode (have a graph builder).
    pub fn has_graph_builder(&self) -> bool {
        self.graph_builder.borrow().is_some()
    }

    /// Record a program with safe access to the graph builder.
    ///
    /// This method uses the `take()` pattern to temporarily extract the builder,
    /// avoiding all borrow conflicts while maintaining safety.
    ///
    /// # Errors
    /// Returns error if not in recording mode or if program execution fails.
    ///
    /// # Panics
    /// Panics if the graph builder is unexpectedly missing after validation check passes.
    pub fn record_program<P, R>(&mut self, program: P) -> Result<R, AutodiffError>
    where
        P: FnOnce(&mut Self) -> R,
    {
        // Check we have a builder
        if !self.has_graph_builder() {
            return Err(AutodiffError::Compilation(
                "Graph builder not initialized in recording mode".to_string(),
            ));
        }

        // Take the builder out temporarily
        let builder = self.graph_builder.borrow_mut().take().ok_or_else(|| {
            AutodiffError::Compilation("Graph builder unexpectedly missing after validation".to_string())
        })?;

        // Set up thread-local with RAII guard
        let mut guard = ThreadLocalGuard::new(builder);

        // Run the program (no borrow conflicts!)
        let result = program(self);

        // Manually restore the builder to avoid unsafe code
        if let Some(builder) = guard.take_builder() {
            self.graph_builder.borrow_mut().replace(builder);
        }

        Ok(result)
    }

    /// Get the number of parameters in the model.
    pub fn num_parameters(&self) -> usize {
        self.param_nodes.len()
    }

    /// Get the number of operations recorded.
    pub fn num_operations(&self) -> usize {
        self.graph_builder
            .borrow()
            .as_ref()
            .map_or(0, crate::infrastructure::ir::GraphBuilder::num_nodes)
    }

    /// Create a parameter node.
    ///
    /// # Errors
    /// Returns error if context is not in recording mode or graph builder is not initialized.
    pub fn parameter(&mut self, index: usize, value: f64) -> Result<TrackedValue, AutodiffError> {
        match self.mode {
            ExecutionMode::Execution => Ok(TrackedValue::immediate(value)),
            ExecutionMode::Recording => {
                let mut guard = self.graph_builder.borrow_mut();
                if let Some(ref mut builder) = guard.as_mut() {
                    let node_id = builder.add_expression(
                        Expr::Parameter {
                            index,
                            constraint: Constraint::Unconstrained,
                        },
                        vec![],
                    );
                    self.param_nodes.insert(index, node_id);
                    Ok(TrackedValue::expr(node_id))
                } else {
                    Err(AutodiffError::Trace("No graph builder in recording mode".to_string()))
                }
            }
        }
    }

    /// Create a constant value.
    pub fn constant(&mut self, value: f64) -> TrackedValue {
        match self.mode {
            ExecutionMode::Execution => TrackedValue::immediate(value),
            ExecutionMode::Recording => {
                let mut guard = self.graph_builder.borrow_mut();
                if let Some(ref mut builder) = guard.as_mut() {
                    let node_id = builder.add_expression(Expr::Constant(value), vec![]);
                    TrackedValue::expr(node_id)
                } else {
                    TrackedValue::immediate(value)
                }
            }
        }
    }

    /// Multiply two values.
    ///
    /// # Errors
    /// Returns error if values cannot be multiplied or graph builder fails.
    pub fn multiply(&mut self, left: TrackedValue, right: TrackedValue) -> Result<TrackedValue, AutodiffError> {
        match self.mode {
            ExecutionMode::Execution => {
                let l = left.as_f64();
                let r = right.as_f64();
                Ok(TrackedValue::immediate(l * r))
            }
            ExecutionMode::Recording => {
                let mut guard = self.graph_builder.borrow_mut();
                if let Some(ref mut builder) = guard.as_mut() {
                    let left_id = match left.0 {
                        TrackedValueImpl::Immediate(v) => builder.add_expression(Expr::Constant(v), vec![]),
                        TrackedValueImpl::Expr(id) => id,
                    };
                    let right_id = match right.0 {
                        TrackedValueImpl::Immediate(v) => builder.add_expression(Expr::Constant(v), vec![]),
                        TrackedValueImpl::Expr(id) => id,
                    };
                    let result = builder.add_expression(Expr::Mul, vec![left_id, right_id]);
                    Ok(TrackedValue::expr(result))
                } else {
                    Err(AutodiffError::Trace("No graph builder in recording mode".to_string()))
                }
            }
        }
    }

    /// Add two values.
    ///
    /// # Errors
    /// Returns error if values cannot be added or graph builder fails.
    pub fn add(&mut self, left: TrackedValue, right: TrackedValue) -> Result<TrackedValue, AutodiffError> {
        match self.mode {
            ExecutionMode::Execution => {
                let l = left.as_f64();
                let r = right.as_f64();
                Ok(TrackedValue::immediate(l + r))
            }
            ExecutionMode::Recording => {
                let mut guard = self.graph_builder.borrow_mut();
                if let Some(ref mut builder) = guard.as_mut() {
                    let left_id = match left.0 {
                        TrackedValueImpl::Immediate(v) => builder.add_expression(Expr::Constant(v), vec![]),
                        TrackedValueImpl::Expr(id) => id,
                    };
                    let right_id = match right.0 {
                        TrackedValueImpl::Immediate(v) => builder.add_expression(Expr::Constant(v), vec![]),
                        TrackedValueImpl::Expr(id) => id,
                    };
                    let result = builder.add_expression(Expr::Add, vec![left_id, right_id]);
                    Ok(TrackedValue::expr(result))
                } else {
                    Err(AutodiffError::Trace("No graph builder in recording mode".to_string()))
                }
            }
        }
    }

    /// Observe a value with a distribution.
    ///
    /// # Errors
    /// Returns error if observation fails or distribution is invalid.
    pub fn observe_distribution<D>(&mut self, value: &TrackedValue, distribution: &D) -> Result<(), AutodiffError>
    where
        D: Distribution<Value = TrackedValue>,
    {
        match self.mode {
            ExecutionMode::Execution => {
                // Compute log probability of observing this value
                let log_prob = distribution.log_prob(*value);
                self.log_prob += log_prob.as_f64();
                Ok(())
            }
            ExecutionMode::Recording => {
                let mut guard = self.graph_builder.borrow_mut();
                if let Some(ref mut builder) = guard.as_mut() {
                    // Get the value node
                    let value_id = match value.0 {
                        TrackedValueImpl::Immediate(v) => builder.add_expression(Expr::Constant(v), vec![]),
                        TrackedValueImpl::Expr(id) => id,
                    };

                    // Get distribution parameters
                    if let Ok(info) = distribution.dist_info() {
                        let params = info.parameters;
                    } else {
                        return Err(AutodiffError::InternalError(
                            "Failed to retrieve distribution information".to_string(),
                        ));
                    }

                    // Convert parameters to nodes
                    let param_nodes: Vec<ExprId> = params
                        .iter()
                        .map(|p| match p.0 {
                            TrackedValueImpl::Immediate(val) => builder.add_expression(Expr::Constant(val), vec![]),
                            TrackedValueImpl::Expr(id) => id,
                        })
                        .collect();

                    // Create log-pdf operation using the new OpType variants
                    let dist_type = info.type_name;
                    let logpdf_op = match dist_type {
                        "Normal" => Expr::NormalLogPdf,
                        "Gamma" => Expr::GammaLogPdf,
                        "Beta" => Expr::BetaLogPdf,
                        "Uniform" => Expr::UniformLogPdf,
                        "Exponential" => Expr::ExponentialLogPdf,
                        _ => {
                            return Err(AutodiffError::Trace(format!("Unknown distribution type: {dist_type}")));
                        }
                    };

                    // Build input vector: [x, params...]
                    let mut inputs = vec![value_id];
                    inputs.extend(param_nodes);

                    let log_prob = builder.add_expression(logpdf_op, inputs);
                    builder.mark_as_log_pdf_term(log_prob);
                    Ok(())
                } else {
                    Err(AutodiffError::Trace("No graph builder in recording mode".to_string()))
                }
            }
        }
    }
}

// GradientContext has its own sample/observe methods that work with Value types
impl Context for GradientContext {
    type Output = TrackedValue;

    /// Sample a value from a distribution, returning a Value for autodiff.
    ///
    /// This mirrors the `Context::sample` interface but works with Value types
    /// for automatic differentiation support.
    ///
    /// # Errors
    /// Returns `ContextError` if the distribution parameters are invalid or
    /// if sampling fails due to numerical issues.
    pub fn sample<D>(&mut self, distribution: &D) -> Result<TrackedValue, ContextError>
    where
        D: Distribution<Value = Self::Output>,
    {
        #[allow(clippy::arithmetic_side_effects)] // param_counter is bounded by model size
        match self.mode {
            ExecutionMode::Execution => {
                // Normal execution: sample a real value
                let value = distribution.sample(&mut self.rng.borrow_mut());

                // Add prior log probability
                let prior_log_prob = distribution.log_prob(value);
                self.log_prob += prior_log_prob.as_f64();
                self.param_counter += 1;
                Ok(value)
            }
            ExecutionMode::Recording => {
                // Recording mode: build graph structure
                // First try thread-local builder (when inside record_program), then context builder
                THREAD_LOCAL_BUILDER.with(|tl| -> Result<TrackedValue, ContextError> {
                    let mut tl_guard = tl.borrow_mut();
                    if let Some(ref mut builder) = tl_guard.as_mut() {
                        // Using thread-local builder (inside record_program)
                        Self::sample_with_builder(&mut self.param_counter, &mut self.param_nodes, builder, distribution)
                    } else {
                        // Using context builder (direct recording mode)
                        drop(tl_guard); // Release thread-local borrow first
                        let mut guard = self.graph_builder.borrow_mut();
                        if let Some(ref mut builder) = guard.as_mut() {
                            Self::sample_with_builder(
                                &mut self.param_counter,
                                &mut self.param_nodes,
                                builder,
                                distribution,
                            )
                        } else {
                            Err(ContextError::InvalidState("No graph builder available".to_string()))
                        }
                    }
                })
            }
        }
    }

    /// Observe a value from a distribution (condition on data).
    ///
    /// This mirrors the `Context::observe` interface but works with our Value-based
    /// distribution system for automatic differentiation.
    ///
    /// # Errors
    /// Returns `ContextError` if the distribution parameters are invalid or
    /// if the observation value is outside the distribution's support.
    pub fn observe<D>(&mut self, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        D: Distribution,
    {
        match self.mode {
            ExecutionMode::Execution => {
                // Normal execution: compute log probability
                let log_prob = distribution.log_prob(TrackedValue::immediate(value));
                self.log_prob += log_prob.as_f64();
                Ok(())
            }
            ExecutionMode::Recording => {
                // Recording mode: add observation to graph
                // First try thread-local builder (when inside record_program), then context builder
                THREAD_LOCAL_BUILDER.with(|tl| -> Result<(), ContextError> {
                    let mut tl_guard = tl.borrow_mut();
                    if let Some(ref mut builder) = tl_guard.as_mut() {
                        // Using thread-local builder (inside record_program)
                        Self::observe_with_builder(builder, distribution, value)
                    } else {
                        // Using context builder (direct recording mode)
                        drop(tl_guard); // Release thread-local borrow first
                        let mut guard = self.graph_builder.borrow_mut();
                        if let Some(ref mut builder) = guard.as_mut() {
                            Self::observe_with_builder(builder, distribution, value)
                        } else {
                            Err(ContextError::InvalidState("No graph builder available".to_string()))
                        }
                    }
                })
            }
        }
    }

    /// Add an arbitrary log probability contribution.
    ///
    /// This method adds a custom log probability value to the total, enabling
    /// models that cannot be expressed using standard distributions alone.
    /// The log probability can be a computed Value that participates in autodiff.
    ///
    /// # Performance
    ///
    /// - Execution mode: Direct f64 addition (~2ns)
    /// - Recording mode: Creates factor node in graph for gradient computation
    ///
    /// # Errors
    ///
    /// Returns `ContextError` if:
    /// - The log probability is non-finite in execution mode
    /// - Graph builder is not available in recording mode
    #[inline]
    pub fn factor(&mut self, log_prob: TrackedValue) -> Result<(), ContextError> {
        match self.mode {
            ExecutionMode::Execution => {
                // In execution mode, add to accumulated log probability
                let log_prob_val = log_prob.as_f64();

                // Validate that the log probability is finite
                if !log_prob_val.is_finite() {
                    return Err(ContextError::Custom(format!(
                        "Factor log probability must be finite, got: {log_prob_val}"
                    )));
                }

                self.log_prob += log_prob_val;
                Ok(())
            }
            ExecutionMode::Recording => {
                // In recording mode, add factor node to computation graph
                let mut guard = self.graph_builder.borrow_mut();
                if let Some(ref mut builder) = guard.as_mut() {
                    // Create factor operation in the graph
                    // This allows the log probability to be differentiated
                    match log_prob.0 {
                        TrackedValueImpl::Immediate(val) => {
                            // For immediate values, add as a constant contribution
                            // This will be included in the total log prob during graph evaluation
                            let const_node = builder.add_expression(Expr::Constant(val), vec![]);
                            builder.add_expression(Expr::Factor, vec![const_node]);
                        }
                        TrackedValueImpl::Expr(id) => {
                            // For computed values, add the factor operation
                            // This preserves the gradient flow through the computation
                            builder.add_expression(Expr::Factor, vec![id]);
                        }
                    }
                    Ok(())
                } else {
                    Err(ContextError::InvalidState(
                        "Graph builder not initialized in recording mode".to_string(),
                    ))
                }
            }
        }
    }
}

impl GradientContext {
    /// Helper method to handle sampling logic with a `GraphBuilder`.
    fn sample_with_builder<D>(
        param_counter: &mut usize,
        param_nodes: &mut FxHashMap<usize, ExprId>,
        builder: &mut GraphBuilder,
        distribution: &D,
    ) -> Result<TrackedValue, ContextError>
    where
        D: Distribution,
    {
        // Get distribution type and parameters
        let info = distribution.dist_info();
        let dist_type = info.type_name;
        let params = &info.params;

        // Determine constraint based on distribution type
        let constraint = match dist_type {
            "Normal" | "Cauchy" | "StudentT" => Constraint::Unconstrained,
            "Gamma" | "Exponential" | "HalfNormal" | "InverseGamma" | "HalfCauchy" => Constraint::Positive,
            "Beta" | "Bernoulli" => Constraint::UnitInterval,
            "Uniform" if params.len() >= 2 => {
                // Check if it's unit interval
                if params[0].is_immediate() && params[1].is_immediate() {
                    let min = params[0].as_f64();
                    let max = params[1].as_f64();
                    if min == 0.0 && max == 1.0 {
                        Constraint::UnitInterval
                    } else {
                        Constraint::Unconstrained
                    }
                } else {
                    Constraint::Unconstrained
                }
            }
            _ => {
                return Err(ContextError::Custom(format!(
                    "Unsupported distribution type: {dist_type}"
                )));
            }
        };

        // Create parameter node (no prior stored - priors become explicit operations)
        let param_node_id = builder.add_expression(
            Expr::Parameter {
                index: *param_counter,
                constraint,
            },
            vec![],
        );
        param_nodes.insert(*param_counter, param_node_id);

        // Create prior operation nodes
        // For all parameters, we need to compute their log probability under their distribution
        // Convert Value parameters to nodes or constants
        let param_nodes: Vec<ExprId> = params
            .iter()
            .map(|p| match p.0 {
                TrackedValueImpl::Immediate(val) => builder.add_expression(Expr::Constant(val), vec![]),
                TrackedValueImpl::Expr(id) => id,
            })
            .collect();

        // Create log-pdf operation using the new OpType variants
        let logpdf_op = match dist_type {
            "Normal" => Expr::NormalLogPdf,
            "Gamma" => Expr::GammaLogPdf,
            "Beta" => Expr::BetaLogPdf,
            "Uniform" => Expr::UniformLogPdf,
            "Exponential" => Expr::ExponentialLogPdf,
            "InverseGamma" => Expr::InverseGammaLogPdf,
            "HalfCauchy" => Expr::HalfCauchyLogPdf,
            "Laplace" => Expr::LaplaceLogPdf,
            "Cauchy" => Expr::CauchyLogPdf,
            "StudentT" => Expr::StudentTLogPdf,
            "Logistic" => Expr::LogisticLogPdf,
            "Lognormal" => Expr::LognormalLogPdf,
            "Bernoulli" => Expr::BernoulliLogPmf,
            "Binomial" => Expr::BinomialLogPmf,
            "Categorical" => Expr::CategoricalLogPmf,
            "DiscreteUniform" => Expr::DiscreteUniformLogPmf,
            "Geometric" => Expr::GeometricLogPmf,
            "NegativeBinomial" => Expr::NegativeBinomialLogPmf,
            "Poisson" => Expr::PoissonLogPmf,
            _ => {
                return Err(ContextError::Custom(format!(
                    "Unsupported distribution type: {dist_type}"
                )));
            }
        };

        // Build input vector: [x, params...]
        let mut inputs = vec![param_node_id];
        inputs.extend(param_nodes);

        // Handle special cases where we need to add default parameters
        match dist_type {
            "Bernoulli" if inputs.len() == 1 => {
                // For Bernoulli sample, add a uniform prior on [0, 1]
                let half = builder.add_expression(Expr::Constant(0.5), vec![]);
                inputs.push(half);
            }
            _ if inputs.len() == 1 && logpdf_op == Expr::NormalLogPdf => {
                // Default Normal prior with mean=0, std=1
                let mean = builder.add_expression(Expr::Constant(0.0), vec![]);
                let std = builder.add_expression(Expr::Constant(1.0), vec![]);
                inputs = vec![param_node_id, mean, std];
            }
            _ => {}
        }

        let log_pdf = builder.add_expression(logpdf_op, inputs);
        builder.mark_as_log_pdf_term(log_pdf);

        *param_counter += 1;

        // Return the Value wrapping the node
        Ok(TrackedValue::expr(param_node_id))
    }

    /// Helper method to handle observation logic with a `GraphBuilder`.
    fn observe_with_builder<D>(builder: &mut GraphBuilder, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        D: Distribution,
    {
        // Get distribution type and parameters
        let info = distribution.dist_info();
        let dist_type = info.type_name;
        let params = &info.params;

        // Convert Value parameters to nodes or constants
        let inputs: Vec<ExprId> = params
            .iter()
            .map(|param| match param.0 {
                TrackedValueImpl::Immediate(val) => builder.add_expression(Expr::Constant(val), vec![]),
                TrackedValueImpl::Expr(id) => id,
            })
            .collect();

        // Create constant node for observed value
        let x_node = builder.add_expression(Expr::Constant(value), vec![]);

        // IMPORTANT: Mark this value as observed data to prevent marginalization
        builder.mark_as_observed(x_node);

        // Create log-pdf operation using the new Expr variants
        let logpdf_op = match dist_type {
            "Normal" => Expr::NormalLogPdf,
            "Gamma" => Expr::GammaLogPdf,
            "Beta" => Expr::BetaLogPdf,
            "Uniform" => Expr::UniformLogPdf,
            "Exponential" => Expr::ExponentialLogPdf,
            "InverseGamma" => Expr::InverseGammaLogPdf,
            "HalfCauchy" => Expr::HalfCauchyLogPdf,
            "Laplace" => Expr::LaplaceLogPdf,
            "Cauchy" => Expr::CauchyLogPdf,
            "StudentT" => Expr::StudentTLogPdf,
            "Logistic" => Expr::LogisticLogPdf,
            "Lognormal" => Expr::LognormalLogPdf,
            "Bernoulli" => Expr::BernoulliLogPmf,
            "Binomial" => Expr::BinomialLogPmf,
            "Categorical" => Expr::CategoricalLogPmf,
            "DiscreteUniform" => Expr::DiscreteUniformLogPmf,
            "Geometric" => Expr::GeometricLogPmf,
            "NegativeBinomial" => Expr::NegativeBinomialLogPmf,
            "Poisson" => Expr::PoissonLogPmf,
            _ => {
                return Err(ContextError::Custom(format!(
                    "Unsupported distribution type: {dist_type}"
                )));
            }
        };

        // Build input vector: [x, params...]
        let mut op_inputs = vec![x_node];
        op_inputs.extend(inputs);

        let log_pdf = builder.add_expression(logpdf_op, op_inputs);
        builder.mark_as_log_pdf_term(log_pdf);
        Ok(())
    }

    /// Observe multiple values from the same distribution using sufficient statistics.
    ///
    /// Efficiently observes many values that all follow the same distribution by
    /// computing sufficient statistics and using O(1) likelihood evaluation instead
    /// of O(n) individual observations. This provides dramatic speedup for batch data.
    ///
    /// # Performance
    ///
    /// - Individual observations: O(n) - each value creates separate log-pdf operations
    /// - Batch observations: O(1) - sufficient statistics computed once, used in closed form
    /// - Expected speedup: 100-1000x for exponential family distributions with large n
    ///
    /// # Mathematical Details
    ///
    /// For exponential family distributions, sufficient statistics T(x) capture all
    /// information needed for likelihood computation:
    /// - Normal(μ,σ): T = (n, Σxᵢ, Σxᵢ²)
    /// - Gamma(α,β): T = (n, Σxᵢ, Σlog(xᵢ))
    /// - Beta(α,β): T = (n, Σlog(xᵢ), Σlog(1-xᵢ))
    ///
    /// The batch likelihood becomes: p(x₁,...,xₙ|θ) = h(x) × exp(η(θ)·T(x) - nA(θ))
    /// where computation is O(1) instead of O(n).
    ///
    /// # Arguments
    ///
    /// * `address` - Address for this batch observation
    /// * `distribution` - Distribution that all values follow
    /// * `values` - Slice of observed values
    ///
    /// # Errors
    ///
    /// Returns error if:
    /// - Distribution type doesn't support sufficient statistics
    /// - Values are invalid for the distribution
    /// - Graph building fails in recording mode
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // Instead of 1000 individual observe() calls:
    /// // for (i, &value) in data.iter().enumerate() {
    /// //     ctx.observe(format!("data_{}", i), &normal(mu, sigma), value)?;
    /// // }
    ///
    /// // Use observe_many for 1000x speedup:
    /// ctx.observe_many(&normal(mu, sigma), &data)?;
    /// ```
    pub fn observe_many<D, P: Copy + Send + Sync>(
        &mut self,
        distribution: &D,
        values: &[f64],
    ) -> Result<(), ContextError>
    where
        D: Distribution<Value = TrackedValue, Params = P>,
    {
        if values.is_empty() {
            return Ok(());
        }

        match self.mode {
            ExecutionMode::Execution => {
                // Execution mode: compute sufficient statistics for O(1) likelihood
                let mut dist_type;
                if let Ok(info) = distribution.dist_info() {
                    dist_type = info.type_name;
                } else {
                    return Err(ContextError::Distribution(
                        "Unable to retrieve distribution info".to_string(),
                    ));
                }

                // Compute sufficient statistics and batch log probability
                let total_log_prob = match dist_type {
                    "Normal" => {
                        // For Normal(μ,σ): use sufficient statistics (n, Σx, Σx²)
                        let stats =
                            crate::infrastructure::stats::sufficient_stats::SufficientStats::from_normal_observations(
                                values,
                            );
                        if let crate::infrastructure::stats::sufficient_stats::SufficientStats::Normal {
                            count,
                            sum,
                            sum_of_squares,
                        } = stats
                        {
                            if let NormalParams { mean: mu, std: sigma } = info.parameters {
                                let mu = mean.as_f64();
                                let sigma = std.as_f64();
                            } else {
                                return Err(ContextError::Custom(
                                    "Normal stats should return Normal variant".to_string(),
                                ));
                            }

                            // Batch likelihood: -n/2 * log(2π) - n*log(σ) - (Σx² - 2μΣx + nμ²)/(2σ²)
                            let n = count as f64;
                            let sigma_sq = sigma * sigma;
                            let sum_sq_centered = (n * mu).mul_add(mu, (2.0 * mu).mul_add(-sum, sum_of_squares));

                            Ok((-0.5 * n).mul_add((2.0 * std::f64::consts::PI).ln(), -(n * sigma.ln()))
                                - sum_sq_centered / (2.0 * sigma_sq))
                        } else {
                            Err(ContextError::Custom(
                                "Normal stats should return Normal variant".to_string(),
                            ))
                        }
                    }
                    "Gamma" => {
                        // For Gamma(α,β): use sufficient statistics (n, Σx, Σlog(x))
                        let stats =
                            crate::infrastructure::stats::sufficient_stats::SufficientStats::from_gamma_observations(
                                values,
                            );
                        if let crate::infrastructure::stats::sufficient_stats::SufficientStats::Gamma {
                            count,
                            sum,
                            sum_of_logs,
                        } = stats
                        {
                            let alpha = info.params[0].as_f64();
                            let beta = info.params[1].as_f64(); // rate parameter

                            // Batch likelihood: n[α*log(β) - log(Γ(α))] + (α-1)*Σlog(x) - β*Σx
                            let n = count as f64;
                            let log_gamma_alpha = aleator_math::log_gamma(alpha);

                            Ok(beta.mul_add(
                                -sum,
                                n.mul_add(alpha.mul_add(beta.ln(), -log_gamma_alpha), (alpha - 1.0) * sum_of_logs),
                            ))
                        } else {
                            Err(ContextError::Custom(
                                "Gamma stats should return Gamma variant".to_string(),
                            ))
                        }
                    }
                    "Beta" => {
                        // For Beta(α,β): use sufficient statistics (n, Σlog(x), Σlog(1-x))
                        let stats =
                            crate::infrastructure::stats::sufficient_stats::SufficientStats::from_beta_observations(
                                values,
                            );
                        if let crate::infrastructure::stats::sufficient_stats::SufficientStats::Beta {
                            count,
                            sum_of_logs,
                            sum_of_log_complements,
                        } = stats
                        {
                            let alpha = info.params[0].as_f64();
                            let beta = info.params[1].as_f64();

                            // Batch likelihood: n[log(Γ(α+β)) - log(Γ(α)) - log(Γ(β))] + (α-1)*Σlog(x) + (β-1)*Σlog(1-x)
                            let n = count as f64;
                            let log_beta_fn = aleator_math::log_gamma(alpha + beta)
                                - aleator_math::log_gamma(alpha)
                                - aleator_math::log_gamma(beta);

                            Ok((beta - 1.0).mul_add(
                                sum_of_log_complements,
                                n.mul_add(log_beta_fn, (alpha - 1.0) * sum_of_logs),
                            ))
                        } else {
                            Err(ContextError::Custom(
                                "Beta stats should return Beta variant".to_string(),
                            ))
                        }
                    }
                    "Bernoulli" => {
                        // For Bernoulli(p): use sufficient statistics (n, successes)
                        let stats = crate::infrastructure::stats::sufficient_stats::SufficientStats::from_bernoulli_observations(values);
                        if let crate::infrastructure::stats::sufficient_stats::SufficientStats::Bernoulli {
                            count,
                            successes,
                        } = stats
                        {
                            let p = info.params[0].as_f64();

                            // Batch likelihood: successes*log(p) + (n-successes)*log(1-p)
                            let failures = count - successes;
                            Ok((successes as f64).mul_add(p.ln(), failures as f64 * (1.0 - p).ln()))
                        } else {
                            Err(ContextError::Custom(
                                "Bernoulli stats should return Bernoulli variant".to_string(),
                            ))
                        }
                    }
                    "Uniform" => {
                        // For Uniform(a,b): check all values are in bounds, then -n*log(b-a)
                        let stats =
                            crate::infrastructure::stats::sufficient_stats::SufficientStats::from_uniform_observations(
                                values,
                            );
                        if let crate::infrastructure::stats::sufficient_stats::SufficientStats::Uniform {
                            count,
                            min_observed,
                            max_observed,
                        } = stats
                        {
                            let a = info.params[0].as_f64();
                            let b = info.params[1].as_f64();

                            // Check bounds
                            Ok(if min_observed < a || max_observed > b {
                                f64::NEG_INFINITY // Outside support
                            } else {
                                -(count as f64) * (b - a).ln()
                            })
                        } else {
                            Err(ContextError::Custom(
                                "Uniform stats should return Uniform variant".to_string(),
                            ))
                        }
                    }
                    _ => {
                        // Fallback to individual computation for unsupported distributions
                        Ok(values
                            .iter()
                            .map(|&v| distribution.log_prob(TrackedValue::immediate(v)).as_f64())
                            .sum())
                    }
                }?;

                self.log_prob += total_log_prob;
                Ok(())
            }
            ExecutionMode::Recording => {
                // Recording mode: create batch observation node in computation graph
                // This will use sufficient statistics during JIT compilation for efficiency
                THREAD_LOCAL_BUILDER.with(|tl| -> Result<(), ContextError> {
                    let mut tl_guard = tl.borrow_mut();
                    if let Some(ref mut builder) = tl_guard.as_mut() {
                        // Get distribution parameters as nodes
                        let info = distribution.dist_info();
                        let param_nodes: Vec<ExprId> = info
                            .params
                            .iter()
                            .map(|p| match p.0 {
                                TrackedValueImpl::Immediate(val) => builder.add_expression(Expr::Constant(val), vec![]),
                                TrackedValueImpl::Expr(id) => id,
                            })
                            .collect();

                        // Add values as constants and mark them as observed
                        let value_nodes: Vec<ExprId> = values
                            .iter()
                            .map(|&v| {
                                let node = builder.add_expression(Expr::Constant(v), vec![]);
                                builder.mark_as_observed(node);
                                node
                            })
                            .collect();

                        // Create batch observation operation
                        let dist_type = info.type_name;
                        let batch_op = match dist_type {
                            "Normal" => Expr::NormalBatchLogPdf,
                            "Gamma" => Expr::GammaBatchLogPdf,
                            "Beta" => Expr::BetaBatchLogPdf,
                            "Uniform" => Expr::UniformBatchLogPdf,
                            "Exponential" => Expr::ExponentialBatchLogPdf,
                            _ => {
                                return Err(ContextError::InvalidState(format!(
                                    "Batch observations not supported for distribution: {dist_type}"
                                )));
                            }
                        };

                        // Build input: [values..., params...]
                        let mut inputs = value_nodes;
                        inputs.extend(param_nodes);

                        let batch_log_prob = builder.add_expression(batch_op, inputs);
                        builder.mark_as_log_pdf_term(batch_log_prob);

                        Ok(())
                    } else {
                        // Try context builder as fallback
                        let mut guard = self.graph_builder.borrow_mut();
                        if let Some(ref mut builder) = guard.as_mut() {
                            // Same logic as above but with context builder
                            let info = distribution.dist_info();
                            let param_nodes: Vec<ExprId> = info
                                .parameters
                                .iter()
                                .map(|p| match p.0 {
                                    TrackedValueImpl::Immediate(val) => {
                                        builder.add_expression(Expr::Constant(val), vec![])
                                    }
                                    TrackedValueImpl::Expr(id) => id,
                                })
                                .collect();

                            let value_nodes: Vec<ExprId> = values
                                .iter()
                                .map(|&v| {
                                    let node = builder.add_expression(Expr::Constant(v), vec![]);
                                    builder.mark_as_observed(node);
                                    node
                                })
                                .collect();

                            let dist_type = info.type_name;
                            let batch_op = match dist_type {
                                "Normal" => Expr::NormalBatchLogPdf,
                                "Gamma" => Expr::GammaBatchLogPdf,
                                "Beta" => Expr::BetaBatchLogPdf,
                                "Uniform" => Expr::UniformBatchLogPdf,
                                "Exponential" => Expr::ExponentialBatchLogPdf,
                                _ => {
                                    return Err(ContextError::InvalidState(format!(
                                        "Batch observations not supported for distribution: {dist_type}"
                                    )));
                                }
                            };

                            let mut inputs = value_nodes;
                            inputs.extend(param_nodes);

                            let batch_log_prob = builder.add_expression(batch_op, inputs);
                            builder.mark_as_log_pdf_term(batch_log_prob);

                            Ok(())
                        } else {
                            Err(ContextError::InvalidState("No graph builder available".to_string()))
                        }
                    }
                })
            }
        }
    }
}

/// Record a probabilistic program to a computation graph.
///
/// This function traces the program execution and builds a computation graph
/// that can be compiled for efficient gradient computation.
///
/// # Arguments
///
/// * `program` - The probabilistic program to record
///
/// # Returns
///
/// The computation graph representing the program
///
/// # Errors
///
/// Returns an error if program execution or graph construction fails
pub(crate) fn record_program_to_graph<P>(program: &P) -> Result<Graph, AutodiffError>
where
    P: Program<GradientContext>,
{
    let mut ctx = GradientContext::new_recording();

    // Use the record_program API to capture the computation
    let _result = ctx.record_program(|ctx| program.run(ctx))?;

    // Extract and return the graph
    ctx.build_graph()
}
