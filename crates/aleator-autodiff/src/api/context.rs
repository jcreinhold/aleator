//! Unified gradient context for program execution and tracing.
//!
//! This module provides a `GradientContext` that supports both normal execution
//! and graph recording for compilation. This unification simplifies the API
//! by having a single context type for all operations.

// Allow certain clippy warnings that are acceptable in this context
#![allow(
    clippy::indexing_slicing,  // Distribution parameters are validated before indexing
)]

use fxhash::FxHashMap;
use std::any::TypeId;
use std::cell::RefCell;
use std::sync::Arc;

use aleator_core::{ContextError, IntoAddress};

use super::super::compiler::graphs::graph::{ComputationGraph, GraphBuilder};
use super::super::compiler::graphs::nodes::{Constraint, NodeId, OpType};
use super::super::infrastructure::errors::AutodiffError;
use super::distributions::ValueDistribution;
use super::values::Value;

/// Execution mode for the gradient context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Normal execution - sample real values.
    Execution,
    /// Recording operations for compilation into a graph.
    Recording,
}

/// Minimal gradient engine for creating contexts.
pub struct GradientEngine {
    // Minimal implementation - no complex caching needed
    // The real caching happens at the NUTS level with Arc<CompiledGradient>
}

impl GradientEngine {
    /// Create a new gradient engine.
    pub fn new() -> Self {
        Self {}
    }
}

impl Default for GradientEngine {
    fn default() -> Self {
        Self::new()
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
    pub mode: ExecutionMode,

    /// Current log probability accumulator.
    pub log_prob: f64,

    /// Thread-local RNG for sampling.
    rng: RefCell<fastrand::Rng>,

    /// Parameter counter for tracing.
    param_counter: usize,

    // Fields for recording mode
    /// Graph builder (only used in recording mode).
    graph_builder: Option<GraphBuilder>,

    /// Map from parameter index to `NodeId` (only used in recording mode).
    param_nodes: FxHashMap<usize, NodeId>,
}

impl GradientContext {
    /// Create a new gradient context for a specific program type.
    pub fn new<P: 'static>(_engine: Arc<GradientEngine>) -> Self {
        Self {
            _program_type: TypeId::of::<P>(),
            mode: ExecutionMode::Execution,
            log_prob: 0.0,
            rng: RefCell::new(fastrand::Rng::new()),
            param_counter: 0,
            graph_builder: None,
            param_nodes: FxHashMap::default(),
        }
    }

    /// Create a new context in recording mode for building a computation graph.
    pub fn new_recording() -> Self {
        Self {
            _program_type: TypeId::of::<()>(),
            mode: ExecutionMode::Recording,
            log_prob: 0.0,
            rng: RefCell::new(fastrand::Rng::new()),
            param_counter: 0,
            graph_builder: Some(GraphBuilder::new()),
            param_nodes: FxHashMap::default(),
        }
    }

    /// Build the recorded graph (only valid in recording mode).
    ///
    /// # Errors
    /// Returns error if not in recording mode or graph construction fails
    pub fn into_graph(self) -> Result<ComputationGraph, AutodiffError> {
        match self.graph_builder {
            Some(builder) => builder.build().map_err(|e| AutodiffError::Compilation(e.to_string())),
            None => Err(AutodiffError::Compilation(
                "Cannot build graph: context not in recording mode".to_string(),
            )),
        }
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

    /// Get a mutable reference to the graph builder (if in recording mode).
    pub fn graph_builder_mut(&mut self) -> Option<&mut GraphBuilder> {
        self.graph_builder.as_mut()
    }
}

// GradientContext has its own sample/observe methods that work with Value types
// It does NOT implement aleator_core::Context to maintain complete decoupling
impl GradientContext {
    /// Sample a value from a distribution, returning a Value for autodiff.
    ///
    /// This mirrors the `Context::sample` interface but works with Value types
    /// for automatic differentiation support.
    ///
    /// # Errors
    /// Returns `ContextError` if the distribution parameters are invalid or
    /// if sampling fails due to numerical issues.
    pub fn sample<A, D>(&mut self, address: A, distribution: &D) -> Result<Value, ContextError>
    where
        A: IntoAddress,
        D: ValueDistribution,
    {
        let _addr = address.into_address();

        match self.mode {
            ExecutionMode::Execution => {
                // Normal execution: sample a real value
                let value = distribution.sample(&mut self.rng.borrow_mut());

                // Add prior log probability
                let prior_log_prob = distribution.log_prob(value);
                self.log_prob += prior_log_prob.as_f64();

                #[allow(clippy::arithmetic_side_effects)] // param_counter is bounded by model size
                {
                    self.param_counter += 1;
                }

                Ok(value)
            }
            ExecutionMode::Recording => {
                // Recording mode: build graph structure
                if let Some(ref mut builder) = self.graph_builder {
                    // Get distribution type and parameters
                    let info = distribution.dist_info();
                    let dist_type = info.type_name;
                    let params = &info.params;

                    // Determine constraint based on distribution type
                    let constraint = match dist_type {
                        "Gamma" | "Exponential" | "HalfNormal" => Constraint::Positive,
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
                        _ => Constraint::Unconstrained,
                    };

                    // Create parameter node (no prior stored - priors become explicit operations)
                    let param_node_id = builder.add_parameter(self.param_counter, constraint);
                    self.param_nodes.insert(self.param_counter, param_node_id);

                    // Create prior operation nodes
                    // For all parameters, we need to compute their log probability under their distribution
                    // Convert Value parameters to nodes or constants
                    let param_nodes: Vec<NodeId> = params
                        .iter()
                        .map(|p| match p {
                            Value::Immediate(val) => builder.constant(*val),
                            Value::Node(id) => *id,
                        })
                        .collect();

                    match dist_type {
                        "Normal" if param_nodes.len() >= 2 => {
                            let prior_logpdf = OpType::NormalPriorLogPdf;
                            builder.operation(&prior_logpdf, &[param_node_id, param_nodes[0], param_nodes[1]]);
                        }
                        "Gamma" if param_nodes.len() >= 2 => {
                            let prior_logpdf = OpType::GammaPriorLogPdf;
                            builder.operation(&prior_logpdf, &[param_node_id, param_nodes[0], param_nodes[1]]);
                        }
                        "Beta" if param_nodes.len() >= 2 => {
                            let prior_logpdf = OpType::BetaPriorLogPdf;
                            builder.operation(&prior_logpdf, &[param_node_id, param_nodes[0], param_nodes[1]]);
                        }
                        "Uniform" if param_nodes.len() >= 2 => {
                            let prior_logpdf = OpType::UniformPriorLogPdf;
                            builder.operation(&prior_logpdf, &[param_node_id, param_nodes[0], param_nodes[1]]);
                        }
                        "Bernoulli" if !param_nodes.is_empty() => {
                            // For Bernoulli, we need a prior on the probability parameter
                            // Use a uniform prior on [0, 1]
                            let zero_node = builder.constant(0.0);
                            let one_node = builder.constant(1.0);
                            let prior_logpdf = OpType::UniformPriorLogPdf;
                            builder.operation(&prior_logpdf, &[param_node_id, zero_node, one_node]);
                        }
                        _ => {
                            // Default: Standard normal prior
                            let mean_node = builder.constant(0.0);
                            let std_node = builder.constant(1.0);
                            let prior_logpdf = OpType::NormalPriorLogPdf;
                            builder.operation(&prior_logpdf, &[param_node_id, mean_node, std_node]);
                        }
                    }

                    self.param_counter += 1;

                    // Return the Value wrapping the node
                    Ok(Value::node(param_node_id))
                } else {
                    Err(ContextError::InvalidState(
                        "Graph builder not initialized in recording mode".to_string(),
                    ))
                }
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
    pub fn observe<A, D>(&mut self, address: A, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        A: IntoAddress,
        D: ValueDistribution,
    {
        let _addr = address.into_address();

        match self.mode {
            ExecutionMode::Execution => {
                // Normal execution: compute log probability
                let log_prob = distribution.log_prob(Value::immediate(value));
                self.log_prob += log_prob.as_f64();
                Ok(())
            }
            ExecutionMode::Recording => {
                // Recording mode: add observation to graph
                if let Some(ref mut builder) = self.graph_builder {
                    // Get distribution type and parameters
                    let info = distribution.dist_info();
                    let dist_type = info.type_name;
                    let params = &info.params;

                    // Convert Value parameters to nodes or constants
                    let inputs: Vec<NodeId> = params
                        .iter()
                        .map(|param| match param {
                            Value::Immediate(val) => builder.constant(*val),
                            Value::Node(id) => *id,
                        })
                        .collect();

                    // Create observation operation
                    let op = match dist_type {
                        "Normal" if inputs.len() >= 2 => OpType::NormalLogPdf { observed: value },
                        "Gamma" if inputs.len() >= 2 => OpType::GammaLogPdf { observed: value },
                        "Beta" if inputs.len() >= 2 => OpType::BetaLogPdf { observed: value },
                        "Bernoulli" if !inputs.is_empty() => OpType::BernoulliLogPmf { observed: value != 0.0 },
                        "Uniform" if inputs.len() >= 2 => OpType::UniformLogPdf { observed: value },
                        _ => {
                            return Err(ContextError::Custom(format!(
                                "Unsupported distribution type: {dist_type}"
                            )));
                        }
                    };

                    builder.operation(&op, &inputs);
                    Ok(())
                } else {
                    Err(ContextError::InvalidState(
                        "Graph builder not initialized in recording mode".to_string(),
                    ))
                }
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
    pub fn factor<A>(&mut self, address: A, log_prob: Value) -> Result<(), ContextError>
    where
        A: IntoAddress,
    {
        let _addr = address.into_address();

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
                if let Some(ref mut builder) = self.graph_builder {
                    // Create factor operation in the graph
                    // This allows the log probability to be differentiated
                    match log_prob {
                        Value::Immediate(val) => {
                            // For immediate values, add as a constant contribution
                            // This will be included in the total log prob during graph evaluation
                            let const_node = builder.constant(val);
                            builder.operation(&OpType::Factor, &[const_node]);
                        }
                        Value::Node(id) => {
                            // For computed values, add the factor operation
                            // This preserves the gradient flow through the computation
                            builder.operation(&OpType::Factor, &[id]);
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

    /// Apply a Value operation with automatic builder access.
    ///
    /// This is an internal helper method that provides builder access for Value operations.
    /// It encapsulates the pattern of checking execution mode and providing builder access.
    pub(crate) fn apply_value_operation<F>(&mut self, f: F) -> Result<Value, ContextError>
    where
        F: FnOnce(Option<&mut GraphBuilder>) -> Value,
    {
        match self.mode {
            ExecutionMode::Execution => Ok(f(None)),
            ExecutionMode::Recording => {
                if let Some(ref mut builder) = self.graph_builder {
                    Ok(f(Some(builder)))
                } else {
                    Err(ContextError::InvalidState(
                        "Graph builder not available in recording mode".to_string(),
                    ))
                }
            }
        }
    }
}
