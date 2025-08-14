//! Unified gradient context for program execution and tracing.
//!
//! This module provides a `GradientContext` that supports both normal execution
//! and graph recording for compilation. This unification simplifies the API
//! by having a single context type for all operations.

use std::any::TypeId;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use aleator_core::{Context, ContextError, Distribution, IntoAddress};

use super::error::AutodiffError;
use super::graph::node::{Constraint, NodeId, OpType};
use super::graph::{ComputationGraph, GraphBuilder};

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

    /// Map from parameter index to NodeId (only used in recording mode).
    param_nodes: HashMap<usize, NodeId>,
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
            param_nodes: HashMap::new(),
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
            param_nodes: HashMap::new(),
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
}

impl Context for GradientContext {
    fn sample<A, D>(&mut self, address: A, distribution: &D) -> Result<f64, ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        let _addr = address.into_address();

        match self.mode {
            ExecutionMode::Execution => {
                // Normal execution: sample a real value
                let value = distribution.sample(&mut self.rng.borrow_mut());

                // Add prior log probability
                let prior_log_prob = distribution.log_prob(value);
                self.log_prob += prior_log_prob;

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
                    let params = &info.parameters[..info.param_count as usize];

                    // Determine constraint based on distribution type
                    let constraint = match dist_type {
                        "Gamma" | "Exponential" | "HalfNormal" => Constraint::Positive,
                        "Beta" | "Bernoulli" if params.len() >= 2 && params[0] == 0.0 && params[1] == 1.0 => {
                            Constraint::UnitInterval
                        }
                        "Uniform" if params.len() >= 2 && params[0] == 0.0 && params[1] == 1.0 => {
                            Constraint::UnitInterval
                        }
                        _ => Constraint::Unconstrained,
                    };

                    // Create parameter node (no prior stored - priors become explicit operations)
                    let param_node_id = builder.parameter_simple(self.param_counter, constraint);
                    self.param_nodes.insert(self.param_counter, param_node_id);

                    // Create explicit prior operation nodes
                    // These nodes compute the log probability of the parameter value under its prior
                    match dist_type {
                        "Normal" if params.len() >= 2 => {
                            let mean_node = builder.constant(params[0]);
                            let std_node = builder.constant(params[1]);
                            let prior_logpdf = OpType::NormalPriorLogPdf;
                            builder.operation(&prior_logpdf, &[param_node_id, mean_node, std_node]);
                        }
                        "Gamma" if params.len() >= 2 => {
                            let shape_node = builder.constant(params[0]);
                            let rate_node = builder.constant(params[1]);
                            let prior_logpdf = OpType::GammaPriorLogPdf;
                            builder.operation(&prior_logpdf, &[param_node_id, shape_node, rate_node]);
                        }
                        "Beta" if params.len() >= 2 => {
                            let alpha_node = builder.constant(params[0]);
                            let beta_node = builder.constant(params[1]);
                            let prior_logpdf = OpType::BetaPriorLogPdf;
                            builder.operation(&prior_logpdf, &[param_node_id, alpha_node, beta_node]);
                        }
                        "Uniform" if params.len() >= 2 => {
                            let low_node = builder.constant(params[0]);
                            let high_node = builder.constant(params[1]);
                            let prior_logpdf = OpType::UniformPriorLogPdf;
                            builder.operation(&prior_logpdf, &[param_node_id, low_node, high_node]);
                        }
                        _ => {
                            // Default: Standard normal prior
                            let mean_node = builder.constant(0.0);
                            let std_node = builder.constant(1.0);
                            let prior_logpdf = OpType::NormalPriorLogPdf;
                            builder.operation(&prior_logpdf, &[param_node_id, mean_node, std_node]);
                        }
                    }

                    let idx = self.param_counter;
                    self.param_counter += 1;

                    // Return a special marker value that encodes the parameter index
                    // We use negative values to distinguish from regular values
                    // -1.0 = param 0, -2.0 = param 1, etc.
                    Ok(-(idx as f64 + 1.0))
                } else {
                    Err(ContextError::InvalidState(
                        "Graph builder not initialized in recording mode".to_string(),
                    ))
                }
            }
        }
    }

    fn observe<A, D>(&mut self, address: A, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        let _addr = address.into_address();

        match self.mode {
            ExecutionMode::Execution => {
                // Normal execution: compute log probability
                let log_prob = distribution.log_prob(value);
                self.log_prob += log_prob;
                Ok(())
            }
            ExecutionMode::Recording => {
                // Recording mode: add observation to graph
                if let Some(ref mut builder) = self.graph_builder {
                    // Get distribution type and parameters
                    let info = distribution.dist_info();
                    let dist_type = info.type_name;
                    let params = &info.parameters[..info.param_count as usize];

                    // Determine which parameters are node references vs constants
                    let inputs: Vec<NodeId> = params
                        .iter()
                        .map(|&param| {
                            // Check if this is a parameter marker (negative value)
                            if param < 0.0 {
                                // Extract parameter index from marker
                                let param_idx = (-param - 1.0) as usize;
                                if let Some(&node_id) = self.param_nodes.get(&param_idx) {
                                    node_id
                                } else {
                                    // Shouldn't happen, but handle gracefully
                                    builder.constant(param)
                                }
                            } else {
                                // Regular constant value
                                builder.constant(param)
                            }
                        })
                        .collect();

                    // Create observation operation
                    let op = match dist_type {
                        "Normal" if inputs.len() >= 2 => OpType::NormalLogPdf { observed: value },
                        "Gamma" if inputs.len() >= 2 => OpType::GammaLogPdf { observed: value },
                        "Beta" if inputs.len() >= 2 => OpType::BetaLogPdf { observed: value },
                        "Bernoulli" if inputs.len() >= 1 => OpType::BernoulliLogPmf { observed: value != 0.0 },
                        "Uniform" if inputs.len() >= 2 => OpType::UniformLogPdf { observed: value },
                        _ => {
                            return Err(ContextError::Custom(format!(
                                "Unsupported distribution type: {}",
                                dist_type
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
}
