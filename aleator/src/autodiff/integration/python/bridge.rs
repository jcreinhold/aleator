//! Bridge between Python `LazyProgram` and graph-based autodiff.
//!
//! This module provides the interface for converting Python probabilistic
//! models (represented as `LazyProgram`) into computation graphs for gradient
//! computation. Following "Simple Made Easy" principles, we keep this conversion
//! layer thin and focused solely on translation between representations.

#![allow(missing_docs)]

use crate::autodiff::compiler::graphs::graph::{ComputationGraph, GraphBuilder};
use crate::autodiff::compiler::graphs::nodes::{Constraint, NodeId, OpType};
use crate::autodiff::infrastructure::errors::AutodiffError;
use fxhash::FxHashMap;

/// Distribution information for graph construction.
#[derive(Debug, Clone)]
enum DistributionInfo {
    Normal { mean: f64, std: f64 },
    Gamma { shape: f64, rate: f64 },
    Beta { alpha: f64, beta: f64 },
    Uniform { low: f64, high: f64 },
}

/// Represents a symbolic value from the Python `LazyProgram`.
///
/// `LazyProgram` uses these to track dependencies between operations.
#[derive(Debug, Clone)]
pub enum SymbolicValue {
    /// A constant value
    Constant(f64),
    /// A parameter (index into parameter array)
    Parameter(usize),
    /// Result of an operation on other values
    Operation {
        /// Operation type (e.g., "multiply", "sqrt")
        op: String,
        /// Indices of input values
        inputs: Vec<usize>,
    },
}

/// Converts a `LazyProgram` specification into a computation graph.
///
/// This struct handles the translation from Python's symbolic representation
/// to our graph-based autodiff system. The key insight is that `LazyProgram`
/// already tracks dependencies - we just need to translate them into our
/// graph node format.
pub struct LazyProgramToGraph {
    /// The graph builder
    builder: GraphBuilder,
    /// Mapping from `LazyProgram` value indices to graph `NodeIds`
    value_map: FxHashMap<usize, NodeId>,
    /// Number of parameters in the model
    num_params: usize,
}

impl Default for LazyProgramToGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl LazyProgramToGraph {
    /// Create a new converter.
    pub fn new() -> Self {
        Self {
            builder: GraphBuilder::new(),
            value_map: FxHashMap::default(),
            num_params: 0,
        }
    }

    /// Convert a sample operation into graph nodes.
    ///
    /// # Design Rationale
    ///
    /// We handle both prior sampling (creates parameters) and dependent
    /// distributions (where parameters depend on other values). The key
    /// is determining the correct constraint and prior distribution.
    ///
    /// # Errors
    /// Returns error if the distribution type is unsupported or parameters are invalid.
    pub fn add_sample(
        &mut self,
        _name: &str,
        dist_type: &str,
        params: &[f64],
        param_indices: &[Option<usize>],
        transform: Option<&str>,
    ) -> Result<NodeId, AutodiffError> {
        // Determine constraint from distribution type or explicit transform
        let constraint = match (dist_type, transform) {
            (_, Some("exp")) | ("Gamma" | "Exponential" | "HalfNormal", _) => Constraint::Positive,
            (_, Some("sigmoid")) | ("Beta", _) => Constraint::UnitInterval,
            _ => Constraint::Unconstrained,
        };

        // Create prior distribution info
        let prior = match dist_type {
            "Normal" => {
                // For dependent normals, we'll handle them differently
                if param_indices.iter().any(std::option::Option::is_some) {
                    // This is a dependent distribution, not a prior
                    // We'll handle this in add_observe instead
                    return Err(AutodiffError::UnsupportedDistribution(format!(
                        "Dependent {dist_type} distribution in sample"
                    )));
                }
                DistributionInfo::Normal {
                    mean: params.first().copied().unwrap_or(0.0),
                    std: params.get(1).copied().unwrap_or(1.0),
                }
            }
            "Gamma" => DistributionInfo::Gamma {
                shape: params.first().copied().unwrap_or(1.0),
                rate: params.get(1).copied().unwrap_or(1.0),
            },
            "Beta" => DistributionInfo::Beta {
                alpha: params.first().copied().unwrap_or(1.0),
                beta: params.get(1).copied().unwrap_or(1.0),
            },
            "Uniform" => DistributionInfo::Uniform {
                low: params.first().copied().unwrap_or(0.0),
                high: params.get(1).copied().unwrap_or(1.0),
            },
            _ => {
                return Err(AutodiffError::UnsupportedDistribution(dist_type.to_string()));
            }
        };

        // Add parameter node using new approach - explicit priors
        let param_node_id = self.builder.add_parameter(self.num_params, constraint);

        // Create explicit prior operation
        match prior {
            DistributionInfo::Normal { mean, std } => {
                let mean_node = self.builder.constant(mean);
                let std_node = self.builder.constant(std);
                let _prior_op = self
                    .builder
                    .operation(&OpType::NormalPriorLogPdf, &[param_node_id, mean_node, std_node]);
            }
            DistributionInfo::Gamma { shape, rate } => {
                let shape_node = self.builder.constant(shape);
                let rate_node = self.builder.constant(rate);
                let _prior_op = self
                    .builder
                    .operation(&OpType::GammaPriorLogPdf, &[param_node_id, shape_node, rate_node]);
            }
            DistributionInfo::Beta { alpha, beta } => {
                let alpha_node = self.builder.constant(alpha);
                let beta_node = self.builder.constant(beta);
                let _prior_op = self
                    .builder
                    .operation(&OpType::BetaPriorLogPdf, &[param_node_id, alpha_node, beta_node]);
            }
            DistributionInfo::Uniform { low, high } => {
                let low_node = self.builder.constant(low);
                let high_node = self.builder.constant(high);
                let _prior_op = self
                    .builder
                    .operation(&OpType::UniformPriorLogPdf, &[param_node_id, low_node, high_node]);
            }
        }

        self.value_map.insert(self.num_params, param_node_id);
        #[allow(clippy::arithmetic_side_effects)] // Parameter count bounded by model complexity
        {
            self.num_params += 1;
        }

        Ok(param_node_id)
    }

    /// Convert an observe operation into graph nodes.
    ///
    /// # Design Rationale
    ///
    /// Observations create log-pdf nodes that contribute to the total
    /// log probability. Parameters can be either direct node references
    /// or dependent computations from other nodes.
    ///
    /// # Errors
    /// Returns error if the distribution type is unsupported or parameters are invalid.
    pub fn add_observe(
        &mut self,
        _name: &str,
        dist_type: &str,
        param_nodes: &[NodeId],
        observed: f64,
    ) -> Result<NodeId, AutodiffError> {
        let op = match dist_type {
            "Normal" => OpType::NormalLogPdf { observed },
            "Gamma" => OpType::GammaLogPdf { observed },
            "Beta" => OpType::BetaLogPdf { observed },
            "Bernoulli" => OpType::BernoulliLogPmf {
                observed: observed != 0.0,
            },
            "Uniform" => OpType::UniformLogPdf { observed },
            _ => return Err(AutodiffError::UnsupportedDistribution(dist_type.to_string())),
        };

        Ok(self.builder.operation(&op, param_nodes))
    }

    /// Add a computational operation.
    ///
    /// # Design Rationale
    ///
    /// These operations represent dependent relationships between parameters,
    /// like `sigma = 1/sqrt(tau)`. We translate symbolic operations into
    /// our `OpType` enum variants.
    ///
    /// # Errors
    /// Returns error if the operation is unsupported or input nodes are invalid.
    pub fn add_operation(&mut self, op_name: &str, inputs: &[NodeId]) -> Result<NodeId, AutodiffError> {
        let op = match op_name {
            "add" => OpType::Add,
            "subtract" | "sub" => OpType::Sub,
            "multiply" | "mul" => OpType::Mul,
            "divide" | "div" => OpType::Div,
            "sqrt" => OpType::Sqrt,
            "exp" => OpType::Exp,
            "log" | "ln" => OpType::Log,
            "pow" => OpType::Pow,
            "negate" | "neg" => OpType::Neg,
            "reciprocal" | "inv" => OpType::Inv,
            "sin" => OpType::Sin,
            "cos" => OpType::Cos,
            _ => {
                return Err(AutodiffError::UnsupportedDistribution(format!(
                    "Unknown operation: {op_name}"
                )));
            }
        };

        // Validate input count
        let expected = op.num_inputs();
        if inputs.len() != expected {
            return Err(AutodiffError::ParameterCount {
                expected,
                actual: inputs.len(),
            });
        }

        Ok(self.builder.operation(&op, inputs))
    }

    /// Add a constant value.
    pub fn add_constant(&mut self, value: f64) -> NodeId {
        self.builder.constant(value)
    }

    /// Build the final computation graph.
    ///
    /// # Errors
    /// Returns error if the graph construction fails or contains invalid references.
    pub fn build(self) -> Result<ComputationGraph, AutodiffError> {
        self.builder
            .build()
            .map_err(|e| AutodiffError::GraphConstruction(e.to_string()))
    }

    /// Get or create a node for a value index.
    ///
    /// # Design Rationale
    ///
    /// `LazyProgram` uses indices to refer to intermediate values. We need
    /// to map these to our `NodeId` system, creating nodes on-demand if needed.
    ///
    /// # Errors
    /// Returns error if the value cannot be converted to a node.
    pub fn get_or_create_node(&mut self, value_idx: usize, value: &SymbolicValue) -> Result<NodeId, AutodiffError> {
        // Check if we already have this value
        if let Some(&node_id) = self.value_map.get(&value_idx) {
            return Ok(node_id);
        }

        // Create the node based on value type
        let node_id = match value {
            SymbolicValue::Constant(val) => self.add_constant(*val),
            SymbolicValue::Parameter(param_idx) => {
                // Parameters should already be created during sample operations
                self.value_map
                    .get(param_idx)
                    .copied()
                    .ok_or_else(|| AutodiffError::ParameterCount {
                        expected: param_idx.saturating_add(1),
                        actual: self.num_params,
                    })?
            }
            SymbolicValue::Operation { op, inputs } => {
                // Recursively get/create input nodes
                let input_nodes: Result<Vec<_>, _> = inputs
                    .iter()
                    .map(|&idx| {
                        self.value_map.get(&idx).copied().ok_or_else(|| {
                            AutodiffError::GraphConstruction(format!("Missing input node for index {idx}"))
                        })
                    })
                    .collect();

                self.add_operation(op, &input_nodes?)?
            }
        };

        // Cache the mapping
        self.value_map.insert(value_idx, node_id);
        Ok(node_id)
    }
}

/// Simplified operation type for Python bridge.
///
/// # Design Rationale
///
/// Rather than parsing JSON, we define a simple enum that Python can
/// construct directly. This avoids the `serde_json` dependency and keeps
/// the interface clean.
#[derive(Debug, Clone)]
pub enum PythonOperation {
    /// Sample from a distribution
    Sample {
        name: String,
        dist_type: String,
        params: Vec<f64>,
        transform: Option<String>,
    },
    /// Observe a value
    Observe {
        name: String,
        dist_type: String,
        param_indices: Vec<usize>,
        observed: f64,
    },
    /// Mathematical operation
    Operation {
        op_name: String,
        input_indices: Vec<usize>,
        output_index: usize,
    },
    /// Constant value
    Constant { value: f64, output_index: usize },
}

impl LazyProgramToGraph {
    /// Process a list of Python operations to build a graph.
    ///
    /// # Design Rationale
    ///
    /// This is the main entry point for Python models. We process
    /// operations in order, building up the graph incrementally.
    ///
    /// # Errors
    /// Returns error if any operation is invalid or the graph cannot be built.
    pub fn from_python_operations(operations: Vec<PythonOperation>) -> Result<ComputationGraph, AutodiffError> {
        let mut converter = Self::new();
        let mut index_to_node: FxHashMap<usize, NodeId> = FxHashMap::default();

        for op in operations {
            match op {
                PythonOperation::Sample {
                    name,
                    dist_type,
                    params,
                    transform,
                } => {
                    let node_id = converter.add_sample(&name, &dist_type, &params, &[], transform.as_deref())?;
                    index_to_node.insert(converter.num_params.saturating_sub(1), node_id);
                }

                PythonOperation::Constant { value, output_index } => {
                    let node_id = converter.add_constant(value);
                    index_to_node.insert(output_index, node_id);
                }

                PythonOperation::Operation {
                    op_name,
                    input_indices,
                    output_index,
                } => {
                    let input_nodes: Result<Vec<_>, _> = input_indices
                        .iter()
                        .map(|&idx| {
                            index_to_node.get(&idx).copied().ok_or_else(|| {
                                AutodiffError::GraphConstruction(format!("Missing input node for index {idx}"))
                            })
                        })
                        .collect();

                    let node_id = converter.add_operation(&op_name, &input_nodes?)?;
                    index_to_node.insert(output_index, node_id);
                }

                PythonOperation::Observe {
                    name,
                    dist_type,
                    param_indices,
                    observed,
                } => {
                    let param_nodes: Result<Vec<_>, _> = param_indices
                        .iter()
                        .map(|&idx| {
                            index_to_node.get(&idx).copied().ok_or_else(|| {
                                AutodiffError::GraphConstruction(format!("Missing parameter node for index {idx}"))
                            })
                        })
                        .collect();

                    converter.add_observe(&name, &dist_type, &param_nodes?, observed)?;
                }
            }
        }

        converter.build()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lazy_program_to_graph_simple() {
        let mut converter = LazyProgramToGraph::new();

        // Add a parameter: mu ~ Normal(0, 10)
        let mu = converter
            .add_sample("mu", "Normal", &[0.0, 10.0], &[], None)
            .expect("Should add sample");

        // Add constant for sigma
        let sigma = converter.add_constant(1.0);

        // Add observation: y ~ Normal(mu, sigma) with y = 2.5
        converter
            .add_observe("y", "Normal", &[mu, sigma], 2.5)
            .expect("Should add observe");

        let graph = converter.build().expect("Should build graph");
        assert_eq!(graph.num_parameters(), 1);
    }

    #[test]
    fn test_dependent_operations() {
        let mut converter = LazyProgramToGraph::new();

        // tau ~ Gamma(2, 2)
        let tau = converter
            .add_sample("tau", "Gamma", &[2.0, 2.0], &[], None)
            .expect("Should add tau");

        // sigma = 1 / sqrt(tau)
        let tau_sqrt = converter.add_operation("sqrt", &[tau]).expect("Should add sqrt");
        let one = converter.add_constant(1.0);
        let sigma = converter
            .add_operation("div", &[one, tau_sqrt])
            .expect("Should add division");

        // mu ~ Normal(0, 10)
        let mu = converter
            .add_sample("mu", "Normal", &[0.0, 10.0], &[], None)
            .expect("Should add mu");

        // y ~ Normal(mu, sigma)
        converter
            .add_observe("y", "Normal", &[mu, sigma], 1.75)
            .expect("Should add observe");

        let graph = converter.build().expect("Should build graph");
        assert_eq!(graph.num_parameters(), 2);

        // Verify topological ordering
        let order = graph.topological_order().expect("Should have valid order");
        assert!(order.len() >= 5); // At least tau, sqrt, 1, div, mu, observe
    }
}
