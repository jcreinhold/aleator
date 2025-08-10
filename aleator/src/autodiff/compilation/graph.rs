//! Graph-based intermediate representation for automatic differentiation.
//!
//! This module implements a computation graph for reverse-mode automatic differentiation,
//! replacing the linear instruction sequence with an explicit graph structure that
//! enables mathematical optimization and guaranteed gradient correctness.
//!
//! ## Design Philosophy
//!
//! Following "Simple Made Easy" principles:
//! - **Simple**: Each node represents one mathematical operation
//! - **Composable**: Complex computations built from simple graph operations
//! - **Explicit**: Data dependencies are explicit in the graph structure
//! - **Correctness**: Mathematical gradients guaranteed by automatic chain rule

use fxhash::FxHashMap;
use std::fmt;

/// Type-safe identifier for graph nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(u32);

impl NodeId {
    /// Create a new node ID.
    pub fn new(id: u32) -> Self {
        Self(id)
    }

    /// Get the raw ID value.
    pub fn id(self) -> u32 {
        self.0
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "n{}", self.0)
    }
}

/// Transform types for constrained parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transform {
    /// No transformation (identity).
    Identity,
    /// Exponential transform for positive constraints.
    Exp,
    /// Sigmoid transform for unit interval constraints.
    Sigmoid,
}

impl Transform {
    /// Convert from string representation.
    #[must_use]
    #[allow(clippy::should_implement_trait)] // Not implementing FromStr trait intentionally
    pub fn from_str(s: &str) -> Self {
        match s {
            "exp" => Self::Exp,
            "sigmoid" => Self::Sigmoid,
            _ => Self::Identity,
        }
    }

    /// Get string representation.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Exp => "exp",
            Self::Sigmoid => "sigmoid",
        }
    }
}

/// Binary operation types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    /// Addition: a + b
    Add,
    /// Subtraction: a - b
    Sub,
    /// Multiplication: a * b
    Mul,
    /// Division: a / b
    Div,
    /// Minimum: min(a, b)
    Min,
    /// Maximum: max(a, b)
    Max,
}

/// Unary operation types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    /// Negation: -x
    Neg,
    /// Natural logarithm: ln(x)
    Log,
    /// Exponential: e^x
    Exp,
    /// Square root: √x
    Sqrt,
    /// Sigmoid: 1/(1 + e^(-x))
    Sigmoid,
    /// Logit: ln(x/(1-x))
    Logit,
    /// Softplus: ln(1 + e^x)
    Softplus,
}

/// Ternary operation types (three inputs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TernaryOp {
    /// Fused multiply-add: a * b + c
    MulAdd,
    /// Fused multiply-subtract: a * b - c
    MulSub,
    /// Clamp: clamp(x, min, max) = max(min, min(x, max))
    Clamp,
}

/// Distribution types for log-pdf computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistributionType {
    /// Normal distribution (μ, σ)
    Normal,
    /// Gamma distribution (α, β)
    Gamma,
    /// Beta distribution (α, β)
    Beta,
    /// Uniform distribution (min, max)
    Uniform,
    /// Bernoulli distribution (p)
    Bernoulli,
}

/// A node in the computation graph.
#[derive(Clone, Debug)]
pub enum GraphNode {
    /// Parameter input (model parameters that gradients flow to).
    Parameter {
        /// Parameter index for gradient accumulation.
        param_idx: usize,
        /// Transform applied to unconstrained parameter.
        transform: Transform,
        /// Whether this is the unconstrained or constrained version.
        is_constrained: bool,
    },

    /// Constant value.
    Constant {
        /// The constant value.
        value: f64,
    },

    /// Binary arithmetic operation.
    Binary {
        /// The operation type.
        op: BinaryOp,
        /// Left operand node.
        lhs: NodeId,
        /// Right operand node.
        rhs: NodeId,
    },

    /// Unary mathematical function.
    Unary {
        /// The operation type.
        op: UnaryOp,
        /// The operand node.
        operand: NodeId,
    },

    /// Ternary operation (three inputs).
    Ternary {
        /// The operation type.
        op: TernaryOp,
        /// First operand.
        a: NodeId,
        /// Second operand.
        b: NodeId,
        /// Third operand.
        c: NodeId,
    },

    /// Distribution log-pdf computation.
    Distribution {
        /// Distribution type.
        dist_type: DistributionType,
        /// Value at which to compute log-pdf.
        x: NodeId,
        /// Distribution parameters.
        params: Vec<NodeId>,
    },

    /// Sufficient statistics computation for batch observations.
    SufficientStats {
        /// Distribution type.
        dist_type: DistributionType,
        /// Sufficient statistics values.
        stats: SufficientStatsValues,
        /// Distribution parameters.
        params: Vec<NodeId>,
    },
}

/// Sufficient statistics for different distributions.
#[derive(Clone, Debug)]
pub enum SufficientStatsValues {
    /// Normal distribution statistics.
    Normal {
        /// Sum of observations.
        sum: f64,
        /// Sum of squared observations.
        sum_sq: f64,
        /// Number of observations.
        count: usize,
    },
    /// Bernoulli distribution statistics.
    Bernoulli {
        /// Number of successes.
        successes: usize,
        /// Total number of trials.
        count: usize,
    },
    /// Gamma distribution statistics.
    Gamma {
        /// Sum of observations.
        sum: f64,
        /// Sum of log observations.
        sum_log: f64,
        /// Number of observations.
        count: usize,
    },
}

/// The computation graph structure.
#[derive(Clone, Debug)]
pub struct ComputationGraph {
    /// All nodes in the graph.
    nodes: Vec<GraphNode>,
    /// Node dependencies (which nodes depend on which other nodes).
    dependencies: FxHashMap<NodeId, Vec<NodeId>>,
    /// Parameter nodes for gradient accumulation.
    parameter_nodes: Vec<NodeId>,
    /// Topological order for forward evaluation.
    topological_order: Vec<NodeId>,
    /// Next available node ID.
    next_id: u32,
    /// Optional output node for non-probabilistic computations.
    /// If set, this node will be seeded with gradient 1.0 for backpropagation.
    /// If None, distribution nodes will be seeded (probabilistic mode).
    output_node: Option<NodeId>,
}

impl ComputationGraph {
    /// Create a new empty computation graph.
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            dependencies: FxHashMap::default(),
            parameter_nodes: Vec::new(),
            topological_order: Vec::new(),
            next_id: 0,
            output_node: None,
        }
    }

    /// Add a node to the graph and return its ID.
    pub fn add_node(&mut self, node: GraphNode) -> NodeId {
        let node_id = NodeId::new(self.next_id);
        self.next_id = self.next_id.saturating_add(1);

        // Track parameter nodes for gradient computation.
        if matches!(node, GraphNode::Parameter { .. }) {
            self.parameter_nodes.push(node_id);
        }

        // Extract dependencies from the node.
        let deps = self.extract_dependencies(&node);
        if !deps.is_empty() {
            self.dependencies.insert(node_id, deps);
        }

        self.nodes.push(node);
        node_id
    }

    /// Get a node by its ID.
    pub fn get_node(&self, node_id: NodeId) -> Option<&GraphNode> {
        self.nodes.get(node_id.id() as usize)
    }

    /// Get all parameter nodes.
    pub fn parameter_nodes(&self) -> &[NodeId] {
        &self.parameter_nodes
    }

    /// Set the output node for non-probabilistic computation.
    pub fn set_output(&mut self, node_id: NodeId) {
        self.output_node = Some(node_id);
    }

    /// Get the output node if set.
    pub fn output_node(&self) -> Option<NodeId> {
        self.output_node
    }

    /// Get the topological order for evaluation.
    pub fn topological_order(&self) -> &[NodeId] {
        &self.topological_order
    }

    /// Get dependencies for a node.
    pub fn dependencies(&self, node_id: NodeId) -> &[NodeId] {
        self.dependencies.get(&node_id).map_or(&[], |v| v.as_slice())
    }

    /// Compute topological ordering for forward evaluation.
    ///
    /// # Errors
    /// Returns `GraphError::CyclicGraph` if the graph contains cycles.
    pub fn compute_topological_order(&mut self) -> Result<(), GraphError> {
        let mut visited = FxHashMap::default();
        let mut temp_mark = FxHashMap::default();
        let mut order = Vec::new();

        // Visit all nodes to handle disconnected components.
        for i in 0..self.nodes.len() {
            let node_id = NodeId::new(i as u32);
            if !visited.contains_key(&node_id) {
                self.topological_visit(node_id, &mut visited, &mut temp_mark, &mut order)?;
            }
        }

        self.topological_order = order;
        Ok(())
    }

    /// Extract dependencies from a node.
    #[allow(clippy::unused_self)] // Self used for method grouping
    fn extract_dependencies(&self, node: &GraphNode) -> Vec<NodeId> {
        match node {
            GraphNode::Parameter { .. } | GraphNode::Constant { .. } => Vec::new(),
            GraphNode::Binary { lhs, rhs, .. } => vec![*lhs, *rhs],
            GraphNode::Unary { operand, .. } => vec![*operand],
            GraphNode::Ternary { a, b, c, .. } => vec![*a, *b, *c],
            GraphNode::Distribution { x, params, .. } => {
                let mut deps = vec![*x];
                deps.extend(params.iter().copied());
                deps
            }
            GraphNode::SufficientStats { params, .. } => params.clone(),
        }
    }

    /// Depth-first search for topological ordering.
    fn topological_visit(
        &self,
        node_id: NodeId,
        visited: &mut FxHashMap<NodeId, bool>,
        temp_mark: &mut FxHashMap<NodeId, bool>,
        order: &mut Vec<NodeId>,
    ) -> Result<(), GraphError> {
        if temp_mark.get(&node_id).copied().unwrap_or(false) {
            return Err(GraphError::CyclicGraph);
        }

        if visited.get(&node_id).copied().unwrap_or(false) {
            return Ok(());
        }

        temp_mark.insert(node_id, true);

        // Visit all dependencies first.
        if let Some(deps) = self.dependencies.get(&node_id) {
            for &dep_id in deps {
                self.topological_visit(dep_id, visited, temp_mark, order)?;
            }
        }

        temp_mark.insert(node_id, false);
        visited.insert(node_id, true);
        order.push(node_id);

        Ok(())
    }

    /// Get the number of nodes in the graph.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Check if the graph is empty.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

impl Default for ComputationGraph {
    fn default() -> Self {
        Self::new()
    }
}

/// Errors that can occur during graph operations.
#[derive(Clone, Debug, thiserror::Error)]
pub enum GraphError {
    /// Graph contains a cycle which would prevent topological ordering.
    #[error("Graph contains cycles")]
    CyclicGraph,
    /// Referenced node does not exist in the graph.
    #[error("Node not found: {0}")]
    NodeNotFound(NodeId),
    /// Node has invalid dependencies.
    #[error("Invalid node dependencies")]
    InvalidDependencies,
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_empty_graph() {
        let graph = ComputationGraph::new();
        assert!(graph.is_empty());
        assert_eq!(graph.len(), 0);
    }

    #[test]
    fn test_add_constant_node() {
        let mut graph = ComputationGraph::new();
        let node_id = graph.add_node(GraphNode::Constant { value: 3.0 });

        assert_eq!(node_id, NodeId::new(0));
        assert_eq!(graph.len(), 1);

        if let Some(GraphNode::Constant { value }) = graph.get_node(node_id) {
            assert_relative_eq!(*value, 3.0);
        } else {
            panic!("Expected constant node");
        }
    }

    #[test]
    fn test_add_parameter_node() {
        let mut graph = ComputationGraph::new();
        let node_id = graph.add_node(GraphNode::Parameter {
            param_idx: 0,
            transform: Transform::Identity,
            is_constrained: false,
        });

        assert_eq!(graph.parameter_nodes().len(), 1);
        assert_eq!(graph.parameter_nodes()[0], node_id);
    }

    #[test]
    fn test_binary_operation_dependencies() {
        let mut graph = ComputationGraph::new();

        let lhs = graph.add_node(GraphNode::Constant { value: 2.0 });
        let rhs = graph.add_node(GraphNode::Constant { value: 3.0 });
        let add = graph.add_node(GraphNode::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
        });

        let deps = graph.dependencies(add);
        assert_eq!(deps.len(), 2);
        assert!(deps.contains(&lhs));
        assert!(deps.contains(&rhs));
    }

    #[test]
    fn test_topological_order() {
        let mut graph = ComputationGraph::new();

        // Create: a = 2, b = 3, c = a + b
        let a = graph.add_node(GraphNode::Constant { value: 2.0 });
        let b = graph.add_node(GraphNode::Constant { value: 3.0 });
        let c = graph.add_node(GraphNode::Binary {
            op: BinaryOp::Add,
            lhs: a,
            rhs: b,
        });

        graph.compute_topological_order().unwrap();

        let order = graph.topological_order();
        assert_eq!(order.len(), 3);

        // c should come after both a and b
        let a_pos = order.iter().position(|&x| x == a).unwrap();
        let b_pos = order.iter().position(|&x| x == b).unwrap();
        let c_pos = order.iter().position(|&x| x == c).unwrap();

        assert!(c_pos > a_pos);
        assert!(c_pos > b_pos);
    }

    #[test]
    fn test_transform_conversion() {
        assert_eq!(Transform::from_str("exp"), Transform::Exp);
        assert_eq!(Transform::from_str("sigmoid"), Transform::Sigmoid);
        assert_eq!(Transform::from_str("unknown"), Transform::Identity);

        assert_eq!(Transform::Exp.as_str(), "exp");
        assert_eq!(Transform::Sigmoid.as_str(), "sigmoid");
        assert_eq!(Transform::Identity.as_str(), "identity");
    }
}
