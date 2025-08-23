//! Shared intermediate representation for automatic differentiation.
//!
//! This module provides a common graph representation that can be used
//! by different differentiation slices, promoting consistency while
//! allowing each slice to optimize for its specific needs.

use fxhash::{FxHashMap, FxHashSet};
use std::fmt;

// Core types module
mod types;
pub use types::{Constraint, Distribution, NodeId, OpType};

/// A node in the computation graph.
#[derive(Debug, Clone)]
pub enum Node {
    /// A parameter (model input).
    Parameter {
        /// Parameter index in the input array.
        index: usize,
        /// Constraint on this parameter.
        constraint: Constraint,
    },
    /// A constant value.
    Constant(f64),
    /// An operation node.
    Operation {
        /// The operation type.
        op: OpType,
        /// Input node IDs.
        inputs: Vec<NodeId>,
    },
}

impl Node {
    /// Check if this is a parameter node.
    pub fn is_parameter(&self) -> bool {
        matches!(self, Self::Parameter { .. })
    }

    /// Check if this is a constant node.
    pub fn is_constant(&self) -> bool {
        matches!(self, Self::Constant(_))
    }

    /// Check if this is an operation node.
    pub fn is_operation(&self) -> bool {
        matches!(self, Self::Operation { .. })
    }

    /// Get the inputs of this node (empty for parameters and constants).
    pub fn inputs(&self) -> &[NodeId] {
        match self {
            Self::Operation { inputs, .. } => inputs,
            _ => &[],
        }
    }
}

/// Describes the computation pattern of the graph.
/// This determines how gradients flow during backpropagation.
#[derive(Debug, Clone)]
pub enum ComputationPattern {
    /// Direct output computation (e.g., f(x) = x^2).
    /// The gradient flows from a specific output node.
    DirectOutput {
        /// The node that produces the final output.
        output_node: NodeId,
    },
    /// Log probability accumulation for probabilistic models.
    /// Multiple log PDFs are accumulated into an implicit total.
    LogProbAccumulation {
        /// Nodes that compute log PDFs to be summed.
        /// These are NOT independent outputs - they contribute to a single accumulated value.
        log_pdf_terms: Vec<NodeId>,
    },
}

impl Default for ComputationPattern {
    fn default() -> Self {
        Self::LogProbAccumulation {
            log_pdf_terms: Vec::new(),
        }
    }
}

/// A simplified computation graph for shared use.
#[derive(Debug, Clone)]
pub struct Graph {
    /// All nodes in the graph.
    pub nodes: FxHashMap<NodeId, Node>,
    /// Edges from nodes to their dependents.
    pub dependents: FxHashMap<NodeId, Vec<NodeId>>,
    /// Edges from nodes to their dependencies.
    pub dependencies: FxHashMap<NodeId, Vec<NodeId>>,
    /// The computation pattern determining gradient flow.
    pub pattern: ComputationPattern,
    /// Total number of parameters.
    pub num_parameters: usize,

    // Temporary compatibility field - will be removed once migration is complete
    #[deprecated(note = "Use pattern field instead")]
    pub outputs: Vec<NodeId>,
}

impl Graph {
    /// Create a new empty graph.
    pub fn new() -> Self {
        Self {
            nodes: FxHashMap::default(),
            dependents: FxHashMap::default(),
            dependencies: FxHashMap::default(),
            pattern: ComputationPattern::default(),
            num_parameters: 0,
            #[allow(deprecated)]
            outputs: Vec::new(),
        }
    }

    /// Add a node to the graph.
    pub fn add_node(&mut self, id: NodeId, node: Node) {
        // Update parameter count
        if let Node::Parameter { index, .. } = &node {
            self.num_parameters = self.num_parameters.max(index + 1);
        }

        // Add edges based on inputs
        for &input_id in node.inputs() {
            self.dependents.entry(input_id).or_default().push(id);
            self.dependencies.entry(id).or_default().push(input_id);
        }

        self.nodes.insert(id, node);
    }

    /// Mark a node as an output (deprecated - use pattern-specific methods).
    #[deprecated(note = "Use mark_as_direct_output or add_log_pdf_term instead")]
    pub fn add_output(&mut self, id: NodeId) {
        #[allow(deprecated)]
        if !self.outputs.contains(&id) {
            self.outputs.push(id);
        }

        // Also update the pattern for compatibility
        match &mut self.pattern {
            ComputationPattern::DirectOutput { .. } => {
                // If already direct output, update it
                self.pattern = ComputationPattern::DirectOutput { output_node: id };
            }
            ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                // Add to log PDF terms
                if !log_pdf_terms.contains(&id) {
                    log_pdf_terms.push(id);
                }
            }
        }
    }

    /// Mark a node as the direct output of the computation.
    /// Use this for mathematical functions that return a specific value.
    pub fn mark_as_direct_output(&mut self, id: NodeId) {
        self.pattern = ComputationPattern::DirectOutput { output_node: id };
        #[allow(deprecated)]
        {
            self.outputs = vec![id];
        }
    }

    /// Add a log PDF term for accumulation.
    /// Use this for probabilistic models where multiple log PDFs are summed.
    pub fn add_log_pdf_term(&mut self, id: NodeId) {
        match &mut self.pattern {
            ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                if !log_pdf_terms.contains(&id) {
                    log_pdf_terms.push(id);
                }
            }
            ComputationPattern::DirectOutput { .. } => {
                // Switch to accumulation pattern if adding log PDF terms
                self.pattern = ComputationPattern::LogProbAccumulation {
                    log_pdf_terms: vec![id],
                };
            }
        }

        #[allow(deprecated)]
        if !self.outputs.contains(&id) {
            self.outputs.push(id);
        }
    }

    /// Get a node by ID.
    pub fn get_node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(&id)
    }

    /// Get all parameter nodes.
    pub fn parameters(&self) -> impl Iterator<Item = (NodeId, usize, Constraint)> + '_ {
        self.nodes.iter().filter_map(|(&id, node)| {
            if let Node::Parameter { index, constraint } = node {
                Some((id, *index, *constraint))
            } else {
                None
            }
        })
    }

    /// Compute topological order of nodes.
    ///
    /// Returns nodes in an order where dependencies come before dependents.
    ///
    /// # Errors
    /// Returns error if the graph contains cycles.
    pub fn topological_order(&self) -> Result<Vec<NodeId>, GraphError> {
        let mut visited = FxHashSet::default();
        let mut order = Vec::new();
        let mut temp_mark = FxHashSet::default();

        fn visit(
            node: NodeId,
            graph: &Graph,
            visited: &mut FxHashSet<NodeId>,
            temp_mark: &mut FxHashSet<NodeId>,
            order: &mut Vec<NodeId>,
        ) -> Result<(), GraphError> {
            if visited.contains(&node) {
                return Ok(());
            }
            if temp_mark.contains(&node) {
                return Err(GraphError::CyclicDependency);
            }

            temp_mark.insert(node);

            if let Some(deps) = graph.dependencies.get(&node) {
                for &dep in deps {
                    visit(dep, graph, visited, temp_mark, order)?;
                }
            }

            temp_mark.remove(&node);
            visited.insert(node);
            order.push(node);

            Ok(())
        }

        // Visit all nodes
        for &node_id in self.nodes.keys() {
            visit(node_id, self, &mut visited, &mut temp_mark, &mut order)?;
        }

        Ok(order)
    }

    /// Get nodes required to compute the outputs.
    pub fn required_nodes(&self) -> FxHashSet<NodeId> {
        let mut required = FxHashSet::default();

        // Get starting nodes based on computation pattern
        let mut to_visit = match &self.pattern {
            ComputationPattern::DirectOutput { output_node } => vec![*output_node],
            ComputationPattern::LogProbAccumulation { log_pdf_terms } => log_pdf_terms.clone(),
        };

        while let Some(node) = to_visit.pop() {
            if required.insert(node)
                && let Some(deps) = self.dependencies.get(&node)
            {
                to_visit.extend(deps);
            }
        }

        required
    }

    /// Validate the graph structure.
    ///
    /// # Errors
    /// Returns error if the graph structure is invalid.
    pub fn validate(&self) -> Result<(), GraphError> {
        // Check for cycles
        self.topological_order()?;

        // Check that all referenced nodes exist
        for (id, node) in &self.nodes {
            for &input_id in node.inputs() {
                if !self.nodes.contains_key(&input_id) {
                    return Err(GraphError::MissingNode(*id, input_id));
                }
            }
        }

        // Check that pattern-specific nodes exist
        match &self.pattern {
            ComputationPattern::DirectOutput { output_node } => {
                if !self.nodes.contains_key(output_node) {
                    return Err(GraphError::MissingOutput(*output_node));
                }
            }
            ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                for &term_id in log_pdf_terms {
                    if !self.nodes.contains_key(&term_id) {
                        return Err(GraphError::MissingOutput(term_id));
                    }
                }
            }
        }

        Ok(())
    }
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

/// Errors that can occur in graph operations.
#[derive(Debug, Clone)]
pub enum GraphError {
    /// Graph contains a cycle.
    CyclicDependency,
    /// Referenced node doesn't exist.
    MissingNode(NodeId, NodeId),
    /// Output node doesn't exist.
    MissingOutput(NodeId),
    /// Invalid operation.
    InvalidOperation(String),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CyclicDependency => write!(f, "Graph contains a cycle"),
            Self::MissingNode(from, to) => write!(f, "Node {from:?} references missing node {to:?}"),
            Self::MissingOutput(id) => write!(f, "Output node {id:?} doesn't exist"),
            Self::InvalidOperation(msg) => write!(f, "Invalid operation: {msg}"),
        }
    }
}

impl std::error::Error for GraphError {}

/// Builder for constructing graphs incrementally.
pub struct GraphBuilder {
    graph: Graph,
    next_id: usize,
}

impl GraphBuilder {
    /// Create a new graph builder.
    pub fn new() -> Self {
        Self {
            graph: Graph::new(),
            next_id: 0,
        }
    }

    /// Get the next available node ID.
    pub fn next_id(&mut self) -> NodeId {
        let id = NodeId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Add a parameter node.
    pub fn add_parameter(&mut self, index: usize, constraint: Constraint) -> NodeId {
        let id = self.next_id();
        self.graph.add_node(id, Node::Parameter { index, constraint });
        id
    }

    /// Add a constant node.
    pub fn add_constant(&mut self, value: f64) -> NodeId {
        let id = self.next_id();
        self.graph.add_node(id, Node::Constant(value));
        id
    }

    /// Add an operation node.
    pub fn add_operation(&mut self, op: OpType, inputs: Vec<NodeId>) -> NodeId {
        let id = self.next_id();
        self.graph.add_node(id, Node::Operation { op, inputs });
        id
    }

    /// Mark a node as an output (deprecated - use pattern-specific methods).
    #[deprecated(note = "Use mark_as_direct_output or mark_as_log_pdf_term instead")]
    pub fn mark_output(&mut self, id: NodeId) {
        #[allow(deprecated)]
        self.graph.add_output(id);
    }

    /// Mark a node as the direct output of the computation.
    /// Use this for mathematical functions that return a specific value.
    pub fn mark_as_direct_output(&mut self, id: NodeId) {
        self.graph.mark_as_direct_output(id);
    }

    /// Mark a node as a log PDF term for accumulation.
    /// Use this for probabilistic models where multiple log PDFs are summed.
    pub fn mark_as_log_pdf_term(&mut self, id: NodeId) {
        self.graph.add_log_pdf_term(id);
    }

    /// Build the final graph.
    ///
    /// # Errors
    /// Returns error if the graph is invalid or incomplete.
    pub fn build(self) -> Result<Graph, GraphError> {
        self.graph.validate()?;
        Ok(self.graph)
    }

    /// Get the number of nodes in the graph so far.
    pub fn num_nodes(&self) -> usize {
        self.graph.nodes.len()
    }
}

impl Default for GraphBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_graph_construction() {
        let mut builder = GraphBuilder::new();

        let x = builder.add_parameter(0, Constraint::Unconstrained);
        let c = builder.add_constant(2.0);
        let y = builder.add_operation(OpType::Mul, vec![x, c]);
        builder.mark_as_direct_output(y);

        let graph = builder.build().unwrap();
        assert_eq!(graph.num_parameters, 1);
        assert!(matches!(graph.pattern, ComputationPattern::DirectOutput { .. }));
    }

    #[test]
    fn test_topological_order() {
        let mut builder = GraphBuilder::new();

        let a = builder.add_parameter(0, Constraint::Unconstrained);
        let b = builder.add_parameter(1, Constraint::Unconstrained);
        let c = builder.add_operation(OpType::Add, vec![a, b]);
        let d = builder.add_operation(OpType::Mul, vec![c, a]);
        builder.mark_as_direct_output(d);

        let graph = builder.build().unwrap();
        let order = graph.topological_order().unwrap();

        // a and b should come before c, c should come before d
        let a_pos = order.iter().position(|&n| n == a).unwrap();
        let b_pos = order.iter().position(|&n| n == b).unwrap();
        let c_pos = order.iter().position(|&n| n == c).unwrap();
        let d_pos = order.iter().position(|&n| n == d).unwrap();

        assert!(a_pos < c_pos);
        assert!(b_pos < c_pos);
        assert!(c_pos < d_pos);
    }

    #[test]
    fn test_required_nodes() {
        let mut builder = GraphBuilder::new();

        let used = builder.add_parameter(0, Constraint::Unconstrained);
        let unused = builder.add_parameter(1, Constraint::Unconstrained);
        let output = builder.add_operation(OpType::Exp, vec![used]);
        builder.mark_as_direct_output(output);

        let graph = builder.build().unwrap();
        let required = graph.required_nodes();

        assert!(required.contains(&used));
        assert!(required.contains(&output));
        assert!(!required.contains(&unused));
    }
}
