//! Computation graph structure and operations.
//!
//! This module provides the core graph data structure that represents
//! probabilistic programs as directed acyclic graphs (DAGs) of computations.

use super::node::{Constraint, Distribution, Node, NodeId, OpType};
use std::collections::{HashMap, HashSet, VecDeque};

/// A computation graph representing a probabilistic program.
#[derive(Debug, Clone)]
pub struct ComputationGraph {
    /// All nodes in the graph, indexed by `NodeId`
    nodes: Vec<Node>,
    /// Mapping from node to its dependents (forward edges)
    dependents: HashMap<NodeId, Vec<NodeId>>,
    /// Mapping from node to its dependencies (backward edges)
    dependencies: HashMap<NodeId, Vec<NodeId>>,
    /// Nodes that contribute to the log probability
    output_nodes: Vec<NodeId>,
    /// Number of parameters in the model
    num_parameters: usize,
}

impl ComputationGraph {
    /// Create a new empty computation graph.
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            dependents: HashMap::new(),
            dependencies: HashMap::new(),
            output_nodes: Vec::new(),
            num_parameters: 0,
        }
    }

    /// Add a parameter node to the graph.
    pub fn add_parameter(&mut self, constraint: Constraint, prior: Distribution) -> NodeId {
        let idx = self.num_parameters;
        self.num_parameters += 1;

        let node = Node::Parameter { idx, constraint, prior };
        let node_id = NodeId(self.nodes.len());
        self.nodes.push(node);

        // Parameters contribute to log probability through their priors
        self.output_nodes.push(node_id);

        node_id
    }

    /// Add a constant node to the graph.
    pub fn add_constant(&mut self, value: f64) -> NodeId {
        let node = Node::Constant(value);
        let node_id = NodeId(self.nodes.len());
        self.nodes.push(node);
        node_id
    }

    /// Add an operation node to the graph.
    pub fn add_operation(&mut self, op: OpType, inputs: Vec<NodeId>) -> NodeId {
        // Validate input count
        let expected = op.num_inputs();
        assert_eq!(
            inputs.len(),
            expected,
            "Operation {:?} expects {} inputs, got {}",
            op,
            expected,
            inputs.len()
        );

        let node = Node::Operation {
            op: op.clone(),
            inputs: inputs.clone(),
        };
        let node_id = NodeId(self.nodes.len());
        self.nodes.push(node);

        // Update dependency graph
        self.dependencies.insert(node_id, inputs.clone());
        for &input in &inputs {
            self.dependents.entry(input).or_default().push(node_id);
        }

        // If this is an observation (log-pdf node), it contributes to output
        if matches!(
            op,
            OpType::NormalLogPdf { .. }
                | OpType::GammaLogPdf { .. }
                | OpType::BetaLogPdf { .. }
                | OpType::BernoulliLogPmf { .. }
                | OpType::UniformLogPdf { .. }
        ) {
            self.output_nodes.push(node_id);
        }

        node_id
    }

    /// Get the number of parameters in the graph.
    pub fn num_parameters(&self) -> usize {
        self.num_parameters
    }

    /// Get all nodes in topological order.
    ///
    /// Returns nodes such that dependencies come before dependents.
    pub fn topological_order(&self) -> Result<Vec<NodeId>, GraphError> {
        let mut in_degree: HashMap<NodeId, usize> = HashMap::new();
        let mut queue = VecDeque::new();
        let mut result = Vec::new();

        // Calculate in-degrees
        for i in 0..self.nodes.len() {
            let node_id = NodeId(i);
            let degree = self.dependencies.get(&node_id).map_or(0, std::vec::Vec::len);
            in_degree.insert(node_id, degree);

            if degree == 0 {
                queue.push_back(node_id);
            }
        }

        // Process nodes in topological order
        while let Some(node_id) = queue.pop_front() {
            result.push(node_id);

            if let Some(deps) = self.dependents.get(&node_id) {
                for &dep in deps {
                    let degree = in_degree.get_mut(&dep).unwrap();
                    *degree -= 1;
                    if *degree == 0 {
                        queue.push_back(dep);
                    }
                }
            }
        }

        // Check for cycles
        if result.len() != self.nodes.len() {
            return Err(GraphError::CycleDetected);
        }

        Ok(result)
    }

    /// Get a node by its ID.
    pub fn get_node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(id.0)
    }

    /// Get the output nodes that contribute to the log probability.
    pub fn output_nodes(&self) -> &[NodeId] {
        &self.output_nodes
    }

    /// Validate the graph structure.
    pub fn validate(&self) -> Result<(), GraphError> {
        // Check for cycles
        self.topological_order()?;

        // Validate all node references exist
        for (i, node) in self.nodes.iter().enumerate() {
            if let Node::Operation { inputs, .. } = node {
                for &input_id in inputs {
                    if input_id.0 >= self.nodes.len() {
                        return Err(GraphError::InvalidNodeReference {
                            from: NodeId(i),
                            to: input_id,
                        });
                    }
                }
            }
        }

        Ok(())
    }

    /// Compute which nodes are needed for gradient computation.
    ///
    /// Returns the set of nodes that are on the path from parameters to outputs.
    pub fn required_nodes(&self) -> HashSet<NodeId> {
        let mut required = HashSet::new();
        let mut queue = VecDeque::new();

        // Start from output nodes
        for &node in &self.output_nodes {
            queue.push_back(node);
            required.insert(node);
        }

        // Traverse backward to find all dependencies
        while let Some(node_id) = queue.pop_front() {
            if let Some(deps) = self.dependencies.get(&node_id) {
                for &dep in deps {
                    if required.insert(dep) {
                        queue.push_back(dep);
                    }
                }
            }
        }

        required
    }
}

impl Default for ComputationGraph {
    fn default() -> Self {
        Self::new()
    }
}

/// Errors that can occur during graph operations.
#[derive(Debug, Clone, thiserror::Error)]
pub enum GraphError {
    /// Cycle detected in the computation graph
    #[error("Cycle detected in computation graph")]
    CycleDetected,

    /// Invalid node reference
    #[error("Invalid node reference from {from} to {to}")]
    InvalidNodeReference { from: NodeId, to: NodeId },
}

/// Builder for constructing computation graphs.
#[derive(Debug, Clone)]
pub struct GraphBuilder {
    graph: ComputationGraph,
    /// Cache for commonly used constants
    constant_cache: HashMap<u64, NodeId>,
}

impl GraphBuilder {
    /// Create a new graph builder.
    pub fn new() -> Self {
        Self {
            graph: ComputationGraph::new(),
            constant_cache: HashMap::new(),
        }
    }

    /// Add a parameter with the given constraint and prior.
    pub fn parameter(&mut self, constraint: Constraint, prior: Distribution) -> NodeId {
        self.graph.add_parameter(constraint, prior)
    }

    /// Add a constant, using cache for common values.
    pub fn constant(&mut self, value: f64) -> NodeId {
        // Use bit representation for exact equality
        let bits = value.to_bits();

        if let Some(&node_id) = self.constant_cache.get(&bits) {
            node_id
        } else {
            let node_id = self.graph.add_constant(value);
            self.constant_cache.insert(bits, node_id);
            node_id
        }
    }

    /// Add an operation node.
    pub fn operation(&mut self, op: OpType, inputs: Vec<NodeId>) -> NodeId {
        self.graph.add_operation(op, inputs)
    }

    /// Build the final graph.
    pub fn build(self) -> Result<ComputationGraph, GraphError> {
        self.graph.validate()?;
        Ok(self.graph)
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
    fn test_simple_graph() {
        let mut builder = GraphBuilder::new();

        // mu ~ Normal(0, 10)
        let mu = builder.parameter(Constraint::Unconstrained, Distribution::Normal { mean: 0.0, std: 10.0 });

        // sigma = 1.0
        let sigma = builder.constant(1.0);

        // observe y ~ Normal(mu, sigma) with y = 2.5
        let _obs = builder.operation(OpType::NormalLogPdf { observed: 2.5 }, vec![mu, sigma]);

        let graph = builder.build().unwrap();
        assert_eq!(graph.num_parameters(), 1);
        assert_eq!(graph.output_nodes().len(), 2); // Prior + observation
    }

    #[test]
    fn test_dependent_graph() {
        let mut builder = GraphBuilder::new();

        // mu ~ Normal(0, 10)
        let mu = builder.parameter(Constraint::Unconstrained, Distribution::Normal { mean: 0.0, std: 10.0 });

        // tau ~ Gamma(2, 2)
        let tau = builder.parameter(Constraint::Positive, Distribution::Gamma { shape: 2.0, rate: 2.0 });

        // sigma = 1 / sqrt(tau)
        let tau_sqrt = builder.operation(OpType::Sqrt, vec![tau]);
        let one = builder.constant(1.0);
        let sigma = builder.operation(OpType::Div, vec![one, tau_sqrt]);

        // observe y ~ Normal(mu, sigma) with y = 1.75
        let _obs = builder.operation(OpType::NormalLogPdf { observed: 1.75 }, vec![mu, sigma]);

        let graph = builder.build().unwrap();
        assert_eq!(graph.num_parameters(), 2);

        // Check topological order
        let order = graph.topological_order().unwrap();

        // Parameters should come before operations
        let mu_pos = order.iter().position(|&n| n == mu).unwrap();
        let tau_pos = order.iter().position(|&n| n == tau).unwrap();
        let sigma_pos = order.iter().position(|&n| n == sigma).unwrap();

        assert!(tau_pos < sigma_pos); // tau must come before sigma
        assert!(mu_pos < order.len()); // mu is in the order
    }

    #[test]
    fn test_required_nodes() {
        let mut builder = GraphBuilder::new();

        // Create a graph with some unused nodes
        let mu = builder.parameter(Constraint::Unconstrained, Distribution::Normal { mean: 0.0, std: 1.0 });

        let _unused = builder.constant(42.0); // This won't be required

        let sigma = builder.constant(1.0);
        let _obs = builder.operation(OpType::NormalLogPdf { observed: 2.0 }, vec![mu, sigma]);

        let graph = builder.build().unwrap();
        let required = graph.required_nodes();

        // Only mu, sigma, and observation should be required
        assert_eq!(required.len(), 4); // mu (param + prior) + sigma + obs
        assert!(required.contains(&mu));
        assert!(required.contains(&sigma));
    }
}
