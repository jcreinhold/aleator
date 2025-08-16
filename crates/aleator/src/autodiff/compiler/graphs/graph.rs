//! Computation graph structure and operations.
//!
//! This module provides the core graph data structure that represents
//! probabilistic programs as directed acyclic graphs (DAGs) of computations.

#![allow(clippy::default_trait_access)]

use super::nodes::{Constraint, Node, NodeId, OpType};
use fxhash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

/// Model complexity hint for pre-allocation sizing.
///
/// These categories capture common probabilistic model patterns to
/// optimize memory allocation without over-allocating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelComplexity {
    /// Linear models, simple priors (~5 nodes per parameter)
    Simple,
    /// Hierarchical models with hyperpriors (~15 nodes per parameter)
    Hierarchical,
    /// Deep models, neural ODEs (~30 nodes per parameter)
    Complex,
}

impl ModelComplexity {
    /// Estimate graph size from parameter count.
    ///
    /// Based on empirical analysis of common model structures:
    /// - Simple: y ~ Normal(X @ beta, sigma) with priors
    /// - Hierarchical: Multiple levels with hyperpriors
    /// - Complex: Neural networks, ODEs with many intermediates
    pub fn estimate_sizes(&self, num_params: usize) -> (usize, usize) {
        match self {
            Self::Simple => (
                num_params * 5 + 10, // nodes: params + priors + likelihood
                num_params * 3 + 5,  // edges: simpler connectivity
            ),
            Self::Hierarchical => (
                num_params * 15 + 20, // nodes: multiple levels
                num_params * 10 + 15, // edges: cross-level connections
            ),
            Self::Complex => (
                num_params * 30 + 50, // nodes: many intermediates
                num_params * 20 + 30, // edges: dense connectivity
            ),
        }
    }
}

/// A computation graph representing a probabilistic program.
#[derive(Debug, Clone)]
pub struct ComputationGraph {
    /// All nodes in the graph, indexed by `NodeId`
    pub nodes: Vec<Node>,
    /// Mapping from node to its dependents (forward edges)
    pub dependents: FxHashMap<NodeId, Vec<NodeId>>,
    /// Mapping from node to its dependencies (backward edges)
    pub dependencies: FxHashMap<NodeId, Vec<NodeId>>,
    /// Nodes that contribute to the log probability
    pub output_nodes: Vec<NodeId>,
    /// Number of parameters in the model
    pub num_parameters: usize,
}

impl ComputationGraph {
    /// Create a new empty computation graph.
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            dependents: FxHashMap::default(),
            dependencies: FxHashMap::default(),
            output_nodes: Vec::new(),
            num_parameters: 0,
        }
    }

    /// Create a computation graph with pre-allocated capacity.
    ///
    /// This avoids reallocation overhead during graph construction.
    pub fn with_capacity(node_capacity: usize, edge_capacity: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(node_capacity),
            dependents: FxHashMap::with_capacity_and_hasher(edge_capacity, Default::default()),
            dependencies: FxHashMap::with_capacity_and_hasher(edge_capacity, Default::default()),
            output_nodes: Vec::with_capacity(node_capacity / 10), // ~10% are outputs
            num_parameters: 0,
        }
    }

    /// Add a parameter node to the graph (new approach - priors as explicit operations).
    pub fn add_parameter(&mut self, idx: usize, constraint: Constraint) -> NodeId {
        // Update parameter count to track the maximum index
        if idx >= self.num_parameters {
            self.num_parameters = idx + 1;
        }

        let node = Node::Parameter { idx, constraint };
        let node_id = NodeId(self.nodes.len());
        self.nodes.push(node);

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
    ///
    /// # Panics
    /// Panics if the number of inputs doesn't match the operation's expected inputs.
    pub fn add_operation(&mut self, op: &OpType, inputs: &[NodeId]) -> NodeId {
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
            inputs: inputs.to_owned(),
        };
        let node_id = NodeId(self.nodes.len());
        self.nodes.push(node);

        // Update dependency graph
        self.dependencies.insert(node_id, inputs.to_vec());
        for &input in inputs {
            self.dependents.entry(input).or_default().push(node_id);
        }

        // If this is an observation or prior (log-pdf node), it contributes to output
        if matches!(
            op,
            OpType::NormalLogPdf { .. }
                | OpType::GammaLogPdf { .. }
                | OpType::BetaLogPdf { .. }
                | OpType::BernoulliLogPmf { .. }
                | OpType::UniformLogPdf { .. }
                | OpType::NormalPriorLogPdf
                | OpType::GammaPriorLogPdf
                | OpType::BetaPriorLogPdf
                | OpType::UniformPriorLogPdf
        ) {
            self.output_nodes.push(node_id);
        }

        node_id
    }

    /// Get the number of parameters in the graph.
    pub fn num_parameters(&self) -> usize {
        self.num_parameters
    }

    /// Get the total number of nodes in the graph.
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Get nodes for debugging (returns iterator of (index, node) pairs).
    pub fn nodes(&self) -> impl Iterator<Item = (NodeId, &Node)> + '_ {
        self.nodes.iter().enumerate().map(|(i, n)| (NodeId(i), n))
    }

    /// Get all nodes in topological order.
    ///
    /// Returns nodes such that dependencies come before dependents.
    ///
    /// # Errors
    /// Returns error if the graph contains cycles.
    ///
    /// # Panics
    /// Panics if the dependency graph has been corrupted (should never happen in normal use).
    #[allow(clippy::unwrap_in_result)] // expect() used for true invariant violation
    #[allow(clippy::expect_used)] // expect() documents invariant that should never fail
    pub fn topological_order(&self) -> Result<Vec<NodeId>, GraphError> {
        let mut in_degree: FxHashMap<NodeId, usize> = FxHashMap::default();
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
                    let degree = in_degree
                        .get_mut(&dep)
                        .expect("Dependency graph corrupted: missing in-degree");
                    #[allow(clippy::arithmetic_side_effects)] // Degree bounded by node count
                    {
                        *degree -= 1;
                    }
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
    ///
    /// # Errors
    /// Returns error if the graph contains cycles or other structural issues.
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
    pub fn required_nodes(&self) -> FxHashSet<NodeId> {
        let mut required = FxHashSet::default();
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
    InvalidNodeReference {
        /// The node attempting to reference
        from: NodeId,
        /// The node being referenced (invalid)
        to: NodeId,
    },
}

/// Builder for constructing computation graphs.
#[derive(Debug, Clone)]
pub struct GraphBuilder {
    /// The graph being constructed
    pub graph: ComputationGraph,
    /// Cache for commonly used constants
    pub constant_cache: FxHashMap<u64, NodeId>,
}

impl GraphBuilder {
    /// Create a new graph builder with smart defaults.
    ///
    /// Pre-allocates capacity for a simple model with ~10 parameters.
    /// This avoids reallocation overhead for common use cases.
    pub fn new() -> Self {
        // Default to Simple complexity with 10 parameters
        // This covers most interactive/exploratory use cases
        let (node_capacity, edge_capacity) = ModelComplexity::Simple.estimate_sizes(10);
        Self::with_capacity(node_capacity, edge_capacity)
    }

    /// Create a graph builder with pre-allocated capacity.
    ///
    /// Use this for fine-grained control over memory allocation.
    pub fn with_capacity(node_capacity: usize, edge_capacity: usize) -> Self {
        Self {
            graph: ComputationGraph::with_capacity(node_capacity, edge_capacity),
            constant_cache: FxHashMap::with_capacity_and_hasher(
                node_capacity / 10, // Constants are typically ~10% of nodes
                Default::default(),
            ),
        }
    }

    /// Create a graph builder with size hints based on model complexity.
    ///
    /// # Example
    /// ```ignore
    /// let builder = GraphBuilder::with_hints(
    ///     100,
    ///     ModelComplexity::Hierarchical
    /// );
    /// // Pre-allocates space for ~1500 nodes and ~1000 edges
    /// ```
    pub fn with_hints(num_params: usize, complexity: ModelComplexity) -> Self {
        let (node_capacity, edge_capacity) = complexity.estimate_sizes(num_params);
        Self::with_capacity(node_capacity, edge_capacity)
    }

    /// Add a parameter with the given index and constraint (new approach).
    pub fn add_parameter(&mut self, idx: usize, constraint: Constraint) -> NodeId {
        self.graph.add_parameter(idx, constraint)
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
    pub fn operation(&mut self, op: &OpType, inputs: &[NodeId]) -> NodeId {
        self.graph.add_operation(op, inputs)
    }

    /// Set a node as the direct function output (non-probabilistic).
    ///
    /// This allows computing gradients of mathematical functions directly,
    /// without wrapping them in probability distributions.
    pub fn set_direct_output(&mut self, node: NodeId) {
        self.graph.output_nodes.clear(); // Remove any probability outputs
        self.graph.output_nodes.push(node); // Set mathematical function output
    }

    /// Build the final graph.
    ///
    /// # Errors
    /// Returns error if the graph is invalid (cycles, missing nodes, etc.).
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

        // mu ~ Normal(0, 10) - explicit approach
        let mu = builder.add_parameter(0, Constraint::Unconstrained);
        let mean = builder.constant(0.0);
        let std = builder.constant(10.0);
        let _prior = builder.operation(&OpType::NormalPriorLogPdf, &[mu, mean, std]);

        // sigma = 1.0
        let sigma = builder.constant(1.0);

        // observe y ~ Normal(mu, sigma) with y = 2.5
        let _obs = builder.operation(&OpType::NormalLogPdf { observed: 2.5 }, &[mu, sigma]);

        let graph = builder.build().unwrap();
        assert_eq!(graph.num_parameters(), 1);
        assert_eq!(graph.output_nodes().len(), 2); // Prior + observation (both explicit operations)
    }

    #[test]
    fn test_dependent_graph() {
        let mut builder = GraphBuilder::new();

        // mu ~ Normal(0, 10) - explicit approach
        let mu = builder.add_parameter(0, Constraint::Unconstrained);
        let mu_mean = builder.constant(0.0);
        let mu_std = builder.constant(10.0);
        let _mu_prior = builder.operation(&OpType::NormalPriorLogPdf, &[mu, mu_mean, mu_std]);

        // tau ~ Gamma(2, 2) - explicit approach
        let tau = builder.add_parameter(1, Constraint::Positive);
        let tau_shape = builder.constant(2.0);
        let tau_rate = builder.constant(2.0);
        let _tau_prior = builder.operation(&OpType::GammaPriorLogPdf, &[tau, tau_shape, tau_rate]);

        // sigma = 1 / sqrt(tau)
        let tau_sqrt = builder.operation(&OpType::Sqrt, &[tau]);
        let one = builder.constant(1.0);
        let sigma = builder.operation(&OpType::Div, &[one, tau_sqrt]);

        // observe y ~ Normal(mu, sigma) with y = 1.75
        let _obs = builder.operation(&OpType::NormalLogPdf { observed: 1.75 }, &[mu, sigma]);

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
        let mu = builder.add_parameter(0, Constraint::Unconstrained);
        let mu_mean = builder.constant(0.0);
        let mu_std = builder.constant(1.0);
        let _mu_prior = builder.operation(&OpType::NormalPriorLogPdf, &[mu, mu_mean, mu_std]);

        let _unused = builder.constant(42.0); // This won't be required

        let sigma = builder.constant(1.0);
        let _obs = builder.operation(&OpType::NormalLogPdf { observed: 2.0 }, &[mu, sigma]);

        let graph = builder.build().unwrap();
        let required = graph.required_nodes();

        // mu, prior hyperparameters, sigma, prior operation, and observation should be required
        assert_eq!(required.len(), 5); // mu + mu_mean + mu_std + _mu_prior + sigma + _obs
        assert!(required.contains(&mu));
        assert!(required.contains(&sigma));
    }
}
