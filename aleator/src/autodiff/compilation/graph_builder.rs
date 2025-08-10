//! Graph builder for constructing computation graphs.
//!
//! This module provides a clean, type-safe API for building computation graphs
//! from probabilistic programs. It abstracts the complexity of node creation
//! and dependency tracking.

use super::graph::{
    BinaryOp, ComputationGraph, DistributionType, GraphNode, NodeId, SufficientStatsValues, TernaryOp, Transform,
    UnaryOp,
};
use crate::autodiff::error::AutodiffError;
use fxhash::FxHashMap;

/// Builder for constructing computation graphs.
///
/// Provides a fluent API for creating nodes while automatically tracking
/// dependencies and maintaining graph consistency.
#[derive(Debug)]
pub struct GraphBuilder {
    /// The graph being constructed.
    graph: ComputationGraph,
    /// Map from parameter indices to their node IDs.
    param_to_node: FxHashMap<usize, NodeId>,
    /// Map from constant values to their node IDs (for deduplication).
    constant_to_node: FxHashMap<u64, NodeId>, // Using u64 for f64 bit pattern
}

impl GraphBuilder {
    /// Create a new graph builder.
    pub fn new() -> Self {
        Self {
            graph: ComputationGraph::new(),
            param_to_node: FxHashMap::default(),
            constant_to_node: FxHashMap::default(),
        }
    }

    /// Add a parameter node to the graph.
    ///
    /// Parameters are the inputs to the computation that gradients flow back to.
    /// This handles both unconstrained parameters (for NUTS) and their constrained
    /// versions (for distribution computations).
    pub fn add_parameter(&mut self, param_idx: usize, transform: Transform, is_constrained: bool) -> NodeId {
        let node_id = self.graph.add_node(GraphNode::Parameter {
            param_idx,
            transform,
            is_constrained,
        });

        // Cache parameter mapping for easy lookup
        if !is_constrained {
            self.param_to_node.insert(param_idx, node_id);
        }

        node_id
    }

    /// Add a constant node to the graph.
    ///
    /// Constants are automatically deduplicated to avoid redundant nodes.
    pub fn add_constant(&mut self, value: f64) -> NodeId {
        // Use bit pattern for exact equality comparison
        let bits = value.to_bits();

        if let Some(&existing_id) = self.constant_to_node.get(&bits) {
            return existing_id;
        }

        let node_id = self.graph.add_node(GraphNode::Constant { value });
        self.constant_to_node.insert(bits, node_id);
        node_id
    }

    /// Add a binary operation node.
    pub fn add_binary(&mut self, op: BinaryOp, lhs: NodeId, rhs: NodeId) -> NodeId {
        self.graph.add_node(GraphNode::Binary { op, lhs, rhs })
    }

    /// Add a unary operation node.
    pub fn add_unary(&mut self, op: UnaryOp, operand: NodeId) -> NodeId {
        self.graph.add_node(GraphNode::Unary { op, operand })
    }

    /// Add a distribution log-pdf computation node.
    pub fn add_distribution(&mut self, dist_type: DistributionType, x: NodeId, params: Vec<NodeId>) -> NodeId {
        self.graph.add_node(GraphNode::Distribution { dist_type, x, params })
    }

    /// Add a sufficient statistics computation node for batch observations.
    pub fn add_sufficient_stats(
        &mut self,
        dist_type: DistributionType,
        stats: SufficientStatsValues,
        params: Vec<NodeId>,
    ) -> NodeId {
        self.graph.add_node(GraphNode::SufficientStats {
            dist_type,
            stats,
            params,
        })
    }

    /// Convenience method for adding arithmetic operations.
    pub fn add(&mut self, lhs: NodeId, rhs: NodeId) -> NodeId {
        self.add_binary(BinaryOp::Add, lhs, rhs)
    }

    /// Convenience method for subtraction.
    pub fn sub(&mut self, lhs: NodeId, rhs: NodeId) -> NodeId {
        self.add_binary(BinaryOp::Sub, lhs, rhs)
    }

    /// Convenience method for multiplication.
    pub fn mul(&mut self, lhs: NodeId, rhs: NodeId) -> NodeId {
        self.add_binary(BinaryOp::Mul, lhs, rhs)
    }

    /// Convenience method for division.
    pub fn div(&mut self, lhs: NodeId, rhs: NodeId) -> NodeId {
        self.add_binary(BinaryOp::Div, lhs, rhs)
    }

    /// Convenience method for min operation.
    pub fn min(&mut self, lhs: NodeId, rhs: NodeId) -> NodeId {
        self.add_binary(BinaryOp::Min, lhs, rhs)
    }

    /// Convenience method for max operation.
    pub fn max(&mut self, lhs: NodeId, rhs: NodeId) -> NodeId {
        self.add_binary(BinaryOp::Max, lhs, rhs)
    }

    /// Add a fused multiply-add operation: a * b + c.
    pub fn mul_add(&mut self, a: NodeId, b: NodeId, c: NodeId) -> NodeId {
        self.graph.add_node(GraphNode::Ternary {
            op: TernaryOp::MulAdd,
            a,
            b,
            c,
        })
    }

    /// Add a fused multiply-subtract operation: a * b - c.
    pub fn mul_sub(&mut self, a: NodeId, b: NodeId, c: NodeId) -> NodeId {
        self.graph.add_node(GraphNode::Ternary {
            op: TernaryOp::MulSub,
            a,
            b,
            c,
        })
    }

    /// Add a clamp operation: clamp(x, min, max).
    pub fn clamp(&mut self, x: NodeId, min: NodeId, max: NodeId) -> NodeId {
        self.graph.add_node(GraphNode::Ternary {
            op: TernaryOp::Clamp,
            a: x,
            b: min,
            c: max,
        })
    }

    /// Convenience method for negation.
    pub fn neg(&mut self, operand: NodeId) -> NodeId {
        self.add_unary(UnaryOp::Neg, operand)
    }

    /// Convenience method for natural logarithm.
    pub fn log(&mut self, operand: NodeId) -> NodeId {
        self.add_unary(UnaryOp::Log, operand)
    }

    /// Convenience method for exponential.
    pub fn exp(&mut self, operand: NodeId) -> NodeId {
        self.add_unary(UnaryOp::Exp, operand)
    }

    /// Convenience method for square root.
    pub fn sqrt(&mut self, operand: NodeId) -> NodeId {
        self.add_unary(UnaryOp::Sqrt, operand)
    }

    /// Convenience method for sigmoid function.
    pub fn sigmoid(&mut self, operand: NodeId) -> NodeId {
        self.add_unary(UnaryOp::Sigmoid, operand)
    }

    /// Convenience method for logit function.
    pub fn logit(&mut self, operand: NodeId) -> NodeId {
        self.add_unary(UnaryOp::Logit, operand)
    }

    /// Convenience method for softplus function.
    pub fn softplus(&mut self, operand: NodeId) -> NodeId {
        self.add_unary(UnaryOp::Softplus, operand)
    }

    /// Convenience method for normal distribution log-pdf.
    pub fn normal_log_pdf(&mut self, x: NodeId, mu: NodeId, sigma: NodeId) -> NodeId {
        self.add_distribution(DistributionType::Normal, x, vec![mu, sigma])
    }

    /// Convenience method for gamma distribution log-pdf.
    pub fn gamma_log_pdf(&mut self, x: NodeId, alpha: NodeId, beta: NodeId) -> NodeId {
        self.add_distribution(DistributionType::Gamma, x, vec![alpha, beta])
    }

    /// Convenience method for beta distribution log-pdf.
    pub fn beta_log_pdf(&mut self, x: NodeId, alpha: NodeId, beta: NodeId) -> NodeId {
        self.add_distribution(DistributionType::Beta, x, vec![alpha, beta])
    }

    /// Convenience method for uniform distribution log-pdf.
    pub fn uniform_log_pdf(&mut self, x: NodeId, min: NodeId, max: NodeId) -> NodeId {
        self.add_distribution(DistributionType::Uniform, x, vec![min, max])
    }

    /// Convenience method for Bernoulli distribution log-probability.
    pub fn bernoulli_log_prob(&mut self, x: NodeId, p: NodeId) -> NodeId {
        self.add_distribution(DistributionType::Bernoulli, x, vec![p])
    }

    /// Get the parameter node for a given parameter index.
    pub fn get_parameter_node(&self, param_idx: usize) -> Option<NodeId> {
        self.param_to_node.get(&param_idx).copied()
    }

    /// Set the output node for non-probabilistic computation.
    pub fn set_output(&mut self, node_id: NodeId) {
        self.graph.set_output(node_id);
    }

    /// Finalize the graph and return it.
    ///
    /// This computes the topological ordering and performs final validation.
    ///
    /// # Errors
    /// Returns error if the graph contains cycles or other structural issues.
    pub fn build(mut self) -> Result<ComputationGraph, AutodiffError> {
        // Compute topological order for efficient evaluation
        self.graph
            .compute_topological_order()
            .map_err(|e| AutodiffError::Graph(format!("Failed to compute topological order: {e}")))?;

        Ok(self.graph)
    }

    /// Get a reference to the current graph (for inspection during building).
    pub fn graph(&self) -> &ComputationGraph {
        &self.graph
    }
}

impl Default for GraphBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]
    use super::*;
    use crate::autodiff::compilation::graph::{GraphNode, Transform};

    #[test]
    fn test_basic_builder_operations() {
        let mut builder = GraphBuilder::new();

        // Build: f(x) = x + 2.0
        let param = builder.add_parameter(0, Transform::Identity, false);
        let constant = builder.add_constant(2.0);
        let result = builder.add(param, constant);

        let graph = builder.build().unwrap();

        // Verify the graph structure
        assert_eq!(graph.len(), 3);
        assert_eq!(graph.parameter_nodes().len(), 1);

        // Verify topological order is computed
        assert_eq!(graph.topological_order().len(), 3);

        // Verify the result node dependencies
        let deps = graph.dependencies(result);
        assert!(deps.contains(&param));
        assert!(deps.contains(&constant));
    }

    #[test]
    fn test_constant_deduplication() {
        let mut builder = GraphBuilder::new();

        let const1 = builder.add_constant(3.0);
        let const2 = builder.add_constant(3.0);
        let const3 = builder.add_constant(2.71);

        // Same value should return same node ID
        assert_eq!(const1, const2);
        assert_ne!(const1, const3);

        let graph = builder.build().unwrap();
        assert_eq!(graph.len(), 2); // Only 2 unique constants
    }

    #[test]
    fn test_parameter_tracking() {
        let mut builder = GraphBuilder::new();

        let param0 = builder.add_parameter(0, Transform::Identity, false);
        let param1 = builder.add_parameter(1, Transform::Exp, false);

        assert_eq!(builder.get_parameter_node(0), Some(param0));
        assert_eq!(builder.get_parameter_node(1), Some(param1));
        assert_eq!(builder.get_parameter_node(2), None);
    }

    #[test]
    fn test_distribution_node() {
        let mut builder = GraphBuilder::new();

        let x = builder.add_constant(1.0);
        let mu = builder.add_constant(0.0);
        let sigma = builder.add_constant(1.0);

        let normal_node = builder.normal_log_pdf(x, mu, sigma);

        let graph = builder.build().unwrap();

        if let Some(GraphNode::Distribution {
            dist_type,
            x: x_node,
            params,
            ..
        }) = graph.get_node(normal_node)
        {
            assert_eq!(*dist_type, DistributionType::Normal);
            assert_eq!(*x_node, x);
            assert_eq!(params.len(), 2);
            assert!(params.contains(&mu));
            assert!(params.contains(&sigma));
        } else {
            panic!("Expected distribution node");
        }
    }

    #[test]
    fn test_complex_expression() {
        let mut builder = GraphBuilder::new();

        // Build: f(x, y) = log(x * y + 1.0)
        let x = builder.add_parameter(0, Transform::Identity, false);
        let y = builder.add_parameter(1, Transform::Identity, false);
        let one = builder.add_constant(1.0);

        let product = builder.mul(x, y);
        let sum = builder.add(product, one);
        let result = builder.log(sum);

        let graph = builder.build().unwrap();

        assert_eq!(graph.len(), 6); // x, y, 1.0, x*y, x*y+1, log(x*y+1)
        assert_eq!(graph.parameter_nodes().len(), 2);

        // Verify topological ordering
        let order = graph.topological_order();
        let result_pos = order.iter().position(|&id| id == result).unwrap();
        let sum_pos = order.iter().position(|&id| id == sum).unwrap();
        let product_pos = order.iter().position(|&id| id == product).unwrap();

        // Result should come after its dependencies
        assert!(result_pos > sum_pos);
        assert!(sum_pos > product_pos);
    }
}
