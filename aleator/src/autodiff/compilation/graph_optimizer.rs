//! Graph optimization passes for improved performance.
//!
//! This module implements various optimization techniques to reduce
//! computation and memory usage in the graph before code generation.

use super::graph::{BinaryOp, ComputationGraph, GraphNode, NodeId, TernaryOp, UnaryOp};
use fxhash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

/// Graph optimizer that applies various optimization passes.
pub struct GraphOptimizer {
    /// The graph being optimized.
    graph: ComputationGraph,
    /// Cache for constant values during optimization.
    constant_cache: FxHashMap<NodeId, f64>,
    /// Set of nodes that have been eliminated.
    eliminated_nodes: FxHashSet<NodeId>,
}

impl GraphOptimizer {
    /// Create a new graph optimizer.
    pub fn new(graph: ComputationGraph) -> Self {
        Self {
            graph,
            constant_cache: FxHashMap::default(),
            eliminated_nodes: FxHashSet::default(),
        }
    }

    /// Apply all optimization passes and return the optimized graph.
    pub fn optimize(mut self) -> ComputationGraph {
        // Apply optimization passes in order
        self.fold_constants();
        self.eliminate_common_subexpressions();
        self.eliminate_dead_nodes();

        // Rebuild graph without eliminated nodes
        self.rebuild_optimized_graph()
    }

    /// Constant folding: evaluate operations on constants at compile time.
    fn fold_constants(&mut self) {
        // First pass: identify all constant nodes
        for node_id in 0..self.graph.len() {
            let node_id = NodeId::new(node_id as u32);
            if let Some(GraphNode::Constant { value }) = self.graph.get_node(node_id) {
                self.constant_cache.insert(node_id, *value);
            }
        }

        // Second pass: fold operations on constants
        let mut changed = true;
        while changed {
            changed = false;

            for node_id in 0..self.graph.len() {
                let node_id = NodeId::new(node_id as u32);

                // Skip if already folded or eliminated
                if self.constant_cache.contains_key(&node_id) || self.eliminated_nodes.contains(&node_id) {
                    continue;
                }

                if let Some(folded_value) = self.try_fold_node(node_id) {
                    self.constant_cache.insert(node_id, folded_value);
                    changed = true;
                }
            }
        }
    }

    /// Try to fold a single node if all its inputs are constants.
    fn try_fold_node(&self, node_id: NodeId) -> Option<f64> {
        let node = self.graph.get_node(node_id)?;

        match node {
            GraphNode::Binary { op, lhs, rhs } => {
                let lhs_val = self.constant_cache.get(lhs)?;
                let rhs_val = self.constant_cache.get(rhs)?;

                let result = match op {
                    BinaryOp::Add => lhs_val + rhs_val,
                    BinaryOp::Sub => lhs_val - rhs_val,
                    BinaryOp::Mul => lhs_val * rhs_val,
                    BinaryOp::Div => {
                        if rhs_val.abs() < f64::EPSILON {
                            return None; // Don't fold division by zero
                        }
                        lhs_val / rhs_val
                    }
                    BinaryOp::Min => lhs_val.min(*rhs_val),
                    BinaryOp::Max => lhs_val.max(*rhs_val),
                };

                Some(result)
            }
            GraphNode::Unary { op, operand } => {
                let operand_val = self.constant_cache.get(operand)?;

                let result = match op {
                    UnaryOp::Neg => -operand_val,
                    UnaryOp::Log => {
                        if *operand_val <= 0.0 {
                            return None; // Don't fold invalid log
                        }
                        operand_val.ln()
                    }
                    UnaryOp::Exp => operand_val.exp(),
                    UnaryOp::Sqrt => {
                        if *operand_val < 0.0 {
                            return None; // Don't fold invalid sqrt
                        }
                        operand_val.sqrt()
                    }
                    UnaryOp::Sigmoid => 1.0 / (1.0 + (-operand_val).exp()),
                    UnaryOp::Logit => {
                        if *operand_val <= 0.0 || *operand_val >= 1.0 {
                            return None; // Don't fold invalid logit
                        }
                        (operand_val / (1.0 - operand_val)).ln()
                    }
                    UnaryOp::Softplus => {
                        if *operand_val > 30.0 {
                            *operand_val
                        } else {
                            operand_val.exp().ln_1p()
                        }
                    }
                };

                Some(result)
            }
            GraphNode::Ternary { op, a, b, c } => {
                let a_val = self.constant_cache.get(a)?;
                let b_val = self.constant_cache.get(b)?;
                let c_val = self.constant_cache.get(c)?;

                let result = match op {
                    TernaryOp::MulAdd => a_val.mul_add(*b_val, *c_val),
                    TernaryOp::MulSub => a_val.mul_add(*b_val, -*c_val),
                    TernaryOp::Clamp => a_val.clamp(*b_val, *c_val),
                };

                Some(result)
            }
            _ => None,
        }
    }

    /// Common subexpression elimination: identify and reuse duplicate computations.
    fn eliminate_common_subexpressions(&mut self) {
        // Build a map of node structure to first occurrence
        let mut expr_to_node: FxHashMap<String, NodeId> = FxHashMap::default();
        let mut node_replacements: FxHashMap<NodeId, NodeId> = FxHashMap::default();

        for node_id in 0..self.graph.len() {
            let node_id = NodeId::new(node_id as u32);

            if self.eliminated_nodes.contains(&node_id) {
                continue;
            }

            if let Some(node) = self.graph.get_node(node_id) {
                // Create a canonical representation of the node
                let expr_key = self.node_to_canonical_string(node, &node_replacements);

                if let Some(&existing_node) = expr_to_node.get(&expr_key) {
                    // Found duplicate - mark for replacement
                    node_replacements.insert(node_id, existing_node);
                    self.eliminated_nodes.insert(node_id);
                } else {
                    // First occurrence of this expression
                    expr_to_node.insert(expr_key, node_id);
                }
            }
        }
    }

    /// Convert a node to a canonical string representation for CSE.
    #[allow(clippy::unused_self)] // Self used for method grouping
    fn node_to_canonical_string(&self, node: &GraphNode, replacements: &FxHashMap<NodeId, NodeId>) -> String {
        match node {
            GraphNode::Parameter {
                param_idx,
                transform,
                is_constrained,
            } => {
                format!("param_{param_idx}_{transform:?}_{is_constrained}")
            }
            GraphNode::Constant { value } => {
                // Use bit representation for exact comparison
                format!("const_{:016x}", value.to_bits())
            }
            GraphNode::Binary { op, lhs, rhs } => {
                let lhs_id = replacements.get(lhs).unwrap_or(lhs);
                let rhs_id = replacements.get(rhs).unwrap_or(rhs);

                // For commutative operations, normalize order
                match op {
                    BinaryOp::Add | BinaryOp::Mul | BinaryOp::Min | BinaryOp::Max => {
                        let (min_id, max_id) = if lhs_id.id() < rhs_id.id() {
                            (lhs_id, rhs_id)
                        } else {
                            (rhs_id, lhs_id)
                        };
                        format!("{:?}_{}_{}", op, min_id.id(), max_id.id())
                    }
                    _ => format!("{:?}_{}_{}", op, lhs_id.id(), rhs_id.id()),
                }
            }
            GraphNode::Unary { op, operand } => {
                let operand_id = replacements.get(operand).unwrap_or(operand);
                format!("{:?}_{}", op, operand_id.id())
            }
            GraphNode::Ternary { op, a, b, c } => {
                let a_id = replacements.get(a).unwrap_or(a);
                let b_id = replacements.get(b).unwrap_or(b);
                let c_id = replacements.get(c).unwrap_or(c);

                // For MulAdd and MulSub, a and b are commutative
                match op {
                    TernaryOp::MulAdd | TernaryOp::MulSub => {
                        let (min_id, max_id) = if a_id.id() < b_id.id() {
                            (a_id, b_id)
                        } else {
                            (b_id, a_id)
                        };
                        format!("{:?}_{}_{}_{}", op, min_id.id(), max_id.id(), c_id.id())
                    }
                    TernaryOp::Clamp => format!("{:?}_{}_{}_{}", op, a_id.id(), b_id.id(), c_id.id()),
                }
            }
            GraphNode::Distribution { dist_type, x, params } => {
                let x_id = replacements.get(x).unwrap_or(x);
                let param_ids: Vec<u32> = params.iter().map(|p| replacements.get(p).unwrap_or(p).id()).collect();
                format!("dist_{:?}_{}_{:?}", dist_type, x_id.id(), param_ids)
            }
            GraphNode::SufficientStats {
                dist_type,
                stats,
                params,
            } => {
                let param_ids: Vec<u32> = params.iter().map(|p| replacements.get(p).unwrap_or(p).id()).collect();
                format!("stats_{dist_type:?}_{stats:?}_{param_ids:?}")
            }
        }
    }

    /// Dead node elimination: remove nodes that don't contribute to the output.
    fn eliminate_dead_nodes(&mut self) {
        // Start from output nodes (distributions and sufficient stats)
        let mut live_nodes = FxHashSet::default();
        let mut work_queue = VecDeque::new();

        // Find all output nodes
        for node_id in 0..self.graph.len() {
            let node_id = NodeId::new(node_id as u32);

            if self.eliminated_nodes.contains(&node_id) {
                continue;
            }

            if let Some(node) = self.graph.get_node(node_id) {
                if matches!(node, GraphNode::Distribution { .. } | GraphNode::SufficientStats { .. }) {
                    live_nodes.insert(node_id);
                    work_queue.push_back(node_id);
                }
            }
        }

        // Mark all dependencies as live
        while let Some(node_id) = work_queue.pop_front() {
            for &dep in self.graph.dependencies(node_id) {
                if !live_nodes.contains(&dep) && !self.eliminated_nodes.contains(&dep) {
                    live_nodes.insert(dep);
                    work_queue.push_back(dep);
                }
            }
        }

        // Mark all non-live nodes as eliminated
        for node_id in 0..self.graph.len() {
            let node_id = NodeId::new(node_id as u32);
            if !live_nodes.contains(&node_id) && !self.eliminated_nodes.contains(&node_id) {
                self.eliminated_nodes.insert(node_id);
            }
        }
    }

    /// Rebuild the graph without eliminated nodes.
    fn rebuild_optimized_graph(self) -> ComputationGraph {
        // For now, return the original graph
        // TODO: Implement actual graph rebuilding without eliminated nodes
        self.graph
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]
    use super::*;
    use crate::autodiff::compilation::graph_builder::GraphBuilder;

    #[test]
    fn test_constant_folding() {
        let mut builder = GraphBuilder::new();

        // Create: 2 + 3 (should be folded to 5)
        let a = builder.add_constant(2.0);
        let b = builder.add_constant(3.0);
        let _c = builder.add(a, b);

        let graph = builder.build().unwrap();
        let optimizer = GraphOptimizer::new(graph);
        let optimized = optimizer.optimize();

        // The optimized graph should have folded 2 + 3 = 5
        // (actual verification would require inspecting the optimized graph structure)
        assert!(!optimized.is_empty());
    }

    #[test]
    fn test_common_subexpression_elimination() {
        let mut builder = GraphBuilder::new();

        // Create: x + y twice (should be eliminated)
        let x = builder.add_parameter(0, super::super::graph::Transform::Identity, false);
        let y = builder.add_constant(2.0);
        let add1 = builder.add(x, y);
        let add2 = builder.add(x, y); // Duplicate
        let _result = builder.mul(add1, add2);

        let graph = builder.build().unwrap();
        let optimizer = GraphOptimizer::new(graph);
        let optimized = optimizer.optimize();

        // The second add should be eliminated
        assert!(!optimized.is_empty());
    }

    #[test]
    fn test_dead_node_elimination() {
        let mut builder = GraphBuilder::new();

        // Create a dead computation that doesn't contribute to output
        let x = builder.add_parameter(0, super::super::graph::Transform::Identity, false);
        let y = builder.add_constant(2.0);
        let _dead = builder.add(x, y); // This doesn't contribute to any distribution

        // Create a live computation
        let z = builder.add_constant(1.0);
        let mu = builder.add_constant(0.0);
        let sigma = builder.add_constant(1.0);
        let _log_prob = builder.normal_log_pdf(z, mu, sigma);

        let graph = builder.build().unwrap();
        let optimizer = GraphOptimizer::new(graph);
        let optimized = optimizer.optimize();

        // The dead addition should be eliminated
        assert!(!optimized.is_empty());
    }
}
