//! Constant folding optimization.
//!
//! This pass evaluates operations with constant inputs at compile time.

use super::OptimizationPass;
use crate::infrastructure::ir::{Graph, Node, NodeId, OpType};
use fxhash::FxHashMap;

/// Optimization pass that evaluates constant expressions at compile time.
///
/// For example, if we have Add(Constant(2.0), Constant(3.0)), this will
/// be replaced with Constant(5.0).
pub struct ConstantFoldingPass;

impl OptimizationPass for ConstantFoldingPass {
    fn name(&self) -> &'static str {
        "constant-folding"
    }

    fn priority(&self) -> i32 {
        3 // Run after major structural changes
    }

    fn apply(&self, graph: &mut Graph) -> bool {
        let mut changed = false;
        let mut const_cache = FxHashMap::default();

        // Collect nodes to process (avoid borrowing issues)
        let nodes: Vec<_> = graph.nodes().map(|(id, n)| (id, n.clone())).collect();

        // Evaluate all constants
        for (node_id, node) in nodes {
            if let Some(value) = self.try_evaluate_node(graph, node_id, &node, &mut const_cache) {
                // Replace operation with constant
                graph.update_node_in_place(node_id, Node::Constant(value));
                const_cache.insert(node_id, value);
                changed = true;
            }
        }

        changed
    }
}

impl ConstantFoldingPass {
    /// Try to evaluate a node to a constant value.
    fn try_evaluate_node(
        &self,
        graph: &Graph,
        node_id: NodeId,
        node: &Node,
        const_cache: &mut FxHashMap<NodeId, f64>,
    ) -> Option<f64> {
        // Check cache first
        if let Some(&value) = const_cache.get(&node_id) {
            return Some(value);
        }

        match node {
            Node::Constant(v) => {
                const_cache.insert(node_id, *v);
                Some(*v)
            }
            Node::Operation { op, inputs } => {
                // Try to evaluate all inputs as constants
                let const_inputs: Option<Vec<f64>> = inputs
                    .iter()
                    .map(|&id| self.get_constant_value(graph, id, const_cache))
                    .collect();

                if let Some(values) = const_inputs {
                    let result = self.evaluate_operation(op, &values)?;
                    const_cache.insert(node_id, result);
                    Some(result)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Get the constant value of a node if it exists.
    fn get_constant_value(
        &self,
        graph: &Graph,
        node_id: NodeId,
        const_cache: &mut FxHashMap<NodeId, f64>,
    ) -> Option<f64> {
        if let Some(&value) = const_cache.get(&node_id) {
            return Some(value);
        }

        if let Some(node) = graph.get_node(node_id) {
            self.try_evaluate_node(graph, node_id, node, const_cache)
        } else {
            None
        }
    }

    /// Evaluate an operation with constant inputs.
    fn evaluate_operation(&self, op: &OpType, inputs: &[f64]) -> Option<f64> {
        match (op, inputs) {
            // Unary operations
            (OpType::Neg, &[x]) => Some(-x),
            (OpType::Abs, &[x]) => Some(x.abs()),
            (OpType::Exp, &[x]) => Some(x.exp()),
            (OpType::Exp2, &[x]) => Some(x.exp2()),
            (OpType::ExpM1, &[x]) => Some(x.exp_m1()),
            (OpType::Log, &[x]) if x > 0.0 => Some(x.ln()),
            (OpType::Log2, &[x]) if x > 0.0 => Some(x.log2()),
            (OpType::Log10, &[x]) if x > 0.0 => Some(x.log10()),
            (OpType::Ln1p, &[x]) if x > -1.0 => Some(x.ln_1p()),
            (OpType::Sqrt, &[x]) if x >= 0.0 => Some(x.sqrt()),
            (OpType::Cbrt, &[x]) => Some(x.cbrt()),
            (OpType::Inv, &[x]) if x != 0.0 => Some(1.0 / x),
            (OpType::Signum, &[x]) => Some(if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }),
            (OpType::Sin, &[x]) => Some(x.sin()),
            (OpType::Cos, &[x]) => Some(x.cos()),
            (OpType::Tan, &[x]) => Some(x.tan()),
            (OpType::Sinh, &[x]) => Some(x.sinh()),
            (OpType::Cosh, &[x]) => Some(x.cosh()),
            (OpType::Tanh, &[x]) => Some(x.tanh()),
            (OpType::Floor, &[x]) => Some(x.floor()),
            (OpType::Ceil, &[x]) => Some(x.ceil()),
            (OpType::Round, &[x]) => Some(x.round()),
            (OpType::Trunc, &[x]) => Some(x.trunc()),
            (OpType::Fract, &[x]) => Some(x.fract()),
            (OpType::Sigmoid, &[x]) => Some(1.0 / (1.0 + (-x).exp())),

            // Binary operations
            (OpType::Add, &[x, y]) => Some(x + y),
            (OpType::Sub, &[x, y]) => Some(x - y),
            (OpType::Mul, &[x, y]) => Some(x * y),
            (OpType::Div, &[x, y]) if y != 0.0 => Some(x / y),
            (OpType::Pow, &[x, y]) => Some(x.powf(y)),
            (OpType::Max, &[x, y]) => Some(x.max(y)),
            (OpType::Min, &[x, y]) => Some(x.min(y)),
            (OpType::Atan2, &[y, x]) => Some(y.atan2(x)),
            (OpType::Copysign, &[x, y]) => Some(x.copysign(y)),

            // Ternary operations
            (OpType::MulAdd, &[x, y, z]) => Some(x.mul_add(y, z)),

            _ => None, // Can't evaluate or invalid inputs
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::GraphBuilder;

    #[test]
    fn test_simple_constant_folding() {
        let mut builder = GraphBuilder::new();

        // Create 2 + 3
        let a = builder.add_constant(2.0);
        let b = builder.add_constant(3.0);
        let sum = builder.add_operation(OpType::Add, vec![a, b]);
        builder.mark_as_direct_output(sum);

        let mut graph = builder.build().unwrap();

        // Apply optimization
        let pass = ConstantFoldingPass;
        let changed = pass.apply(&mut graph);
        assert!(changed, "Should fold constants");

        // The sum node should now be a constant
        match graph.get_node(sum) {
            Some(Node::Constant(v)) => {
                assert_eq!(*v, 5.0, "2 + 3 should equal 5");
            }
            _ => panic!("Sum should be folded to constant"),
        }
    }

    #[test]
    fn test_nested_constant_folding() {
        let mut builder = GraphBuilder::new();

        // Create (2 + 3) * 4
        let a = builder.add_constant(2.0);
        let b = builder.add_constant(3.0);
        let sum = builder.add_operation(OpType::Add, vec![a, b]);
        let c = builder.add_constant(4.0);
        let product = builder.add_operation(OpType::Mul, vec![sum, c]);
        builder.mark_as_direct_output(product);

        let mut graph = builder.build().unwrap();

        // Apply optimization
        let pass = ConstantFoldingPass;
        let changed = pass.apply(&mut graph);
        assert!(changed, "Should fold constants");

        // Both operations should be folded
        match graph.get_node(product) {
            Some(Node::Constant(v)) => {
                assert_eq!(*v, 20.0, "(2 + 3) * 4 should equal 20");
            }
            _ => panic!("Product should be folded to constant"),
        }
    }

    #[test]
    fn test_partial_constant_folding() {
        let mut builder = GraphBuilder::new();

        // Create param + (2 + 3)
        let param = builder.add_parameter(0, crate::infrastructure::ir::Constraint::Unconstrained);
        let a = builder.add_constant(2.0);
        let b = builder.add_constant(3.0);
        let const_sum = builder.add_operation(OpType::Add, vec![a, b]);
        let final_sum = builder.add_operation(OpType::Add, vec![param, const_sum]);
        builder.mark_as_direct_output(final_sum);

        let mut graph = builder.build().unwrap();

        // Apply optimization
        let pass = ConstantFoldingPass;
        let changed = pass.apply(&mut graph);
        assert!(changed, "Should fold constants");

        // The const_sum should be folded but not the final sum
        match graph.get_node(const_sum) {
            Some(Node::Constant(v)) => {
                assert_eq!(*v, 5.0, "2 + 3 should be folded to 5");
            }
            _ => panic!("Constant sum should be folded"),
        }

        // Final sum should still be an operation
        assert!(matches!(
            graph.get_node(final_sum),
            Some(Node::Operation { op: OpType::Add, .. })
        ));
    }
}
