//! Constant folding optimization.
//!
//! This pass evaluates operations with constant inputs at compile time.

use super::OptimizationPass;
use crate::infrastructure::ir::{Expr, Graph, MathOp, Node, NodeId, OpType};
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
            Node::Computation { expression, inputs } => {
                // Try to evaluate all inputs as constants
                let const_inputs: Option<Vec<f64>> = inputs
                    .iter()
                    .map(|&id| self.get_constant_value(graph, id, const_cache))
                    .collect();

                if let Some(values) = const_inputs {
                    let result = self.evaluate_expression(expression, &values)?;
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

    /// Evaluate an expression with constant inputs.
    fn evaluate_expression(&self, computation: &Expr, inputs: &[f64]) -> Option<f64> {
        // Only evaluate math operations
        let Expr::Math(math_op) = computation else {
            return None;
        };

        match (math_op, inputs) {
            // Unary operations
            (MathOp::Neg, &[x]) => Some(-x),
            (MathOp::Abs, &[x]) => Some(x.abs()),
            (MathOp::Exp, &[x]) => Some(x.exp()),
            (MathOp::Exp2, &[x]) => Some(x.exp2()),
            (MathOp::ExpM1, &[x]) => Some(x.exp_m1()),
            (MathOp::Log, &[x]) if x > 0.0 => Some(x.ln()),
            (MathOp::Log2, &[x]) if x > 0.0 => Some(x.log2()),
            (MathOp::Log10, &[x]) if x > 0.0 => Some(x.log10()),
            (MathOp::Ln1p, &[x]) if x > -1.0 => Some(x.ln_1p()),
            (MathOp::Sqrt, &[x]) if x >= 0.0 => Some(x.sqrt()),
            (MathOp::Cbrt, &[x]) => Some(x.cbrt()),
            (MathOp::Inv, &[x]) if x != 0.0 => Some(1.0 / x),
            (MathOp::Signum, &[x]) => Some(if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }),
            (MathOp::Sin, &[x]) => Some(x.sin()),
            (MathOp::Cos, &[x]) => Some(x.cos()),
            (MathOp::Tan, &[x]) => Some(x.tan()),
            (MathOp::Sinh, &[x]) => Some(x.sinh()),
            (MathOp::Cosh, &[x]) => Some(x.cosh()),
            (MathOp::Tanh, &[x]) => Some(x.tanh()),
            (MathOp::Floor, &[x]) => Some(x.floor()),
            (MathOp::Ceil, &[x]) => Some(x.ceil()),
            (MathOp::Round, &[x]) => Some(x.round()),
            (MathOp::Trunc, &[x]) => Some(x.trunc()),
            (MathOp::Fract, &[x]) => Some(x.fract()),
            (MathOp::Sigmoid, &[x]) => Some(1.0 / (1.0 + (-x).exp())),

            // Binary operations
            (MathOp::Add, &[x, y]) => Some(x + y),
            (MathOp::Sub, &[x, y]) => Some(x - y),
            (MathOp::Mul, &[x, y]) => Some(x * y),
            (MathOp::Div, &[x, y]) if y != 0.0 => Some(x / y),
            (MathOp::Pow, &[x, y]) => Some(x.powf(y)),
            (MathOp::Max, &[x, y]) => Some(x.max(y)),
            (MathOp::Min, &[x, y]) => Some(x.min(y)),
            (MathOp::Atan2, &[y, x]) => Some(y.atan2(x)),
            (MathOp::Copysign, &[x, y]) => Some(x.copysign(y)),

            // Ternary operations
            (MathOp::MulAdd, &[x, y, z]) => Some(x.mul_add(y, z)),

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
        let sum = builder.add_expression(OpType::Add, vec![a, b]);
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
        let sum = builder.add_expression(OpType::Add, vec![a, b]);
        let c = builder.add_constant(4.0);
        let product = builder.add_expression(OpType::Mul, vec![sum, c]);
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
        let const_sum = builder.add_expression(OpType::Add, vec![a, b]);
        let final_sum = builder.add_expression(OpType::Add, vec![param, const_sum]);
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
            Some(Node::Computation {
                expression: Expr::Math(MathOp::Add),
                ..
            })
        ));
    }
}
