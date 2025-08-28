//! Constant folding optimization.
//!
//! This pass evaluates operations with constant inputs at compile time.

use super::OptimizationPass;
use crate::infrastructure::ir::{Expr, ExprId, Graph};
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
        let node_ids: Vec<_> = graph.nodes().map(|(id, _)| id).collect();

        // Evaluate all constants
        for node_id in node_ids {
            if let Some(value) = self.try_evaluate_node(graph, node_id, &mut const_cache) {
                // Replace operation with constant
                graph.update_expr_in_place(node_id, Expr::Constant(value), vec![]);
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
        node_id: ExprId,
        const_cache: &mut FxHashMap<ExprId, f64>,
    ) -> Option<f64> {
        // Check cache first
        if let Some(&value) = const_cache.get(&node_id) {
            return Some(value);
        }

        let expr = graph.get_expr(node_id)?;

        match expr {
            Expr::Constant(v) => {
                const_cache.insert(node_id, *v);
                Some(*v)
            }
            _ => {
                let inputs = graph.get_inputs(node_id);

                // Try to evaluate all inputs as constants
                let const_inputs: Option<Vec<f64>> = inputs
                    .iter()
                    .map(|&id| self.get_constant_value(graph, id, const_cache))
                    .collect();

                if let Some(values) = const_inputs {
                    let result = self.evaluate_expression(expr, &values)?;
                    const_cache.insert(node_id, result);
                    Some(result)
                } else {
                    None
                }
            }
        }
    }

    /// Get the constant value of a node if it exists.
    fn get_constant_value(
        &self,
        graph: &Graph,
        node_id: ExprId,
        const_cache: &mut FxHashMap<ExprId, f64>,
    ) -> Option<f64> {
        if let Some(&value) = const_cache.get(&node_id) {
            return Some(value);
        }

        self.try_evaluate_node(graph, node_id, const_cache)
    }

    /// Evaluate an expression with constant inputs.
    fn evaluate_expression(&self, expr: &Expr, inputs: &[f64]) -> Option<f64> {
        match (expr, inputs) {
            // Unary operations
            (Expr::Neg, &[x]) => Some(-x),
            (Expr::Abs, &[x]) => Some(x.abs()),
            (Expr::Exp, &[x]) => Some(x.exp()),
            (Expr::Exp2, &[x]) => Some(x.exp2()),
            (Expr::ExpM1, &[x]) => Some(x.exp_m1()),
            (Expr::Log, &[x]) if x > 0.0 => Some(x.ln()),
            (Expr::Log2, &[x]) if x > 0.0 => Some(x.log2()),
            (Expr::Log10, &[x]) if x > 0.0 => Some(x.log10()),
            (Expr::Ln1p, &[x]) if x > -1.0 => Some(x.ln_1p()),
            (Expr::Sqrt, &[x]) if x >= 0.0 => Some(x.sqrt()),
            (Expr::Cbrt, &[x]) => Some(x.cbrt()),
            (Expr::Inv, &[x]) if x != 0.0 => Some(1.0 / x),
            (Expr::Signum, &[x]) => Some(if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }),
            (Expr::Sin, &[x]) => Some(x.sin()),
            (Expr::Cos, &[x]) => Some(x.cos()),
            (Expr::Tan, &[x]) => Some(x.tan()),
            (Expr::Sinh, &[x]) => Some(x.sinh()),
            (Expr::Cosh, &[x]) => Some(x.cosh()),
            (Expr::Tanh, &[x]) => Some(x.tanh()),
            (Expr::Floor, &[x]) => Some(x.floor()),
            (Expr::Ceil, &[x]) => Some(x.ceil()),
            (Expr::Round, &[x]) => Some(x.round()),
            (Expr::Trunc, &[x]) => Some(x.trunc()),
            (Expr::Fract, &[x]) => Some(x.fract()),
            (Expr::Sigmoid, &[x]) => Some(1.0 / (1.0 + (-x).exp())),

            // Binary operations
            (Expr::Add, &[x, y]) => Some(x + y),
            (Expr::Sub, &[x, y]) => Some(x - y),
            (Expr::Mul, &[x, y]) => Some(x * y),
            (Expr::Div, &[x, y]) if y != 0.0 => Some(x / y),
            (Expr::Pow, &[x, y]) => Some(x.powf(y)),
            (Expr::Max, &[x, y]) => Some(x.max(y)),
            (Expr::Min, &[x, y]) => Some(x.min(y)),
            (Expr::Atan2, &[y, x]) => Some(y.atan2(x)),
            (Expr::Copysign, &[x, y]) => Some(x.copysign(y)),

            // Ternary operations
            (Expr::MulAdd, &[x, y, z]) => Some(x.mul_add(y, z)),

            _ => None, // Can't evaluate or invalid inputs
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{Constraint, GraphBuilder};

    #[test]
    fn test_simple_constant_folding() {
        let mut builder = GraphBuilder::new();

        // Create 2 + 3
        let a = builder.add_expression(Expr::Constant(2.0), vec![]);
        let b = builder.add_expression(Expr::Constant(3.0), vec![]);
        let sum = builder.add_expression(Expr::Add, vec![a, b]);
        builder.mark_as_direct_output(sum);

        let mut graph = builder.build().unwrap();

        // Apply optimization
        let pass = ConstantFoldingPass;
        let changed = pass.apply(&mut graph);
        assert!(changed, "Should fold constants");

        // The sum node should now be a constant
        match graph.get_node(sum) {
            Some(Expr::Constant(v)) => {
                assert_eq!(*v, 5.0, "2 + 3 should equal 5");
            }
            _ => panic!("Sum should be folded to constant"),
        }
    }

    #[test]
    fn test_nested_constant_folding() {
        let mut builder = GraphBuilder::new();

        // Create (2 + 3) * 4
        let a = builder.add_expression(Expr::Constant(2.0), vec![]);
        let b = builder.add_expression(Expr::Constant(3.0), vec![]);
        let sum = builder.add_expression(Expr::Add, vec![a, b]);
        let c = builder.add_expression(Expr::Constant(4.0), vec![]);
        let product = builder.add_expression(Expr::Mul, vec![sum, c]);
        builder.mark_as_direct_output(product);

        let mut graph = builder.build().unwrap();

        // Apply optimization
        let pass = ConstantFoldingPass;
        let changed = pass.apply(&mut graph);
        assert!(changed, "Should fold constants");

        // Both operations should be folded
        match graph.get_node(product) {
            Some(Expr::Constant(v)) => {
                assert_eq!(*v, 20.0, "(2 + 3) * 4 should equal 20");
            }
            _ => panic!("Product should be folded to constant"),
        }
    }

    #[test]
    fn test_partial_constant_folding() {
        let mut builder = GraphBuilder::new();

        // Create param + (2 + 3)
        let param = builder.add_expression(
            Expr::Parameter {
                index: 0,
                constraint: Constraint::Unconstrained,
            },
            vec![],
        );
        let a = builder.add_expression(Expr::Constant(2.0), vec![]);
        let b = builder.add_expression(Expr::Constant(3.0), vec![]);
        let const_sum = builder.add_expression(Expr::Add, vec![a, b]);
        let final_sum = builder.add_expression(Expr::Add, vec![param, const_sum]);
        builder.mark_as_direct_output(final_sum);

        let mut graph = builder.build().unwrap();

        // Apply optimization
        let pass = ConstantFoldingPass;
        let changed = pass.apply(&mut graph);
        assert!(changed, "Should fold constants");

        // The const_sum should be folded but not the final sum
        match graph.get_expr(const_sum) {
            Some(Expr::Constant(v)) => {
                assert_eq!(*v, 5.0, "2 + 3 should be folded to 5");
            }
            _ => panic!("Constant sum should be folded"),
        }

        // Final sum should still be an operation
        assert!(matches!(graph.get_expr(final_sum), Some(Expr::Add)));
    }
}
