//! Pattern-based algebraic simplification rules.
//!
//! This module defines common algebraic patterns like x+0→x, x*1→x, etc.

use super::rewriter::apply_rewrite;
use crate::infrastructure::ir::{Expr, ExprId, Graph};
use fxhash::FxHashMap;

/// Apply all algebraic simplification patterns to the graph.
pub fn simplify_patterns(graph: &mut Graph) -> bool {
    let mut changed = false;
    let mut replacements = FxHashMap::default();

    // First pass: identify simplifications
    let nodes: Vec<_> = graph.nodes().map(|(id, n)| (id, n.clone())).collect();

    for (node_id, expr) in nodes {
        // Skip constants, parameters, and random variables
        if matches!(
            expr,
            Expr::Constant(_) | Expr::Parameter { .. } | Expr::RandomVariable { .. }
        ) {
            continue;
        }

        let inputs = graph.get_inputs(node_id);
        if let Some(simplified) = simplify_computation(graph, &expr, inputs)
            && simplified != node_id
        {
            replacements.insert(node_id, simplified);
            tracing::trace!("Simplifying {:?} operation at {:?} to {:?}", expr, node_id, simplified);
        }
    }

    // Second pass: apply replacements using the rewriter
    for (old_node, new_node) in replacements {
        // Use apply_rewrite instead of custom replacement logic
        apply_rewrite(graph, old_node, new_node);
        changed = true;
    }

    if changed {
        tracing::info!("Algebraic simplification applied patterns");
    }

    changed
}

/// Try to simplify a single computation.
fn simplify_computation(graph: &Graph, expr: &Expr, inputs: &[ExprId]) -> Option<ExprId> {
    // Pattern match on specific operations we can simplify
    match expr {
        Expr::Add => simplify_addition(graph, inputs),
        Expr::Mul => simplify_multiplication(graph, inputs),
        Expr::Sub => simplify_subtraction(graph, inputs),
        Expr::Div => simplify_division(graph, inputs),
        Expr::Pow => simplify_power(graph, inputs),
        Expr::Log => simplify_logarithm(graph, inputs),
        Expr::Exp => simplify_exponential(graph, inputs),
        Expr::Neg => simplify_negation(graph, inputs),
        Expr::Sqrt => simplify_sqrt(graph, inputs),
        _ => None,
    }
}

/// Simplify addition: x+0→x, 0+x→x
fn simplify_addition(graph: &Graph, inputs: &[ExprId]) -> Option<ExprId> {
    if inputs.len() != 2 {
        return None;
    }

    let (a, b) = (inputs[0], inputs[1]);

    // Check if either operand is zero
    if is_zero(graph, a) {
        return Some(b); // 0 + x → x
    }
    if is_zero(graph, b) {
        return Some(a); // x + 0 → x
    }

    None
}

/// Simplify multiplication: x*1→x, 1*x→x, x*0→0, 0*x→0
fn simplify_multiplication(graph: &Graph, inputs: &[ExprId]) -> Option<ExprId> {
    if inputs.len() != 2 {
        return None;
    }

    let (a, b) = (inputs[0], inputs[1]);

    // Check for multiplication by one
    if is_one(graph, a) {
        return Some(b); // 1 * x → x
    }
    if is_one(graph, b) {
        return Some(a); // x * 1 → x
    }

    // Check for multiplication by zero
    if is_zero(graph, a) {
        return Some(a); // 0 * x → 0
    }
    if is_zero(graph, b) {
        return Some(b); // x * 0 → 0
    }

    None
}

/// Simplify subtraction: x-0→x, x-x→0, 0-x→-x
fn simplify_subtraction(graph: &Graph, inputs: &[ExprId]) -> Option<ExprId> {
    if inputs.len() != 2 {
        return None;
    }

    let (a, b) = (inputs[0], inputs[1]);

    // x - 0 → x
    if is_zero(graph, b) {
        return Some(a);
    }

    // x - x → 0 (need to create zero constant)
    if a == b {
        // Can't create new nodes in immutable graph
        return None;
    }

    // 0 - x → -x (would need to create negation)
    if is_zero(graph, a) {
        // Can't create new nodes in immutable graph
        return None;
    }

    None
}

/// Simplify division: x/1→x, 0/x→0, x/x→1
fn simplify_division(graph: &Graph, inputs: &[ExprId]) -> Option<ExprId> {
    if inputs.len() != 2 {
        return None;
    }

    let (a, b) = (inputs[0], inputs[1]);

    // x / 1 → x
    if is_one(graph, b) {
        return Some(a);
    }

    // 0 / x → 0 (assuming x ≠ 0)
    if is_zero(graph, a) && !is_zero(graph, b) {
        return Some(a);
    }

    // x / x → 1 (would need to create one constant)
    if a == b && !is_zero(graph, a) {
        // Can't create new nodes in immutable graph
        return None;
    }

    None
}

/// Simplify power: x^0→1, x^1→x, 1^x→1, 0^x→0 (for x>0)
fn simplify_power(graph: &Graph, inputs: &[ExprId]) -> Option<ExprId> {
    if inputs.len() != 2 {
        return None;
    }

    let (base, exp) = (inputs[0], inputs[1]);

    // x^1 → x
    if is_one(graph, exp) {
        return Some(base);
    }

    // 1^x → 1
    if is_one(graph, base) {
        return Some(base);
    }

    // 0^x → 0 (assuming x > 0)
    if is_zero(graph, base) && !is_zero(graph, exp) {
        return Some(base);
    }

    // x^0 → 1 and other cases need new constants
    None
}

/// Simplify logarithm: log(1)→0, log(exp(x))→x
fn simplify_logarithm(graph: &Graph, inputs: &[ExprId]) -> Option<ExprId> {
    if inputs.len() != 1 {
        return None;
    }

    let arg = inputs[0];

    // log(exp(x)) → x
    if matches!(graph.get_expr(arg), Some(Expr::Exp)) {
        let inputs = graph.get_inputs(arg);
        if inputs.len() == 1 {
            return Some(inputs[0]);
        }
    }

    // log(1) → 0 needs new constant
    None
}

/// Simplify exponential: exp(0)→1, exp(log(x))→x
fn simplify_exponential(graph: &Graph, inputs: &[ExprId]) -> Option<ExprId> {
    if inputs.len() != 1 {
        return None;
    }

    let arg = inputs[0];

    // exp(log(x)) → x
    if matches!(graph.get_expr(arg), Some(Expr::Log)) {
        let inputs = graph.get_inputs(arg);
        if inputs.len() == 1 {
            return Some(inputs[0]);
        }
    }

    // exp(0) → 1 needs new constant
    None
}

/// Simplify negation: -(-x)→x, -(0)→0
fn simplify_negation(graph: &Graph, inputs: &[ExprId]) -> Option<ExprId> {
    if inputs.len() != 1 {
        return None;
    }

    let arg = inputs[0];

    // -(0) → 0
    if is_zero(graph, arg) {
        return Some(arg);
    }

    // -(-x) → x
    if matches!(graph.get_expr(arg), Some(Expr::Neg)) {
        let inputs = graph.get_inputs(arg);
        if inputs.len() == 1 {
            return Some(inputs[0]);
        }
    }

    None
}

/// Simplify sqrt: sqrt(x^2)→|x| (approximately x for positive x), sqrt(0)→0, sqrt(1)→1
fn simplify_sqrt(graph: &Graph, inputs: &[ExprId]) -> Option<ExprId> {
    if inputs.len() != 1 {
        return None;
    }

    let arg = inputs[0];

    // sqrt(0) → 0
    if is_zero(graph, arg) {
        return Some(arg);
    }

    // sqrt(1) → 1
    if is_one(graph, arg) {
        return Some(arg);
    }

    // sqrt(x^2) → |x| (we assume x is positive in many contexts)
    if matches!(graph.get_expr(arg), Some(Expr::Mul)) {
        let inputs = graph.get_inputs(arg);
        if inputs.len() == 2 && inputs[0] == inputs[1] {
            // This is x*x = x^2
            // Return x (assuming positive)
            return Some(inputs[0]);
        }
    }

    None
}

// Helper functions

fn is_zero(graph: &Graph, node: ExprId) -> bool {
    matches!(graph.get_expr(node), Some(Expr::Constant(v)) if *v == 0.0)
}

fn is_one(graph: &Graph, node: ExprId) -> bool {
    matches!(graph.get_expr(node), Some(Expr::Constant(v)) if *v == 1.0)
}
