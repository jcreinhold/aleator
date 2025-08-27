//! Pattern-based algebraic simplification rules.
//!
//! This module defines common algebraic patterns like x+0→x, x*1→x, etc.

use crate::infrastructure::ir::{Graph, Node, NodeId, OpType};
use fxhash::FxHashMap;

/// Apply all algebraic simplification patterns to the graph.
pub fn simplify_patterns(graph: &mut Graph) -> bool {
    let mut changed = false;
    let mut replacements = FxHashMap::default();

    // First pass: identify simplifications
    let nodes: Vec<_> = graph.nodes().map(|(id, n)| (id, n.clone())).collect();

    for (node_id, node) in nodes {
        if let Node::Operation { op, inputs } = &node
            && let Some(simplified) = simplify_operation(graph, op.clone(), inputs)
            && simplified != node_id
        {
            replacements.insert(node_id, simplified);
            tracing::trace!("Simplifying {:?} operation at {:?} to {:?}", op, node_id, simplified);
        }
    }

    // Second pass: apply replacements
    for (old_node, new_node) in replacements {
        // Replace all uses of old_node with new_node
        replace_node_uses(graph, old_node, new_node);
        changed = true;
    }

    if changed {
        tracing::info!("Algebraic simplification applied patterns");
    }

    changed
}

/// Replace all uses of `old_node` with `new_node` in the graph.
fn replace_node_uses(graph: &mut Graph, old_node: NodeId, new_node: NodeId) {
    // Collect nodes that use old_node
    let nodes_to_update: Vec<_> = graph
        .nodes()
        .filter_map(|(id, node)| {
            if node.inputs().contains(&old_node) {
                Some((id, node.clone()))
            } else {
                None
            }
        })
        .collect();

    // Update each node
    for (node_id, mut node) in nodes_to_update {
        match &mut node {
            Node::Operation { inputs, .. } => {
                for input in inputs.iter_mut() {
                    if *input == old_node {
                        *input = new_node;
                    }
                }
            }
            Node::RandomVariable { distribution, .. } => {
                // Update distribution parameters if they reference old_node
                use crate::infrastructure::ir::Distribution;
                let updated_dist = match distribution {
                    Distribution::Normal { mean, std } => Distribution::Normal {
                        mean: if *mean == old_node { new_node } else { *mean },
                        std: if *std == old_node { new_node } else { *std },
                    },
                    Distribution::Beta { alpha, beta } => Distribution::Beta {
                        alpha: if *alpha == old_node { new_node } else { *alpha },
                        beta: if *beta == old_node { new_node } else { *beta },
                    },
                    Distribution::Gamma { shape, rate } => Distribution::Gamma {
                        shape: if *shape == old_node { new_node } else { *shape },
                        rate: if *rate == old_node { new_node } else { *rate },
                    },
                    Distribution::Exponential { rate } => Distribution::Exponential {
                        rate: if *rate == old_node { new_node } else { *rate },
                    },
                    Distribution::Uniform { low, high } => Distribution::Uniform {
                        low: if *low == old_node { new_node } else { *low },
                        high: if *high == old_node { new_node } else { *high },
                    },
                    Distribution::Poisson { rate } => Distribution::Poisson {
                        rate: if *rate == old_node { new_node } else { *rate },
                    },
                    Distribution::Bernoulli { p } => Distribution::Bernoulli {
                        p: if *p == old_node { new_node } else { *p },
                    },
                    Distribution::Binomial { n, p } => Distribution::Binomial {
                        n: if *n == old_node { new_node } else { *n },
                        p: if *p == old_node { new_node } else { *p },
                    },
                    _ => distribution.clone(),
                };
                *distribution = updated_dist;
            }
            _ => {}
        }
        graph.update_node_in_place(node_id, node);
    }

    // Remove the old node if it's no longer needed
    // Check if the node is still referenced by checking required_nodes
    let required = graph.required_nodes();
    if !required.contains(&old_node) {
        graph.remove_node(old_node);
    }
}

/// Try to simplify a single operation.
fn simplify_operation(graph: &Graph, op: OpType, inputs: &[NodeId]) -> Option<NodeId> {
    match op {
        OpType::Add => simplify_addition(graph, inputs),
        OpType::Mul => simplify_multiplication(graph, inputs),
        OpType::Sub => simplify_subtraction(graph, inputs),
        OpType::Div => simplify_division(graph, inputs),
        OpType::Pow => simplify_power(graph, inputs),
        OpType::Log => simplify_logarithm(graph, inputs),
        OpType::Exp => simplify_exponential(graph, inputs),
        OpType::Neg => simplify_negation(graph, inputs),
        OpType::Sqrt => simplify_sqrt(graph, inputs),
        _ => None,
    }
}

/// Simplify addition: x+0→x, 0+x→x
fn simplify_addition(graph: &Graph, inputs: &[NodeId]) -> Option<NodeId> {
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
fn simplify_multiplication(graph: &Graph, inputs: &[NodeId]) -> Option<NodeId> {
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
fn simplify_subtraction(graph: &Graph, inputs: &[NodeId]) -> Option<NodeId> {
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
fn simplify_division(graph: &Graph, inputs: &[NodeId]) -> Option<NodeId> {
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
fn simplify_power(graph: &Graph, inputs: &[NodeId]) -> Option<NodeId> {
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
fn simplify_logarithm(graph: &Graph, inputs: &[NodeId]) -> Option<NodeId> {
    if inputs.len() != 1 {
        return None;
    }

    let arg = inputs[0];

    // log(exp(x)) → x
    if let Some(Node::Operation {
        op: OpType::Exp,
        inputs,
    }) = graph.get_node(arg)
        && inputs.len() == 1
    {
        return Some(inputs[0]);
    }

    // log(1) → 0 needs new constant
    None
}

/// Simplify exponential: exp(0)→1, exp(log(x))→x
fn simplify_exponential(graph: &Graph, inputs: &[NodeId]) -> Option<NodeId> {
    if inputs.len() != 1 {
        return None;
    }

    let arg = inputs[0];

    // exp(log(x)) → x
    if let Some(Node::Operation {
        op: OpType::Log,
        inputs,
    }) = graph.get_node(arg)
        && inputs.len() == 1
    {
        return Some(inputs[0]);
    }

    // exp(0) → 1 needs new constant
    None
}

/// Simplify negation: -(-x)→x, -(0)→0
fn simplify_negation(graph: &Graph, inputs: &[NodeId]) -> Option<NodeId> {
    if inputs.len() != 1 {
        return None;
    }

    let arg = inputs[0];

    // -(0) → 0
    if is_zero(graph, arg) {
        return Some(arg);
    }

    // -(-x) → x
    if let Some(Node::Operation {
        op: OpType::Neg,
        inputs,
    }) = graph.get_node(arg)
        && inputs.len() == 1
    {
        return Some(inputs[0]);
    }

    None
}

/// Simplify sqrt: sqrt(x^2)→|x| (approximately x for positive x), sqrt(0)→0, sqrt(1)→1
fn simplify_sqrt(graph: &Graph, inputs: &[NodeId]) -> Option<NodeId> {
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
    if let Some(Node::Operation {
        op: OpType::Mul,
        inputs,
    }) = graph.get_node(arg)
        && inputs.len() == 2
        && inputs[0] == inputs[1]
    {
        // This is x*x = x^2
        // Return x (assuming positive)
        return Some(inputs[0]);
    }

    None
}

// Helper functions

fn is_zero(graph: &Graph, node: NodeId) -> bool {
    matches!(graph.get_node(node), Some(Node::Constant(v)) if *v == 0.0)
}

fn is_one(graph: &Graph, node: NodeId) -> bool {
    matches!(graph.get_node(node), Some(Node::Constant(v)) if *v == 1.0)
}
