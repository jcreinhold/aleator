//! Optimization stage for reverse-mode autodiff.
//!
//! This module implements graph-level optimizations to improve
//! the efficiency of gradient computation.
#![allow(dead_code)] // Preserved for future graph optimization features

use fxhash::FxHashMap;

use crate::infrastructure::ir::{ComputationPattern, Graph, Node, NodeId, OpType};

/// Optimizes computation graphs for reverse-mode automatic differentiation.
pub struct GraphOptimizer {
    /// Configuration for optimization passes.
    config: OptimizerConfig,
}

/// Configuration for graph optimization.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)] // Configuration flags are clearer as individual bools
pub struct OptimizerConfig {
    /// Enable constant folding.
    pub constant_folding: bool,
    /// Enable dead code elimination.
    pub dead_code_elimination: bool,
    /// Enable common subexpression elimination.
    pub common_subexpression_elimination: bool,
    /// Enable algebraic simplification.
    pub algebraic_simplification: bool,
    /// Enable strength reduction.
    pub strength_reduction: bool,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            constant_folding: true,
            dead_code_elimination: true,
            common_subexpression_elimination: true,
            algebraic_simplification: true,
            strength_reduction: true,
        }
    }
}

impl OptimizerConfig {
    /// Create configuration for aggressive optimization.
    pub fn aggressive() -> Self {
        Self::default()
    }

    /// Create configuration for minimal optimization.
    pub fn minimal() -> Self {
        Self {
            constant_folding: true,
            dead_code_elimination: true,
            common_subexpression_elimination: false,
            algebraic_simplification: false,
            strength_reduction: false,
        }
    }

    /// Create configuration with no optimization.
    pub fn none() -> Self {
        Self {
            constant_folding: false,
            dead_code_elimination: false,
            common_subexpression_elimination: false,
            algebraic_simplification: false,
            strength_reduction: false,
        }
    }
}

/// Statistics from optimization passes.
#[derive(Debug, Default, Clone)]
pub struct OptimizationStats {
    /// Number of constants folded.
    pub constants_folded: usize,
    /// Number of dead nodes removed.
    pub dead_nodes_removed: usize,
    /// Number of common subexpressions merged.
    pub cse_merges: usize,
    /// Number of algebraic simplifications.
    pub algebraic_simplifications: usize,
    /// Number of strength reductions.
    pub strength_reductions: usize,
}

impl OptimizationStats {
    /// Get total number of optimizations applied.
    pub fn total_optimizations(&self) -> usize {
        self.constants_folded
            + self.dead_nodes_removed
            + self.cse_merges
            + self.algebraic_simplifications
            + self.strength_reductions
    }
}

impl GraphOptimizer {
    /// Create a new graph optimizer with default configuration.
    pub fn new() -> Self {
        Self::with_config(OptimizerConfig::default())
    }

    /// Create a new graph optimizer with specified configuration.
    pub fn with_config(config: OptimizerConfig) -> Self {
        Self { config }
    }

    /// Optimize a computation graph.
    ///
    /// Applies configured optimization passes to improve efficiency.
    pub fn optimize(&self, graph: &mut Graph) -> OptimizationStats {
        let mut stats = OptimizationStats::default();

        // Apply optimization passes in order
        if self.config.constant_folding {
            stats.constants_folded = self.fold_constants(graph);
            if stats.constants_folded > 0 {
                tracing::debug!("Constant folding: {} optimizations", stats.constants_folded);
            }
        }

        if self.config.dead_code_elimination {
            stats.dead_nodes_removed = self.eliminate_dead_code(graph);
            if stats.dead_nodes_removed > 0 {
                tracing::debug!("Dead code elimination: {} nodes removed", stats.dead_nodes_removed);
            }
        }

        if self.config.common_subexpression_elimination {
            stats.cse_merges = self.eliminate_common_subexpressions(graph);
            if stats.cse_merges > 0 {
                tracing::debug!("CSE: {} merges", stats.cse_merges);
            }
        }

        if self.config.algebraic_simplification {
            stats.algebraic_simplifications = self.simplify_algebraic(graph);
            if stats.algebraic_simplifications > 0 {
                tracing::debug!(
                    "Algebraic simplification: {} optimizations",
                    stats.algebraic_simplifications
                );
            }
        }

        if self.config.strength_reduction {
            stats.strength_reductions = self.reduce_strength(graph);
        }

        stats
    }

    /// Fold constant expressions at compile time.
    fn fold_constants(&self, graph: &mut Graph) -> usize {
        let mut folded = 0;
        let mut constant_values = FxHashMap::default();

        // First pass: identify constant nodes
        for (&id, node) in &graph.nodes {
            if let Node::Constant(value) = node {
                constant_values.insert(id, *value);
            }
        }

        // Second pass: fold operations with constant inputs
        let mut replacements = FxHashMap::default();
        for (&id, node) in &graph.nodes {
            if let Node::Operation { op, inputs } = node
                && let Some(value) = self.try_fold_operation(op, inputs, &constant_values)
            {
                replacements.insert(id, value);
                folded += 1;
            }
        }

        // Apply replacements
        for (id, value) in replacements {
            graph.nodes.insert(id, Node::Constant(value));
        }

        folded
    }

    /// Try to fold an operation with constant inputs.
    fn try_fold_operation(&self, op: &OpType, inputs: &[NodeId], constants: &FxHashMap<NodeId, f64>) -> Option<f64> {
        // Get input values if all are constants
        let values: Option<Vec<f64>> = inputs.iter().map(|id| constants.get(id).copied()).collect();

        let values = values?;

        // Compute the operation result
        match op {
            OpType::Neg if values.len() == 1 => Some(-values[0]),
            OpType::Add if values.len() == 2 => Some(values[0] + values[1]),
            OpType::Sub if values.len() == 2 => Some(values[0] - values[1]),
            OpType::Mul if values.len() == 2 => Some(values[0] * values[1]),
            OpType::Div if values.len() == 2 && values[1] != 0.0 => Some(values[0] / values[1]),
            OpType::Exp if values.len() == 1 => Some(values[0].exp()),
            OpType::Log if values.len() == 1 && values[0] > 0.0 => Some(values[0].ln()),
            OpType::Sqrt if values.len() == 1 && values[0] >= 0.0 => Some(values[0].sqrt()),
            OpType::Abs if values.len() == 1 => Some(values[0].abs()),
            OpType::Sin if values.len() == 1 => Some(values[0].sin()),
            OpType::Cos if values.len() == 1 => Some(values[0].cos()),
            _ => None,
        }
    }

    /// Eliminate nodes that don't contribute to outputs.
    fn eliminate_dead_code(&self, graph: &mut Graph) -> usize {
        let required = graph.required_nodes();
        let initial_count = graph.nodes.len();

        // Remove non-required nodes
        graph.nodes.retain(|id, _| required.contains(id));

        // Clean up dependency maps
        graph.dependents.retain(|id, _| required.contains(id));
        graph.dependencies.retain(|id, _| required.contains(id));

        for deps in graph.dependents.values_mut() {
            deps.retain(|id| required.contains(id));
        }

        for deps in graph.dependencies.values_mut() {
            deps.retain(|id| required.contains(id));
        }

        // Clean up pattern-specific nodes that no longer exist
        match &mut graph.pattern {
            crate::infrastructure::ir::ComputationPattern::DirectOutput { output_node } => {
                // If the output node was removed, this is an error
                if !graph.nodes.contains_key(output_node) {
                    // For now, just leave it - it will be caught by validation
                }
            }
            crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                // Remove any log PDF terms that no longer exist
                log_pdf_terms.retain(|id| graph.nodes.contains_key(id));
            }
        }

        // No need to update deprecated outputs field anymore

        initial_count - graph.nodes.len()
    }

    /// Eliminate common subexpressions.
    fn eliminate_common_subexpressions(&self, graph: &mut Graph) -> usize {
        let mut expression_map: FxHashMap<(String, Vec<NodeId>), NodeId> = FxHashMap::default();
        let mut replacements = FxHashMap::default();
        let mut merges = 0;

        // Find duplicate expressions
        for (&id, node) in &graph.nodes {
            if let Node::Operation { op, inputs } = node {
                let key = (format!("{op:?}"), inputs.clone());

                if let Some(&existing_id) = expression_map.get(&key) {
                    // Found duplicate
                    replacements.insert(id, existing_id);
                    merges += 1;
                } else {
                    expression_map.insert(key, id);
                }
            }
        }

        // Apply replacements
        for (old_id, new_id) in &replacements {
            // Update all references to old_id
            for node in graph.nodes.values_mut() {
                if let Node::Operation { inputs, .. } = node {
                    for input in inputs {
                        if input == old_id {
                            *input = *new_id;
                        }
                    }
                }
            }

            // Update dependency maps
            if let Some(deps) = graph.dependents.remove(old_id) {
                graph.dependents.entry(*new_id).or_default().extend(deps);
            }

            // Update pattern-specific nodes if this node was replaced
            match &mut graph.pattern {
                crate::infrastructure::ir::ComputationPattern::DirectOutput { output_node } => {
                    if output_node == old_id {
                        *output_node = *new_id;
                    }
                }
                crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                    for term in log_pdf_terms {
                        if term == old_id {
                            *term = *new_id;
                        }
                    }
                }
            }

            // Also update deprecated outputs field for compatibility
            // Update output references in the pattern
            match &mut graph.pattern {
                ComputationPattern::DirectOutput { output_node } => {
                    if output_node == old_id {
                        *output_node = *new_id;
                    }
                }
                ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                    for term in log_pdf_terms {
                        if term == old_id {
                            *term = *new_id;
                        }
                    }
                }
            }

            // Remove the duplicate node
            graph.nodes.remove(old_id);
        }

        merges
    }

    /// Apply algebraic simplifications.
    fn simplify_algebraic(&self, graph: &mut Graph) -> usize {
        let mut simplifications = 0;

        // Collect simplifications to apply
        let mut updates = Vec::new();

        for (&id, node) in &graph.nodes {
            if let Node::Operation { op, inputs } = node
                && let Some(simplified) = self.try_simplify_algebraic(op, inputs, graph)
            {
                updates.push((id, simplified));
                simplifications += 1;
            }
        }

        // Apply simplifications
        for (id, new_node) in updates {
            graph.nodes.insert(id, new_node);
        }

        simplifications
    }

    /// Try to simplify an algebraic expression.
    fn try_simplify_algebraic(&self, op: &OpType, inputs: &[NodeId], graph: &Graph) -> Option<Node> {
        // Check for patterns like x*1, x+0, etc.
        // NOTE: We should NOT simplify identity operations for now, as it causes issues
        // with node replacement. A proper fix would require rewriting all references
        // to the simplified node to point to the original node instead.
        match op {
            OpType::Mul if inputs.len() == 2 => {
                // x * 0 → 0
                if self.is_constant(inputs[1], 0.0, graph) || self.is_constant(inputs[0], 0.0, graph) {
                    return Some(Node::Constant(0.0));
                }
                // Disable x * 1 → x optimization for now (causes node duplication)
            }
            OpType::Add if inputs.len() == 2 => {
                // Disable x + 0 → x optimization for now (causes node duplication)
            }
            OpType::Sub if inputs.len() == 2 => {
                // Disable x - 0 → x optimization for now (causes node duplication)
                // x - x → 0
                if inputs[0] == inputs[1] {
                    return Some(Node::Constant(0.0));
                }
            }
            OpType::Div if inputs.len() == 2 => {
                // x / 1 → x
                if self.is_constant(inputs[1], 1.0, graph) {
                    return Some(self.identity_node(inputs[0], graph));
                }
                // 0 / x → 0 (if x != 0)
                if self.is_constant(inputs[0], 0.0, graph) {
                    return Some(Node::Constant(0.0));
                }
            }
            _ => {}
        }

        None
    }

    /// Check if a node is a constant with specific value.
    fn is_constant(&self, id: NodeId, value: f64, graph: &Graph) -> bool {
        if let Some(Node::Constant(v)) = graph.nodes.get(&id) {
            (*v - value).abs() < 1e-10
        } else {
            false
        }
    }

    /// Create an identity node (reference to existing node).
    fn identity_node(&self, id: NodeId, graph: &Graph) -> Node {
        graph.nodes.get(&id).cloned().unwrap_or(Node::Constant(0.0))
    }

    /// Apply strength reduction optimizations.
    fn reduce_strength(&self, graph: &mut Graph) -> usize {
        let mut reductions = 0;
        let mut updates = Vec::new();

        for (&id, node) in &graph.nodes {
            if let Node::Operation { op, inputs } = node
                && let Some(reduced) = self.try_reduce_strength(op, inputs, graph)
            {
                updates.push((id, reduced));
                reductions += 1;
            }
        }

        // Apply reductions
        for (id, new_node) in updates {
            graph.nodes.insert(id, new_node);
        }

        reductions
    }

    /// Try to apply strength reduction to an operation.
    fn try_reduce_strength(&self, op: &OpType, inputs: &[NodeId], graph: &Graph) -> Option<Node> {
        match op {
            OpType::Pow if inputs.len() == 2 => {
                // x^2 → x*x (faster than pow)
                if self.is_constant(inputs[1], 2.0, graph) {
                    return Some(Node::Operation {
                        op: OpType::Mul,
                        inputs: vec![inputs[0], inputs[0]],
                    });
                }
                // x^0.5 → sqrt(x)
                if self.is_constant(inputs[1], 0.5, graph) {
                    return Some(Node::Operation {
                        op: OpType::Sqrt,
                        inputs: vec![inputs[0]],
                    });
                }
                // x^1 → x
                if self.is_constant(inputs[1], 1.0, graph) {
                    return Some(self.identity_node(inputs[0], graph));
                }
            }
            _ => {}
        }

        None
    }
}

impl Default for GraphOptimizer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::Constraint;
    use crate::infrastructure::ir::GraphBuilder;

    #[test]
    fn test_optimizer_config() {
        let aggressive = OptimizerConfig::aggressive();
        assert!(aggressive.constant_folding);
        assert!(aggressive.common_subexpression_elimination);

        let minimal = OptimizerConfig::minimal();
        assert!(minimal.constant_folding);
        assert!(!minimal.common_subexpression_elimination);

        let none = OptimizerConfig::none();
        assert!(!none.constant_folding);
        assert!(!none.dead_code_elimination);
    }

    #[test]
    fn test_constant_folding() {
        let mut builder = GraphBuilder::new();

        // Create graph: y = 2 * 3
        let two = builder.add_constant(2.0);
        let three = builder.add_constant(3.0);
        let y = builder.add_operation(OpType::Mul, vec![two, three]);
        builder.mark_as_direct_output(y);

        let mut graph = builder.build().unwrap();

        let optimizer = GraphOptimizer::new();
        let stats = optimizer.optimize(&mut graph);

        assert!(stats.constants_folded > 0);

        // The multiplication should be folded to 6.0
        if let Some(Node::Constant(value)) = graph.nodes.get(&y) {
            assert_eq!(*value, 6.0);
        }
    }

    #[test]
    fn test_algebraic_simplification() {
        let mut builder = GraphBuilder::new();

        // Create graph: y = x * 0 (should simplify to 0)
        let x = builder.add_parameter(0, Constraint::Unconstrained);
        let zero = builder.add_constant(0.0);
        let y = builder.add_operation(OpType::Mul, vec![x, zero]);
        builder.mark_as_direct_output(y);

        let mut graph = builder.build().unwrap();

        let optimizer = GraphOptimizer::new();
        let stats = optimizer.optimize(&mut graph);

        // Should have simplified x * 0 → 0
        assert!(stats.algebraic_simplifications > 0);
    }
}
