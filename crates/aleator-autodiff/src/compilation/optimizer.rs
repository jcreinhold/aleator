//! Optimization stage for reverse-mode autodiff.
//!
//! This module implements graph-level optimizations to improve
//! the efficiency of gradient computation.
#![allow(dead_code)] // Preserved for future graph optimization features

use fxhash::FxHashMap;

use crate::compilation::role_analyzer::RoleAnalyzer;
use crate::infrastructure::ir::{Graph, Node, NodeId, OpType};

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
    /// Enable batch operation detection for sufficient statistics.
    pub batch_operations: bool,
    /// Enable analytical marginalization of discrete variables.
    pub marginalize_discrete: bool,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            constant_folding: true,
            dead_code_elimination: true,
            common_subexpression_elimination: true,
            algebraic_simplification: true,
            strength_reduction: true,
            batch_operations: true,
            marginalize_discrete: false,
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
            batch_operations: false,
            marginalize_discrete: false,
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
            batch_operations: false,
            marginalize_discrete: false,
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
    /// Number of batch operations created.
    pub batch_operations_created: usize,
    /// Number of discrete variables marginalized.
    pub discrete_marginalized: usize,
}

impl OptimizationStats {
    /// Get total number of optimizations applied.
    pub fn total_optimizations(&self) -> usize {
        self.constants_folded
            + self.dead_nodes_removed
            + self.cse_merges
            + self.algebraic_simplifications
            + self.strength_reductions
            + self.batch_operations_created
            + self.discrete_marginalized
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
        use crate::infrastructure::ir::invariants::GraphInvariants;

        let mut stats = OptimizationStats::default();

        // Check invariants before optimization
        if let Err(e) = GraphInvariants::check_all(graph) {
            tracing::error!("Graph invariants violated before optimization: {}", e);
        }

        // Apply optimization passes in order

        // Marginalization should happen early to simplify the graph
        if self.config.marginalize_discrete {
            stats.discrete_marginalized = self.marginalize_discrete_variables(graph);
            if stats.discrete_marginalized > 0 {
                tracing::debug!(
                    "Discrete marginalization: {} variables marginalized",
                    stats.discrete_marginalized
                );
            }
        }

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

            // Check invariants after CSE
            if let Err(e) = GraphInvariants::check_all(graph) {
                tracing::error!("Graph invariants violated after CSE: {}", e);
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

        if self.config.batch_operations {
            stats.batch_operations_created = self.detect_and_create_batch_operations(graph);
            if stats.batch_operations_created > 0 {
                tracing::debug!("Batch operations: {} created", stats.batch_operations_created);
            }
        }

        stats
    }

    /// Fold constant expressions at compile time.
    fn fold_constants(&self, graph: &mut Graph) -> usize {
        let mut folded = 0;
        let mut constant_values = FxHashMap::default();

        // First pass: identify constant nodes
        for (id, node) in graph.nodes() {
            if let Node::Constant(value) = node {
                constant_values.insert(id, *value);
            }
        }

        // Second pass: fold operations with constant inputs
        let mut replacements = Vec::new();
        for (id, node) in graph.nodes() {
            if let Node::Operation { op, inputs } = node
                && let Some(value) = self.try_fold_operation(op, inputs, &constant_values)
            {
                replacements.push((id, value));
                folded += 1;
            }
        }

        // Apply replacements by updating nodes in place
        for (id, value) in replacements {
            // Update the node in place to preserve its ID
            graph.update_node_in_place(id, Node::Constant(value));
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

        // Collect nodes to remove
        let nodes_to_remove: Vec<NodeId> = graph
            .nodes()
            .filter_map(|(id, _)| if required.contains(&id) { None } else { Some(id) })
            .collect();

        let removal_count = nodes_to_remove.len();

        // Remove non-required nodes using the safe API
        for id in nodes_to_remove {
            graph.remove_node(id);
        }

        // Clean up pattern-specific nodes that no longer exist
        // We need to temporarily extract the pattern to avoid borrow checker issues
        let mut pattern_needs_update = false;
        let mut terms_to_retain = Vec::new();

        match &graph.pattern {
            crate::infrastructure::ir::ComputationPattern::DirectOutput { output_node } => {
                // If the output node was removed, this is an error
                if !graph.contains_node(*output_node) {
                    // For now, just leave it - it will be caught by validation
                }
            }
            crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                // Collect terms that still exist
                for term in log_pdf_terms {
                    if graph.contains_node(*term) {
                        terms_to_retain.push(*term);
                    }
                }
                pattern_needs_update = terms_to_retain.len() != log_pdf_terms.len();
            }
        }

        // Update pattern if needed
        if pattern_needs_update
            && let crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } =
                &mut graph.pattern
        {
            *log_pdf_terms = terms_to_retain;
        }

        removal_count
    }

    /// Eliminate common subexpressions.
    fn eliminate_common_subexpressions(&self, graph: &mut Graph) -> usize {
        use super::optimization::CommonSubexpressionEliminator;

        let mut cse = CommonSubexpressionEliminator::new();
        // Return the number of eliminations from the CSE stats
        // For now, we'll use a simple approach
        usize::from(cse.optimize(graph))
    }

    /// Apply algebraic simplifications.
    fn simplify_algebraic(&self, graph: &mut Graph) -> usize {
        let mut simplifications = 0;

        // Collect simplifications to apply
        let mut updates = Vec::new();

        for (id, node) in graph.nodes() {
            if let Node::Operation { op, inputs } = node
                && let Some(simplified) = self.try_simplify_algebraic(op, inputs, graph)
            {
                updates.push((id, simplified));
                simplifications += 1;
            }
        }

        // Apply simplifications by updating nodes in place
        for (id, new_node) in updates {
            graph.update_node_in_place(id, new_node);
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
        if let Some(Node::Constant(v)) = graph.get_node(id) {
            (v - value).abs() < 1e-10
        } else {
            false
        }
    }

    /// Create an identity node (reference to existing node).
    fn identity_node(&self, id: NodeId, graph: &Graph) -> Node {
        graph.get_node(id).cloned().unwrap_or(Node::Constant(0.0))
    }

    /// Apply strength reduction optimizations.
    fn reduce_strength(&self, graph: &mut Graph) -> usize {
        let mut reductions = 0;
        let mut updates = Vec::new();

        for (id, node) in graph.nodes() {
            if let Node::Operation { op, inputs } = node
                && let Some(reduced) = self.try_reduce_strength(op, inputs, graph)
            {
                updates.push((id, reduced));
                reductions += 1;
            }
        }

        // Apply reductions by updating nodes in place
        for (id, new_node) in updates {
            graph.update_node_in_place(id, new_node);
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

    /// Detect and create batch operations for consecutive operations with same distribution.
    #[allow(clippy::cognitive_complexity)] // Batch detection requires analyzing all distribution patterns
    fn detect_and_create_batch_operations(&self, graph: &mut Graph) -> usize {
        tracing::debug!(
            "Starting batch operation detection with {} nodes",
            graph.nodes().count()
        );

        // Perform role analysis to identify parameter usage
        let mut role_analyzer = RoleAnalyzer::new();
        let parameter_roles = role_analyzer.analyze(graph);

        tracing::debug!("Role analysis complete: {} parameters analyzed", parameter_roles.len());

        let mut batch_count = 0;
        let mut batches_to_create = Vec::new();

        // Track consecutive operations by type and parameters
        #[derive(Debug, Clone, PartialEq, Eq, Hash)]
        struct DistributionKey {
            op_type: String, // Use string representation for simplicity
            param_nodes: Vec<NodeId>,
        }

        // Group operations by distribution type and parameters
        let mut operation_groups: FxHashMap<DistributionKey, Vec<NodeId>> = FxHashMap::default();

        // Debug: Show what operations we have
        for (node_id, node) in graph.nodes() {
            if let Node::Operation { op, .. } = node {
                tracing::debug!("Found operation node {:?}: {:?}", node_id, op);
            }
        }

        for (node_id, node) in graph.nodes() {
            if let Node::Operation { op, inputs } = node {
                // Check if this is a distribution operation
                let batch_op = match op {
                    OpType::NormalLogPdf if inputs.len() == 3 => {
                        // inputs: [data, mean, std]
                        let key = DistributionKey {
                            op_type: "NormalLogPdf".to_string(),
                            param_nodes: vec![inputs[1], inputs[2]], // mean, std
                        };
                        Some((key, OpType::NormalBatchLogPdf))
                    }
                    OpType::ExponentialLogPdf if inputs.len() == 2 => {
                        // inputs: [data, rate]
                        let key = DistributionKey {
                            op_type: "ExponentialLogPdf".to_string(),
                            param_nodes: vec![inputs[1]], // rate
                        };
                        Some((key, OpType::ExponentialBatchLogPdf))
                    }
                    OpType::GammaLogPdf if inputs.len() == 3 => {
                        // inputs: [data, shape, rate]
                        let key = DistributionKey {
                            op_type: "GammaLogPdf".to_string(),
                            param_nodes: vec![inputs[1], inputs[2]], // shape, rate
                        };
                        Some((key, OpType::GammaBatchLogPdf))
                    }
                    OpType::BetaLogPdf if inputs.len() == 3 => {
                        // inputs: [data, alpha, beta]
                        let key = DistributionKey {
                            op_type: "BetaLogPdf".to_string(),
                            param_nodes: vec![inputs[1], inputs[2]], // alpha, beta
                        };
                        Some((key, OpType::BetaBatchLogPdf))
                    }
                    OpType::UniformLogPdf if inputs.len() == 3 => {
                        // inputs: [data, min, max]
                        let key = DistributionKey {
                            op_type: "UniformLogPdf".to_string(),
                            param_nodes: vec![inputs[1], inputs[2]], // min, max
                        };
                        Some((key, OpType::UniformBatchLogPdf))
                    }
                    _ => None,
                };

                if let Some((key, _batch_op_type)) = batch_op {
                    operation_groups.entry(key).or_default().push(node_id);
                }
            }
        }

        // Create batch operations for groups with multiple observations
        for (key, node_ids) in operation_groups {
            if node_ids.len() >= 3 {
                // Only batch if we have at least 3 observations
                // Get the batch operation type
                let batch_op_type = match key.op_type.as_str() {
                    "NormalLogPdf" => OpType::NormalBatchLogPdf,
                    "ExponentialLogPdf" => OpType::ExponentialBatchLogPdf,
                    "GammaLogPdf" => OpType::GammaBatchLogPdf,
                    "BetaLogPdf" => OpType::BetaBatchLogPdf,
                    "UniformLogPdf" => OpType::UniformBatchLogPdf,
                    _ => continue,
                };

                // Collect data nodes from the individual operations
                let mut data_nodes = Vec::new();
                for &node_id in &node_ids {
                    if let Some(Node::Operation { inputs, .. }) = graph.get_node(node_id) {
                        data_nodes.push(inputs[0]); // First input is always the data
                    }
                }

                // Check if batching is safe for these data nodes
                if !role_analyzer.can_batch_safely(&data_nodes, &parameter_roles) {
                    tracing::debug!(
                        "Skipping batch for {} operations due to dual-role parameters",
                        key.op_type
                    );
                    continue;
                }

                // Create the batch operation
                // Inputs: [data_nodes..., param_nodes...]
                let mut batch_inputs = data_nodes;
                batch_inputs.extend(&key.param_nodes);

                batches_to_create.push((node_ids.clone(), batch_op_type, batch_inputs));
                batch_count += 1;
            }
        }

        // Apply the batch operations
        tracing::debug!("Creating {} batch operations", batches_to_create.len());
        for (old_node_ids, batch_op_type, batch_inputs) in batches_to_create {
            // Create new batch node with a unique ID
            let batch_node_id = graph.next_node_id();
            tracing::debug!("Creating batch node {:?} to replace {:?}", batch_node_id, old_node_ids);

            // Add the new batch node
            graph.add_node(
                batch_node_id,
                Node::Operation {
                    op: batch_op_type,
                    inputs: batch_inputs.clone(),
                },
            );

            // Update pattern to use batch node instead of individual nodes
            if let crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } =
                &mut graph.pattern
            {
                // Remove old nodes and add batch node
                log_pdf_terms.retain(|id| !old_node_ids.contains(id));
                log_pdf_terms.push(batch_node_id);
            }

            // Remove old nodes from the graph using the safe removal method
            for &old_id in &old_node_ids {
                graph.remove_node(old_id);
            }
        }

        batch_count
    }

    /// Marginalize discrete variables analytically when possible.
    fn marginalize_discrete_variables(&self, graph: &mut Graph) -> usize {
        use super::optimization::discrete_analysis::DiscreteVariableAnalyzer;
        use super::optimization::marginalization::MarginalizationCompiler;

        // Analyze the graph for discrete variables
        let mut analyzer = DiscreteVariableAnalyzer::new();
        let found_discrete = analyzer.analyze(graph);

        if !found_discrete {
            return 0;
        }

        // Get marginalization opportunities
        let opportunities = analyzer.opportunities();
        let conjugate_count = opportunities.iter().filter(|o| o.pattern.is_some()).count();

        if conjugate_count == 0 {
            tracing::debug!("No conjugate patterns found for marginalization");
            return 0;
        }

        // Apply marginalization transformations
        let mut compiler = MarginalizationCompiler::new();
        let transformed = compiler.marginalize_discrete_variables(graph, &analyzer);

        if transformed {
            // Return the number of discrete variables marginalized
            conjugate_count
        } else {
            0
        }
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
        if let Some(Node::Constant(value)) = graph.get_node(y) {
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
