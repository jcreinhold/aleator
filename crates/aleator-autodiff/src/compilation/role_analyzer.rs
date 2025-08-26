//! Parameter role analysis for safe batch operation detection.
//!
//! This module analyzes computation graphs to identify how parameters are used,
//! enabling safe batching decisions that avoid sign errors in hierarchical models.

use fxhash::{FxHashMap, FxHashSet};

use crate::infrastructure::ir::{Graph, Node, NodeId, OpType};

/// Roles that parameters can play in the computation graph.
///
/// Understanding parameter roles is critical for correct gradient computation
/// in batch operations, especially in hierarchical models where parameters
/// can appear in multiple contexts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParameterRole {
    /// Parameter appears only as a distribution parameter (e.g., mean, variance).
    DistributionParameter {
        /// Operations where this parameter is used as a distribution parameter
        operations: Vec<NodeId>,
    },

    /// Parameter appears only as observed data.
    ObservedData {
        /// Operations where this parameter is observed data
        operations: Vec<NodeId>,
    },

    /// Parameter appears in both roles - requires special handling.
    /// This is the problematic case that causes sign errors in batch operations.
    Dual {
        /// Operations where parameter is a distribution parameter
        as_parameter: Vec<NodeId>,
        /// Operations where parameter is observed data
        as_observation: Vec<NodeId>,
    },
}

impl ParameterRole {
    /// Check if this parameter has a dual role.
    pub fn is_dual(&self) -> bool {
        matches!(self, Self::Dual { .. })
    }

    /// Check if this parameter appears as observed data in any context.
    #[allow(dead_code)] // Preserved for future use in optimization passes
    pub fn is_observation(&self) -> bool {
        matches!(self, Self::ObservedData { .. } | Self::Dual { .. })
    }

    /// Check if this parameter appears as a distribution parameter in any context.
    #[allow(dead_code)] // Preserved for future use in optimization passes
    pub fn is_parameter(&self) -> bool {
        matches!(self, Self::DistributionParameter { .. } | Self::Dual { .. })
    }
}

/// Analyzes parameter roles in computation graphs.
///
/// This analyzer identifies how each parameter is used in the graph,
/// which is essential for determining safe batching opportunities.
pub struct RoleAnalyzer {
    /// Cache for role analysis results to avoid recomputation
    role_cache: FxHashMap<NodeId, ParameterRole>,
}

impl RoleAnalyzer {
    /// Create a new role analyzer.
    pub fn new() -> Self {
        Self {
            role_cache: FxHashMap::default(),
        }
    }

    /// Analyze a computation graph to identify parameter roles.
    ///
    /// This method walks the graph to classify how each parameter is used,
    /// identifying dual-role parameters that require special handling in batch operations.
    pub fn analyze(&mut self, graph: &Graph) -> FxHashMap<NodeId, ParameterRole> {
        // Clear cache for fresh analysis
        self.role_cache.clear();

        // Track usage of each node
        let mut as_observation: FxHashMap<NodeId, Vec<NodeId>> = FxHashMap::default();
        let mut as_parameter: FxHashMap<NodeId, Vec<NodeId>> = FxHashMap::default();

        // Analyze each operation in the graph
        for (op_id, node) in graph.nodes() {
            if let Node::Operation { op, inputs } = node {
                // Classify inputs based on operation type and position
                match op {
                    // Distribution operations: first input is data, rest are parameters
                    OpType::NormalLogPdf | OpType::NormalBatchLogPdf if inputs.len() >= 3 => {
                        // inputs[0] = data/observation
                        // inputs[1] = mean (parameter)
                        // inputs[2] = std (parameter)
                        as_observation.entry(inputs[0]).or_default().push(op_id);
                        as_parameter.entry(inputs[1]).or_default().push(op_id);
                        as_parameter.entry(inputs[2]).or_default().push(op_id);
                    }

                    OpType::GammaLogPdf | OpType::GammaBatchLogPdf if inputs.len() >= 3 => {
                        // inputs[0] = data/observation
                        // inputs[1] = shape (parameter)
                        // inputs[2] = rate (parameter)
                        as_observation.entry(inputs[0]).or_default().push(op_id);
                        as_parameter.entry(inputs[1]).or_default().push(op_id);
                        as_parameter.entry(inputs[2]).or_default().push(op_id);
                    }

                    OpType::BetaLogPdf | OpType::BetaBatchLogPdf if inputs.len() >= 3 => {
                        // inputs[0] = data/observation
                        // inputs[1] = alpha (parameter)
                        // inputs[2] = beta (parameter)
                        as_observation.entry(inputs[0]).or_default().push(op_id);
                        as_parameter.entry(inputs[1]).or_default().push(op_id);
                        as_parameter.entry(inputs[2]).or_default().push(op_id);
                    }

                    OpType::UniformLogPdf | OpType::UniformBatchLogPdf if inputs.len() >= 3 => {
                        // inputs[0] = data/observation
                        // inputs[1] = low (parameter)
                        // inputs[2] = high (parameter)
                        as_observation.entry(inputs[0]).or_default().push(op_id);
                        as_parameter.entry(inputs[1]).or_default().push(op_id);
                        as_parameter.entry(inputs[2]).or_default().push(op_id);
                    }

                    OpType::ExponentialLogPdf | OpType::ExponentialBatchLogPdf if inputs.len() >= 2 => {
                        // inputs[0] = data/observation
                        // inputs[1] = rate (parameter)
                        as_observation.entry(inputs[0]).or_default().push(op_id);
                        as_parameter.entry(inputs[1]).or_default().push(op_id);
                    }

                    // Batch operations with multiple data points
                    OpType::NormalBatchLogPdf
                    | OpType::GammaBatchLogPdf
                    | OpType::BetaBatchLogPdf
                    | OpType::UniformBatchLogPdf
                        if inputs.len() >= 3 =>
                    {
                        // For batch ops: [data1, data2, ..., dataN, param1, param2, ...]
                        // Need to identify where parameters start
                        let param_start = self.find_parameter_start_index(op, inputs.len());

                        for &input in inputs.iter().take(param_start) {
                            as_observation.entry(input).or_default().push(op_id);
                        }
                        for &input in inputs.iter().skip(param_start) {
                            as_parameter.entry(input).or_default().push(op_id);
                        }
                    }

                    OpType::ExponentialBatchLogPdf if inputs.len() >= 2 => {
                        // For exponential batch: [data1, ..., dataN, rate]
                        // Last input is the rate parameter
                        for &input in inputs.iter().take(inputs.len() - 1) {
                            as_observation.entry(input).or_default().push(op_id);
                        }
                        as_parameter.entry(inputs[inputs.len() - 1]).or_default().push(op_id);
                    }

                    _ => {
                        // Other operations don't establish parameter roles
                    }
                }
            }
        }

        // Combine usage information to determine roles
        let all_nodes: FxHashSet<_> = as_observation.keys().chain(as_parameter.keys()).copied().collect();

        for node_id in all_nodes {
            let obs_ops = as_observation.get(&node_id).cloned().unwrap_or_default();
            let param_ops = as_parameter.get(&node_id).cloned().unwrap_or_default();

            let role = if !obs_ops.is_empty() && !param_ops.is_empty() {
                // Dual role - appears as both observation and parameter
                ParameterRole::Dual {
                    as_parameter: param_ops,
                    as_observation: obs_ops,
                }
            } else if !obs_ops.is_empty() {
                // Only appears as observation
                ParameterRole::ObservedData { operations: obs_ops }
            } else {
                // Only appears as parameter
                ParameterRole::DistributionParameter { operations: param_ops }
            };

            self.role_cache.insert(node_id, role);
        }

        self.role_cache.clone()
    }

    /// Check if batching is safe for the given parameters.
    ///
    /// Batching is unsafe when any parameter has a dual role, as this
    /// can lead to incorrect gradient accumulation and sign errors.
    pub fn can_batch_safely(&self, data_nodes: &[NodeId], roles: &FxHashMap<NodeId, ParameterRole>) -> bool {
        // Check if any of the data nodes have dual roles
        for &node in data_nodes {
            if let Some(role) = roles.get(&node)
                && role.is_dual()
            {
                tracing::debug!("Cannot batch safely: node {:?} has dual role", node);
                return false;
            }
        }

        true
    }

    /// Determine where parameters start in a batch operation's inputs.
    fn find_parameter_start_index(&self, op: &OpType, total_inputs: usize) -> usize {
        match op {
            OpType::NormalBatchLogPdf
            | OpType::GammaBatchLogPdf
            | OpType::BetaBatchLogPdf
            | OpType::UniformBatchLogPdf => {
                // These have 2 parameters at the end
                total_inputs.saturating_sub(2)
            }
            OpType::ExponentialBatchLogPdf => {
                // This has 1 parameter at the end
                total_inputs.saturating_sub(1)
            }
            _ => total_inputs, // Default: all are parameters
        }
    }

    /// Check if a specific set of nodes contains any dual-role parameters.
    ///
    /// This is a convenience method for checking batch operation safety.
    #[allow(dead_code)] // Preserved for future optimization passes
    pub fn has_dual_role_params(&self, nodes: &[NodeId], roles: &FxHashMap<NodeId, ParameterRole>) -> bool {
        nodes
            .iter()
            .any(|node| roles.get(node).is_some_and(ParameterRole::is_dual))
    }
}

impl Default for RoleAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::ir::{Constraint, GraphBuilder};

    #[test]
    fn test_simple_parameter_role() {
        let mut builder = GraphBuilder::new();

        // Create a simple model: x ~ Normal(mu, sigma)
        let mu = builder.add_parameter(0, Constraint::Unconstrained);
        let sigma = builder.add_parameter(1, Constraint::Positive);
        let x = builder.add_parameter(2, Constraint::Unconstrained);

        let logpdf = builder.add_operation(OpType::NormalLogPdf, vec![x, mu, sigma]);
        builder.mark_as_direct_output(logpdf);

        let graph = builder.build().unwrap();
        let mut analyzer = RoleAnalyzer::new();
        let roles = analyzer.analyze(&graph);

        // x should be ObservedData
        assert!(matches!(roles.get(&x), Some(ParameterRole::ObservedData { .. })));

        // mu and sigma should be DistributionParameter
        assert!(matches!(
            roles.get(&mu),
            Some(ParameterRole::DistributionParameter { .. })
        ));
        assert!(matches!(
            roles.get(&sigma),
            Some(ParameterRole::DistributionParameter { .. })
        ));
    }

    #[test]
    fn test_dual_role_detection() {
        let mut builder = GraphBuilder::new();

        // Hierarchical model:
        // mu ~ Normal(0, 1)  (mu is observation)
        // x ~ Normal(mu, 1)  (mu is parameter)
        let zero = builder.add_constant(0.0);
        let one = builder.add_constant(1.0);
        let mu = builder.add_parameter(0, Constraint::Unconstrained);
        let x = builder.add_parameter(1, Constraint::Unconstrained);

        // mu ~ Normal(0, 1)
        let mu_logpdf = builder.add_operation(OpType::NormalLogPdf, vec![mu, zero, one]);

        // x ~ Normal(mu, 1)
        let x_logpdf = builder.add_operation(OpType::NormalLogPdf, vec![x, mu, one]);

        // Total log probability
        let total = builder.add_operation(OpType::Add, vec![mu_logpdf, x_logpdf]);
        builder.mark_as_direct_output(total);

        let graph = builder.build().unwrap();
        let mut analyzer = RoleAnalyzer::new();
        let roles = analyzer.analyze(&graph);

        // mu should have Dual role
        assert!(matches!(roles.get(&mu), Some(ParameterRole::Dual { .. })));

        // x should be ObservedData only
        assert!(matches!(roles.get(&x), Some(ParameterRole::ObservedData { .. })));
    }

    #[test]
    fn test_batch_safety_check() {
        let mut builder = GraphBuilder::new();

        // Create nodes with different roles
        let param_only = builder.add_parameter(0, Constraint::Unconstrained);
        let obs_only = builder.add_parameter(1, Constraint::Unconstrained);
        let dual_role = builder.add_parameter(2, Constraint::Unconstrained);

        let mut roles = FxHashMap::default();
        roles.insert(param_only, ParameterRole::DistributionParameter { operations: vec![] });
        roles.insert(obs_only, ParameterRole::ObservedData { operations: vec![] });
        roles.insert(
            dual_role,
            ParameterRole::Dual {
                as_parameter: vec![],
                as_observation: vec![],
            },
        );

        let analyzer = RoleAnalyzer::new();

        // Safe: only observations and parameters
        assert!(analyzer.can_batch_safely(&[obs_only, param_only], &roles));

        // Unsafe: includes dual-role parameter
        assert!(!analyzer.can_batch_safely(&[obs_only, dual_role], &roles));
    }
}
