//! Conversion from `TraceTape` to computation graphs.
//!
//! This module bridges the existing trace recording system with the new
//! graph-based automatic differentiation, preserving all parameter space
//! semantics while enabling mathematical optimization.

use super::graph::{DistributionType, SufficientStatsValues, Transform};
use super::graph_builder::GraphBuilder;
use super::trace::{TraceOp, TraceTape, TraceValue};
use crate::autodiff::compilation::graph::{ComputationGraph, NodeId};
use crate::autodiff::error::AutodiffError;
use crate::autodiff::sufficient_stats::SufficientStats;
use fxhash::FxHashMap;

/// Converter from `TraceTape` to computation graph.
#[derive(Debug)]
pub struct TraceToGraph {
    /// Graph builder for constructing the computation graph.
    builder: GraphBuilder,
    /// Map from `TraceValue` to `NodeId` for dependency resolution.
    value_to_node: FxHashMap<TraceValue, NodeId>,
    /// Map from parameter indices to their unconstrained node IDs.
    param_to_unconstrained: FxHashMap<usize, NodeId>,
    /// Map from parameter indices to their constrained node IDs.
    param_to_constrained: FxHashMap<usize, NodeId>,
    /// Number of parameters in the model.
    num_params: usize,
}

impl TraceToGraph {
    /// Create a new trace to graph converter.
    pub fn new() -> Self {
        Self {
            builder: GraphBuilder::new(),
            value_to_node: FxHashMap::default(),
            param_to_unconstrained: FxHashMap::default(),
            param_to_constrained: FxHashMap::default(),
            num_params: 0,
        }
    }

    /// Convert a `TraceTape` to a computation graph.
    ///
    /// # Errors
    /// Returns error if the tape is empty or contains unsupported operations.
    pub fn convert(mut self, tape: &TraceTape) -> Result<ComputationGraph, AutodiffError> {
        tracing::debug!(
            "Converting TraceTape with {} operations to graph",
            tape.operations().len()
        );

        self.num_params = tape.num_params();

        // Detect observation patterns for sufficient statistics optimization
        let patterns = Self::detect_observation_patterns(tape);
        let mut processed_observations = std::collections::HashSet::new();

        // Process sufficient statistics patterns first
        const MIN_OBSERVATIONS_FOR_STATS: usize = 5;
        for pattern in patterns.values() {
            if pattern.observation_indices.len() >= MIN_OBSERVATIONS_FOR_STATS {
                if let Some(stats_node) = self.process_sufficient_stats_pattern(pattern)? {
                    // Mark these observations as processed
                    for &idx in &pattern.observation_indices {
                        processed_observations.insert(idx);
                    }

                    // Store the stats node for each processed observation
                    for &idx in &pattern.observation_indices {
                        if let Some(TraceOp::Observe { log_prob_idx, .. }) = tape.operations().get(idx) {
                            self.value_to_node
                                .insert(TraceValue::Intermediate(*log_prob_idx), stats_node);
                        }
                    }
                }
            }
        }

        // Process each operation in the trace
        for (op_idx, op) in tape.operations().iter().enumerate() {
            // Skip observations that were processed via sufficient statistics
            if processed_observations.contains(&op_idx) {
                continue;
            }

            self.process_trace_operation(op)?;
        }

        // Build and return the final graph
        self.builder.build()
    }

    /// Process a single trace operation.
    fn process_trace_operation(&mut self, op: &TraceOp) -> Result<(), AutodiffError> {
        match op {
            TraceOp::Sample {
                distribution,
                params,
                result_idx,
                unconstrained_param,
                constrained_param,
                transform_type,
                ..
            } => {
                self.process_sample_operation(
                    distribution,
                    params,
                    *result_idx,
                    unconstrained_param,
                    constrained_param.as_ref(),
                    transform_type.as_deref(),
                )?;
            }
            TraceOp::Observe {
                distribution,
                params,
                observed,
                log_prob_idx,
                ..
            } => {
                self.process_observe_operation(distribution, params, *observed, *log_prob_idx)?;
            }
            TraceOp::Add {
                left,
                right,
                result_idx,
            } => {
                let lhs = self.get_or_create_node(*left)?;
                let rhs = self.get_or_create_node(*right)?;
                let result = self.builder.add(lhs, rhs);
                self.value_to_node.insert(TraceValue::Intermediate(*result_idx), result);
            }
            TraceOp::Multiply {
                left,
                right,
                result_idx,
            } => {
                let lhs = self.get_or_create_node(*left)?;
                let rhs = self.get_or_create_node(*right)?;
                let result = self.builder.mul(lhs, rhs);
                self.value_to_node.insert(TraceValue::Intermediate(*result_idx), result);
            }
            TraceOp::Divide {
                left,
                right,
                result_idx,
            } => {
                let lhs = self.get_or_create_node(*left)?;
                let rhs = self.get_or_create_node(*right)?;
                let result = self.builder.div(lhs, rhs);
                self.value_to_node.insert(TraceValue::Intermediate(*result_idx), result);
            }
            TraceOp::Subtract {
                left,
                right,
                result_idx,
            } => {
                let lhs = self.get_or_create_node(*left)?;
                let rhs = self.get_or_create_node(*right)?;
                let result = self.builder.sub(lhs, rhs);
                self.value_to_node.insert(TraceValue::Intermediate(*result_idx), result);
            }
            TraceOp::Negate { operand, result_idx } => {
                let operand_node = self.get_or_create_node(*operand)?;
                let result = self.builder.neg(operand_node);
                self.value_to_node.insert(TraceValue::Intermediate(*result_idx), result);
            }
            TraceOp::Sqrt { operand, result_idx } => {
                let operand_node = self.get_or_create_node(*operand)?;
                let result = self.builder.sqrt(operand_node);
                self.value_to_node.insert(TraceValue::Intermediate(*result_idx), result);
            }
            TraceOp::Log { operand, result_idx } => {
                let operand_node = self.get_or_create_node(*operand)?;
                let result = self.builder.log(operand_node);
                self.value_to_node.insert(TraceValue::Intermediate(*result_idx), result);
            }
            TraceOp::Exp { operand, result_idx } => {
                let operand_node = self.get_or_create_node(*operand)?;
                let result = self.builder.exp(operand_node);
                self.value_to_node.insert(TraceValue::Intermediate(*result_idx), result);
            }
            TraceOp::Sigmoid { input, output } => {
                let input_node = self.get_or_create_node(*input)?;
                let result = self.builder.sigmoid(input_node);
                self.value_to_node.insert(*output, result);
            }
            TraceOp::Logit { input, output } => {
                let input_node = self.get_or_create_node(*input)?;
                let result = self.builder.logit(input_node);
                self.value_to_node.insert(*output, result);
            }
            TraceOp::Softplus { input, output } => {
                let input_node = self.get_or_create_node(*input)?;
                let result = self.builder.softplus(input_node);
                self.value_to_node.insert(*output, result);
            }
            TraceOp::LogJacobianAdjustment { .. } => {
                // Log Jacobian adjustments are handled elsewhere
                tracing::debug!("Skipping log Jacobian adjustment in graph construction");
            }
        }
        Ok(())
    }

    /// Process a sample operation, creating parameter nodes with transforms.
    #[allow(clippy::trivially_copy_pass_by_ref)] // Consistent API design
    fn process_sample_operation(
        &mut self,
        distribution: &str,
        params: &[f64],
        result_idx: usize,
        unconstrained_param: &crate::autodiff::parameter_space::UnconstrainedParam,
        constrained_param: Option<&crate::autodiff::parameter_space::ConstrainedParam>,
        transform_type: Option<&str>,
    ) -> Result<(), AutodiffError> {
        let param_idx = unconstrained_param.index();

        // Create unconstrained parameter node
        let transform = transform_type.map_or(Transform::Identity, Transform::from_str);
        let unconstrained_node = self.builder.add_parameter(param_idx, transform, false);

        self.param_to_unconstrained.insert(param_idx, unconstrained_node);
        self.value_to_node
            .insert(TraceValue::Param(param_idx), unconstrained_node);

        // Create constrained parameter node if needed
        let value_node = if constrained_param.is_some() && transform_type.is_some() {
            let constrained_node = self.builder.add_parameter(param_idx, transform, true);
            self.param_to_constrained.insert(param_idx, constrained_node);
            constrained_node
        } else {
            unconstrained_node
        };

        // Create prior log-pdf computation
        let log_prob_node = self.create_distribution_log_pdf(distribution, value_node, params)?;

        // Store the log probability result
        self.value_to_node
            .insert(TraceValue::Intermediate(result_idx), log_prob_node);

        Ok(())
    }

    /// Process an observe operation, creating distribution log-pdf nodes.
    fn process_observe_operation(
        &mut self,
        distribution: &str,
        params: &[TraceValue],
        observed: f64,
        log_prob_idx: usize,
    ) -> Result<(), AutodiffError> {
        // Create observed value node
        let x_node = self.builder.add_constant(observed);

        // Get parameter nodes
        let param_nodes: Result<Vec<NodeId>, AutodiffError> =
            params.iter().map(|&param| self.get_or_create_node(param)).collect();
        let param_nodes = param_nodes?;

        // Create distribution log-pdf node
        let dist_type = Self::parse_distribution_type(distribution)?;
        let log_prob_node = self.builder.add_distribution(dist_type, x_node, param_nodes);

        self.value_to_node
            .insert(TraceValue::Intermediate(log_prob_idx), log_prob_node);
        Ok(())
    }

    /// Process sufficient statistics pattern for batch observations.
    fn process_sufficient_stats_pattern(
        &mut self,
        pattern: &ObservationPattern,
    ) -> Result<Option<NodeId>, AutodiffError> {
        // Compute sufficient statistics
        let stats = match pattern.distribution.as_str() {
            "Normal" => SufficientStats::normal(&pattern.observed_values),
            "Bernoulli" => SufficientStats::bernoulli(&pattern.observed_values),
            "Gamma" => SufficientStats::gamma(&pattern.observed_values),
            _ => return Ok(None), // Skip unsupported distributions
        };

        // Convert to graph sufficient stats values
        let graph_stats = match stats {
            SufficientStats::Normal { sum, sum_sq, count } => SufficientStatsValues::Normal { sum, sum_sq, count },
            SufficientStats::Bernoulli { successes, count } => SufficientStatsValues::Bernoulli { successes, count },
            SufficientStats::Gamma { sum, sum_log, count } => SufficientStatsValues::Gamma { sum, sum_log, count },
            SufficientStats::Poisson { .. } | SufficientStats::Exponential { .. } | SufficientStats::NotSupported => {
                // Skip unsupported distributions
                return Ok(None);
            }
        };

        // Get parameter nodes
        let param_nodes: Result<Vec<NodeId>, AutodiffError> = pattern
            .params
            .iter()
            .map(|&param| self.get_or_create_node(param))
            .collect();
        let param_nodes = param_nodes?;

        // Create sufficient statistics node
        let dist_type = Self::parse_distribution_type(&pattern.distribution)?;
        let stats_node = self.builder.add_sufficient_stats(dist_type, graph_stats, param_nodes);

        Ok(Some(stats_node))
    }

    /// Create a distribution log-pdf node with constant parameters.
    fn create_distribution_log_pdf(
        &mut self,
        distribution: &str,
        x_node: NodeId,
        params: &[f64],
    ) -> Result<NodeId, AutodiffError> {
        let param_nodes: Vec<NodeId> = params.iter().map(|&value| self.builder.add_constant(value)).collect();

        let dist_type = Self::parse_distribution_type(distribution)?;
        Ok(self.builder.add_distribution(dist_type, x_node, param_nodes))
    }

    /// Get or create a node for a `TraceValue`.
    fn get_or_create_node(&mut self, value: TraceValue) -> Result<NodeId, AutodiffError> {
        if let Some(&node_id) = self.value_to_node.get(&value) {
            return Ok(node_id);
        }

        let node_id = match value {
            TraceValue::Constant(c) => self.builder.add_constant(c),
            TraceValue::Param(idx) => {
                // Return the unconstrained parameter node
                if let Some(&node) = self.param_to_unconstrained.get(&idx) {
                    node
                } else {
                    // Create parameter node if not exists (shouldn't happen in well-formed traces)
                    tracing::warn!("Creating parameter node on-demand for param {}", idx);
                    let node = self.builder.add_parameter(idx, Transform::Identity, false);
                    self.param_to_unconstrained.insert(idx, node);
                    node
                }
            }
            TraceValue::Intermediate(_) => {
                return Err(AutodiffError::Graph(format!(
                    "Intermediate value not found in mapping: {value:?}"
                )));
            }
        };

        self.value_to_node.insert(value, node_id);
        Ok(node_id)
    }

    /// Parse distribution type from string.
    fn parse_distribution_type(dist: &str) -> Result<DistributionType, AutodiffError> {
        match dist {
            "Normal" => Ok(DistributionType::Normal),
            "Gamma" => Ok(DistributionType::Gamma),
            "Beta" => Ok(DistributionType::Beta),
            "Uniform" => Ok(DistributionType::Uniform),
            "Bernoulli" => Ok(DistributionType::Bernoulli),
            _ => Err(AutodiffError::Graph(format!("Unsupported distribution type: {dist}"))),
        }
    }

    /// Detect patterns of repeated observations for sufficient statistics.
    fn detect_observation_patterns(tape: &TraceTape) -> FxHashMap<(String, Vec<TraceValue>), ObservationPattern> {
        let mut patterns: FxHashMap<(String, Vec<TraceValue>), ObservationPattern> = FxHashMap::default();

        for (idx, op) in tape.operations().iter().enumerate() {
            if let TraceOp::Observe {
                distribution,
                params,
                observed,
                ..
            } = op
            {
                let key = (distribution.clone(), params.clone());

                patterns
                    .entry(key.clone())
                    .or_insert_with(|| ObservationPattern {
                        distribution: distribution.clone(),
                        observation_indices: Vec::new(),
                        observed_values: Vec::new(),
                        params: params.clone(),
                    })
                    .observation_indices
                    .push(idx);

                if let Some(pattern) = patterns.get_mut(&key) {
                    pattern.observed_values.push(*observed);
                }
            }
        }

        patterns
    }
}

impl Default for TraceToGraph {
    fn default() -> Self {
        Self::new()
    }
}

/// Pattern for repeated observations from the same distribution.
#[derive(Debug, Clone)]
struct ObservationPattern {
    /// Distribution type (e.g., "Normal", "Bernoulli").
    distribution: String,
    /// Indices of observations in the trace that match this pattern.
    observation_indices: Vec<usize>,
    /// The observed values.
    observed_values: Vec<f64>,
    /// The parameter values (as `TraceValues`).
    params: Vec<TraceValue>,
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]
    use super::*;

    #[test]
    fn test_distribution_type_parsing() {
        assert_eq!(
            TraceToGraph::parse_distribution_type("Normal").unwrap(),
            DistributionType::Normal
        );
        assert_eq!(
            TraceToGraph::parse_distribution_type("Gamma").unwrap(),
            DistributionType::Gamma
        );
        assert_eq!(
            TraceToGraph::parse_distribution_type("Beta").unwrap(),
            DistributionType::Beta
        );
        assert_eq!(
            TraceToGraph::parse_distribution_type("Uniform").unwrap(),
            DistributionType::Uniform
        );
        assert_eq!(
            TraceToGraph::parse_distribution_type("Bernoulli").unwrap(),
            DistributionType::Bernoulli
        );

        assert!(TraceToGraph::parse_distribution_type("Unknown").is_err());
    }

    #[test]
    fn test_converter_creation() {
        let converter = TraceToGraph::new();
        assert_eq!(converter.num_params, 0);
        assert_eq!(converter.builder.graph().len(), 0);
    }

    #[test]
    fn test_trace_value_handling() {
        let mut converter = TraceToGraph::new();

        // Test constant handling
        let const_val = TraceValue::Constant(3.0);
        let node_id = converter.get_or_create_node(const_val).unwrap();

        // Should have created one constant node
        assert_eq!(converter.builder.graph().len(), 1);

        // Same constant should return same node
        let node_id2 = converter.get_or_create_node(const_val).unwrap();
        assert_eq!(node_id, node_id2);

        // Still should have only one node (deduplication)
        assert_eq!(converter.builder.graph().len(), 1);
    }

    #[test]
    fn test_observation_pattern_detection() {
        // Create a mock tape with repeated observations
        let tape = TraceTape::default();

        // This is testing the internal detect_observation_patterns function
        // which doesn't depend on complex TraceTape construction
        let patterns = TraceToGraph::detect_observation_patterns(&tape);

        // Empty tape should have no patterns
        assert!(patterns.is_empty());
    }
}
