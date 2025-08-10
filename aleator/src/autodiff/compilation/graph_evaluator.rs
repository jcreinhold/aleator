//! Graph evaluation engine for forward pass computation.
//!
//! This module implements efficient evaluation of computation graphs,
//! computing node values in topological order with optimized memory usage.

use super::graph::{
    BinaryOp, ComputationGraph, DistributionType, GraphNode, NodeId, SufficientStatsValues, TernaryOp, Transform,
    UnaryOp,
};
use crate::autodiff::error::AutodiffError;
use fxhash::FxHashMap;

/// Memory requirements for graph evaluation.
#[derive(Clone, Debug)]
pub struct GraphMemoryRequirements {
    /// Number of node values to store during evaluation.
    pub num_values: usize,
    /// Number of intermediate values needed for gradient computation.
    pub num_intermediates: usize,
    /// Estimated memory usage in bytes.
    pub estimated_bytes: usize,
}

/// Graph evaluator for forward pass computation.
#[derive(Debug)]
pub struct GraphEvaluator {
    /// The computation graph to evaluate.
    graph: ComputationGraph,
    /// Node values computed during forward pass.
    node_values: FxHashMap<NodeId, f64>,
    /// Parameter values for evaluation.
    param_values: Vec<f64>,
}

impl GraphEvaluator {
    /// Create a new graph evaluator.
    pub fn new(graph: ComputationGraph) -> Self {
        Self {
            graph,
            node_values: FxHashMap::default(),
            param_values: Vec::new(),
        }
    }

    /// Set parameter values for evaluation.
    pub fn set_parameters(&mut self, params: &[f64]) {
        self.param_values = params.to_vec();
    }

    /// Get current parameter values.
    pub fn get_parameter_values(&self) -> &[f64] {
        &self.param_values
    }

    /// Perform forward pass evaluation of the graph.
    ///
    /// Returns the final computed value (typically log probability).
    ///
    /// # Errors
    /// Returns error if node evaluation fails or if the graph structure is invalid.
    pub fn forward(&mut self) -> Result<f64, AutodiffError> {
        // Clear previous values
        self.node_values.clear();

        // Evaluate nodes in topological order
        let order = self.graph.topological_order();
        let mut final_value = 0.0;

        for &node_id in order {
            let node = self
                .graph
                .get_node(node_id)
                .ok_or_else(|| AutodiffError::Graph(format!("Node not found: {node_id}")))?;

            let value = self.evaluate_node(node_id, node)?;
            self.node_values.insert(node_id, value);

            // Accumulate log probability contributions from distributions
            if let GraphNode::Distribution { .. } | GraphNode::SufficientStats { .. } = node {
                final_value += value;
            }
        }

        Ok(final_value)
    }

    /// Get the computed value for a specific node.
    pub fn get_node_value(&self, node_id: NodeId) -> Option<f64> {
        self.node_values.get(&node_id).copied()
    }

    /// Get all computed node values.
    pub fn node_values(&self) -> &FxHashMap<NodeId, f64> {
        &self.node_values
    }

    /// Estimate memory requirements for this graph.
    pub fn estimate_memory_requirements(&self) -> GraphMemoryRequirements {
        let num_nodes = self.graph.len();

        // Estimate storage needs
        let num_values = num_nodes; // One value per node
        let num_intermediates = num_nodes / 2; // Rough estimate for backward pass
        #[allow(clippy::arithmetic_side_effects)] // Simple multiplication, no overflow risk
        let estimated_bytes = num_values * 8 + num_intermediates * 8; // f64 = 8 bytes

        GraphMemoryRequirements {
            num_values,
            num_intermediates,
            estimated_bytes,
        }
    }

    /// Evaluate a single node.
    fn evaluate_node(&self, _node_id: NodeId, node: &GraphNode) -> Result<f64, AutodiffError> {
        match node {
            GraphNode::Parameter {
                param_idx,
                transform,
                is_constrained,
            } => self.evaluate_parameter(*param_idx, *transform, *is_constrained),
            GraphNode::Constant { value } => Ok(*value),
            GraphNode::Binary { op, lhs, rhs } => self.evaluate_binary_op(*op, *lhs, *rhs),
            GraphNode::Unary { op, operand } => self.evaluate_unary_op(*op, *operand),
            GraphNode::Ternary { op, a, b, c } => self.evaluate_ternary_op(*op, *a, *b, *c),
            GraphNode::Distribution { dist_type, x, params } => self.evaluate_distribution(dist_type, *x, params),
            GraphNode::SufficientStats {
                dist_type,
                stats,
                params,
            } => self.evaluate_sufficient_stats(dist_type, stats, params),
        }
    }

    /// Evaluate a parameter node.
    fn evaluate_parameter(
        &self,
        param_idx: usize,
        transform: Transform,
        is_constrained: bool,
    ) -> Result<f64, AutodiffError> {
        if param_idx >= self.param_values.len() {
            #[allow(clippy::arithmetic_side_effects)]
            return Err(AutodiffError::ParameterCount {
                expected: param_idx + 1,
                actual: self.param_values.len(),
            });
        }

        #[allow(clippy::indexing_slicing)] // Bounds checked above
        let unconstrained_value = self.param_values[param_idx];

        if is_constrained {
            // Apply transform to get constrained value
            match transform {
                Transform::Identity => Ok(unconstrained_value),
                Transform::Exp => Ok(unconstrained_value.exp()),
                Transform::Sigmoid => {
                    // Sigmoid: 1 / (1 + exp(-x))
                    Ok(1.0 / (1.0 + (-unconstrained_value).exp()))
                }
            }
        } else {
            // Return unconstrained value
            Ok(unconstrained_value)
        }
    }

    /// Evaluate a binary operation.
    fn evaluate_binary_op(&self, op: BinaryOp, lhs: NodeId, rhs: NodeId) -> Result<f64, AutodiffError> {
        let lhs_val = self.get_node_value_or_error(lhs)?;
        let rhs_val = self.get_node_value_or_error(rhs)?;

        let result = match op {
            BinaryOp::Add => lhs_val + rhs_val,
            BinaryOp::Sub => lhs_val - rhs_val,
            BinaryOp::Mul => lhs_val * rhs_val,
            BinaryOp::Div => {
                if rhs_val.abs() < f64::EPSILON {
                    // Handle division by zero
                    if lhs_val > 0.0 {
                        f64::INFINITY
                    } else if lhs_val < 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        f64::NAN
                    }
                } else {
                    lhs_val / rhs_val
                }
            }
            BinaryOp::Min => lhs_val.min(rhs_val),
            BinaryOp::Max => lhs_val.max(rhs_val),
        };

        Ok(result)
    }

    /// Evaluate a ternary operation.
    fn evaluate_ternary_op(&self, op: TernaryOp, a: NodeId, b: NodeId, c: NodeId) -> Result<f64, AutodiffError> {
        let a_val = self.get_node_value_or_error(a)?;
        let b_val = self.get_node_value_or_error(b)?;
        let c_val = self.get_node_value_or_error(c)?;

        let result = match op {
            TernaryOp::MulAdd => a_val.mul_add(b_val, c_val),  // a * b + c
            TernaryOp::MulSub => a_val.mul_add(b_val, -c_val), // a * b - c
            TernaryOp::Clamp => a_val.clamp(b_val, c_val),     // clamp(x, min, max)
        };

        Ok(result)
    }

    /// Evaluate a unary operation.
    fn evaluate_unary_op(&self, op: UnaryOp, operand: NodeId) -> Result<f64, AutodiffError> {
        let operand_val = self.get_node_value_or_error(operand)?;

        let result = match op {
            UnaryOp::Neg => -operand_val,
            UnaryOp::Log => {
                if operand_val <= 0.0 {
                    f64::NEG_INFINITY
                } else {
                    operand_val.ln()
                }
            }
            UnaryOp::Exp => operand_val.exp(),
            UnaryOp::Sqrt => {
                if operand_val < 0.0 {
                    f64::NAN
                } else {
                    operand_val.sqrt()
                }
            }
            UnaryOp::Sigmoid => 1.0 / (1.0 + (-operand_val).exp()),
            UnaryOp::Logit => {
                // logit(x) = log(x / (1 - x))
                if operand_val <= 0.0 || operand_val >= 1.0 {
                    f64::NAN
                } else {
                    (operand_val / (1.0 - operand_val)).ln()
                }
            }
            UnaryOp::Softplus => {
                // softplus(x) = log(1 + exp(x))
                // Numerically stable implementation
                if operand_val > 30.0 {
                    operand_val
                } else {
                    operand_val.exp().ln_1p()
                }
            }
        };

        Ok(result)
    }

    /// Evaluate a distribution log-pdf.
    #[allow(clippy::indexing_slicing)]
    fn evaluate_distribution(
        &self,
        dist_type: &DistributionType,
        x_node: NodeId,
        param_nodes: &[NodeId],
    ) -> Result<f64, AutodiffError> {
        let x = self.get_node_value_or_error(x_node)?;

        match dist_type {
            DistributionType::Normal => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Normal distribution requires 2 parameters (mu, sigma)".to_string(),
                    ));
                }
                let mu = self.get_node_value_or_error(param_nodes[0])?;
                let sigma = self.get_node_value_or_error(param_nodes[1])?;

                if sigma <= 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }

                let diff = x - mu;
                let log_prob =
                    -0.5 * (diff * diff / (sigma * sigma) + (2.0 * std::f64::consts::PI * sigma * sigma).ln());
                Ok(log_prob)
            }
            DistributionType::Gamma => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Gamma distribution requires 2 parameters (alpha, beta)".to_string(),
                    ));
                }
                let alpha = self.get_node_value_or_error(param_nodes[0])?;
                let beta = self.get_node_value_or_error(param_nodes[1])?;

                if alpha <= 0.0 || beta <= 0.0 || x <= 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }

                // Gamma log-pdf: (alpha - 1) * log(x) - beta * x + alpha * log(beta) - log_gamma(alpha)
                let log_prob =
                    alpha.mul_add(beta.ln(), (alpha - 1.0).mul_add(x.ln(), -(beta * x))) - Self::log_gamma(alpha);
                Ok(log_prob)
            }
            DistributionType::Beta => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Beta distribution requires 2 parameters (alpha, beta)".to_string(),
                    ));
                }
                let alpha = self.get_node_value_or_error(param_nodes[0])?;
                let beta = self.get_node_value_or_error(param_nodes[1])?;

                if alpha <= 0.0 || beta <= 0.0 || x <= 0.0 || x >= 1.0 {
                    return Ok(f64::NEG_INFINITY);
                }

                // Beta log-pdf: (alpha - 1) * log(x) + (beta - 1) * log(1 - x) - log_beta(alpha, beta)
                let log_prob =
                    (alpha - 1.0).mul_add(x.ln(), (beta - 1.0) * (1.0 - x).ln()) - Self::log_beta(alpha, beta);
                Ok(log_prob)
            }
            DistributionType::Uniform => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Uniform distribution requires 2 parameters (min, max)".to_string(),
                    ));
                }
                let min = self.get_node_value_or_error(param_nodes[0])?;
                let max = self.get_node_value_or_error(param_nodes[1])?;

                if min >= max {
                    return Ok(f64::NEG_INFINITY);
                }

                if x < min || x > max {
                    Ok(f64::NEG_INFINITY)
                } else {
                    Ok(-(max - min).ln())
                }
            }
            DistributionType::Bernoulli => {
                if param_nodes.len() != 1 {
                    return Err(AutodiffError::Graph(
                        "Bernoulli distribution requires 1 parameter (p)".to_string(),
                    ));
                }
                let p = self.get_node_value_or_error(param_nodes[0])?;

                if p <= 0.0 || p >= 1.0 {
                    return Ok(f64::NEG_INFINITY);
                }

                let log_prob = if (x - 1.0).abs() < f64::EPSILON {
                    p.ln()
                } else if x.abs() < f64::EPSILON {
                    (1.0 - p).ln()
                } else {
                    f64::NEG_INFINITY
                };
                Ok(log_prob)
            }
        }
    }

    /// Evaluate sufficient statistics for batch observations.
    #[allow(clippy::indexing_slicing)]
    fn evaluate_sufficient_stats(
        &self,
        dist_type: &DistributionType,
        stats: &SufficientStatsValues,
        param_nodes: &[NodeId],
    ) -> Result<f64, AutodiffError> {
        match (dist_type, stats) {
            (DistributionType::Normal, SufficientStatsValues::Normal { sum, sum_sq, count }) => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Normal sufficient stats requires 2 parameters (mu, sigma)".to_string(),
                    ));
                }
                let mu = self.get_node_value_or_error(param_nodes[0])?;
                let sigma = self.get_node_value_or_error(param_nodes[1])?;

                if sigma <= 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }

                let n = *count as f64;
                let sigma_sq = sigma * sigma;

                // Sufficient statistics log-likelihood:
                // -n/2 * log(2π) - n * log(σ) - 1/(2σ²) * (sum_sq - 2*μ*sum + n*μ²)
                let log_prob = (0.5 / sigma_sq).mul_add(
                    -(n * mu).mul_add(mu, sum_sq - 2.0 * mu * sum),
                    (-0.5 * n).mul_add((2.0 * std::f64::consts::PI).ln(), -(n * sigma.ln())),
                );

                Ok(log_prob)
            }
            (DistributionType::Bernoulli, SufficientStatsValues::Bernoulli { successes, count }) => {
                if param_nodes.len() != 1 {
                    return Err(AutodiffError::Graph(
                        "Bernoulli sufficient stats requires 1 parameter (p)".to_string(),
                    ));
                }
                let p = self.get_node_value_or_error(param_nodes[0])?;

                if p <= 0.0 || p >= 1.0 {
                    return Ok(f64::NEG_INFINITY);
                }

                let s = *successes as f64;
                let n = *count as f64;

                // Sufficient statistics log-likelihood: s * log(p) + (n - s) * log(1 - p)
                let log_prob = s.mul_add(p.ln(), (n - s) * (1.0 - p).ln());
                Ok(log_prob)
            }
            (DistributionType::Gamma, SufficientStatsValues::Gamma { sum, sum_log, count }) => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Gamma sufficient stats requires 2 parameters (alpha, beta)".to_string(),
                    ));
                }
                let alpha = self.get_node_value_or_error(param_nodes[0])?;
                let beta = self.get_node_value_or_error(param_nodes[1])?;

                if alpha <= 0.0 || beta <= 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }

                let n = *count as f64;

                // Sufficient statistics log-likelihood:
                // n * (alpha * log(beta) - log_gamma(alpha)) + (alpha - 1) * sum_log - beta * sum
                let log_prob = n.mul_add(
                    alpha.mul_add(beta.ln(), -Self::log_gamma(alpha)),
                    (alpha - 1.0) * sum_log,
                ) - beta * sum;

                Ok(log_prob)
            }
            _ => Err(AutodiffError::Graph(
                "Mismatched distribution type and sufficient statistics".to_string(),
            )),
        }
    }

    /// Get node value or return error.
    fn get_node_value_or_error(&self, node_id: NodeId) -> Result<f64, AutodiffError> {
        self.node_values
            .get(&node_id)
            .copied()
            .ok_or_else(|| AutodiffError::Graph(format!("Node value not computed: {node_id}")))
    }

    /// Approximate log gamma function (for gamma distribution).
    fn log_gamma(x: f64) -> f64 {
        if x < 1.0 {
            // Use recurrence relation: Γ(x) = Γ(x+1) / x
            Self::log_gamma(x + 1.0) - x.ln()
        } else {
            // Stirling's approximation for x >= 1
            0.5f64.mul_add((2.0 * std::f64::consts::PI).ln(), (x - 0.5).mul_add(x.ln(), -x))
        }
    }

    /// Log beta function.
    fn log_beta(a: f64, b: f64) -> f64 {
        Self::log_gamma(a) + Self::log_gamma(b) - Self::log_gamma(a + b)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]
    use super::*;
    use crate::autodiff::compilation::graph_builder::GraphBuilder;
    use approx::assert_relative_eq;

    #[test]
    fn test_simple_arithmetic_evaluation() {
        let mut builder = GraphBuilder::new();

        // Build: f(x) = x + 2.0
        let param = builder.add_parameter(0, Transform::Identity, false);
        let constant = builder.add_constant(2.0);
        let result = builder.add(param, constant);

        let graph = builder.build().unwrap();
        let mut evaluator = GraphEvaluator::new(graph);

        // Set parameter x = 3.0
        evaluator.set_parameters(&[3.0]);

        // Evaluate should return log probability (0.0 since no distributions)
        let log_prob = evaluator.forward().unwrap();
        assert_relative_eq!(log_prob, 0.0);

        // Check that result node has value 5.0
        let result_value = evaluator.get_node_value(result).unwrap();
        assert_relative_eq!(result_value, 5.0);
    }

    #[test]
    fn test_parameter_transforms() {
        let mut builder = GraphBuilder::new();

        // Add unconstrained and constrained versions of same parameter
        let unconstrained = builder.add_parameter(0, Transform::Exp, false);
        let constrained = builder.add_parameter(0, Transform::Exp, true);

        let graph = builder.build().unwrap();
        let mut evaluator = GraphEvaluator::new(graph);

        // Set parameter to ln(2) ≈ 0.693
        evaluator.set_parameters(&[2.0_f64.ln()]);

        evaluator.forward().unwrap();

        // Unconstrained should be ln(2)
        let unconstrained_value = evaluator.get_node_value(unconstrained).unwrap();
        assert!((unconstrained_value - 2.0_f64.ln()).abs() < 1e-10);

        // Constrained should be exp(ln(2)) = 2
        let constrained_value = evaluator.get_node_value(constrained).unwrap();
        assert!((constrained_value - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_normal_distribution_evaluation() {
        let mut builder = GraphBuilder::new();

        let x = builder.add_constant(1.0);
        let mu = builder.add_constant(0.0);
        let sigma = builder.add_constant(1.0);

        let _normal_log_pdf = builder.normal_log_pdf(x, mu, sigma);

        let graph = builder.build().unwrap();
        let mut evaluator = GraphEvaluator::new(graph);

        let log_prob = evaluator.forward().unwrap();

        // Normal(1; 0, 1) log-pdf ≈ -0.5 * (1 + ln(2π)) ≈ -1.4189
        let expected = -0.5 * (1.0 + (2.0 * std::f64::consts::PI).ln());
        assert!((log_prob - expected).abs() < 1e-10);
    }

    #[test]
    fn test_memory_requirements() {
        let mut builder = GraphBuilder::new();

        let param = builder.add_parameter(0, Transform::Identity, false);
        let const1 = builder.add_constant(2.0);
        let const2 = builder.add_constant(3.0);
        let add = builder.add(param, const1);
        let _mul = builder.mul(add, const2);

        let graph = builder.build().unwrap();
        let evaluator = GraphEvaluator::new(graph);

        let requirements = evaluator.estimate_memory_requirements();
        assert_eq!(requirements.num_values, 5); // 5 nodes
        assert_eq!(requirements.num_intermediates, 2); // Rough estimate
        assert_eq!(requirements.estimated_bytes, 5 * 8 + 2 * 8); // f64 = 8 bytes
    }
}
