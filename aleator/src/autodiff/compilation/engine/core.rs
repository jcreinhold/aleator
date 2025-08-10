//! Core automatic differentiation engine implementation.
//!
//! This module contains the main `AutoDiffEngine` struct and the backward pass
//! logic for computing gradients via reverse-mode automatic differentiation.

use super::adjoint_storage::AdjointStorage;
use super::gradient_math::{
    bernoulli_gradient, beta_gradients, compute_transform_derivative, gamma_gradients, normal_gradients,
    uniform_gradients,
};
use crate::autodiff::compilation::graph::{
    BinaryOp, ComputationGraph, DistributionType, GraphNode, NodeId, SufficientStatsValues, TernaryOp, UnaryOp,
};
use crate::autodiff::compilation::graph_evaluator::{GraphEvaluator, GraphMemoryRequirements};
use crate::autodiff::error::AutodiffError;
use crate::autodiff::safe_math::{safe_div, safe_exp, safe_sqrt};
use aleator_core::math::digamma;

/// Automatic differentiation engine for computing gradients.
///
/// This engine implements reverse-mode automatic differentiation (backpropagation)
/// to compute gradients of a computation graph with respect to its parameters.
#[derive(Debug)]
pub struct AutoDiffEngine {
    /// The computation graph to differentiate.
    graph: ComputationGraph,
    /// Forward pass evaluator.
    evaluator: GraphEvaluator,
    /// Optimized adjoint storage.
    adjoint_storage: AdjointStorage,
    /// Parameter gradients (∂L/∂param).
    parameter_gradients: Vec<f64>,
}

impl AutoDiffEngine {
    /// Create a new automatic differentiation engine.
    ///
    /// # Errors
    /// Returns error if memory allocation fails for adjoint storage.
    pub fn new(graph: ComputationGraph) -> Result<Self, AutodiffError> {
        let evaluator = GraphEvaluator::new(graph.clone());
        let adjoint_storage = AdjointStorage::new(&graph)?;

        Ok(Self {
            graph,
            evaluator,
            adjoint_storage,
            parameter_gradients: Vec::new(),
        })
    }

    /// Compute forward pass and gradients for given parameters.
    ///
    /// Returns (`log_probability`, gradients) where gradients[i] = ∂L/∂param[i].
    ///
    /// # Errors
    /// Returns error if forward pass evaluation fails or gradient computation fails.
    pub fn forward_and_backward(&mut self, params: &[f64]) -> Result<(f64, Vec<f64>), AutodiffError> {
        // Forward pass - compute all node values
        self.evaluator.set_parameters(params);
        let log_prob = self.evaluator.forward()?;

        // Backward pass - compute all gradients
        self.backward_pass()?;

        Ok((log_prob, self.parameter_gradients.clone()))
    }

    /// Get memory requirements for this computation.
    pub fn memory_requirements(&self) -> GraphMemoryRequirements {
        self.evaluator.estimate_memory_requirements()
    }

    /// Perform backward pass to compute all gradients automatically.
    fn backward_pass(&mut self) -> Result<(), AutodiffError> {
        // Clear previous gradients
        self.adjoint_storage.clear();

        // Find maximum parameter index to size gradient vector correctly
        let max_param_idx = self
            .graph
            .parameter_nodes()
            .iter()
            .filter_map(|&node_id| {
                self.graph.get_node(node_id).and_then(|node| {
                    if let GraphNode::Parameter { param_idx, .. } = node {
                        Some(*param_idx)
                    } else {
                        None
                    }
                })
            })
            .max()
            .unwrap_or(0);

        // Safe: max_param_idx + 1 won't overflow for reasonable parameter counts
        self.parameter_gradients = vec![0.0; max_param_idx.saturating_add(1)];

        // Seed gradient: ∂L/∂L = 1.0 (gradient of output w.r.t. itself)
        let topological_order = self.graph.topological_order().to_vec(); // Clone to avoid borrow issues

        // Check if we have an explicit output node (non-probabilistic mode)
        if let Some(output_node) = self.graph.output_node() {
            // Non-probabilistic mode: seed the output node with gradient 1.0
            self.adjoint_storage.accumulate(output_node, 1.0)?;
            tracing::trace!("Seeded output node {:?} with gradient 1.0", output_node);
        } else {
            // Probabilistic mode: seed all distribution nodes
            // The log probability is the sum of all distribution log-pdf contributions
            for &node_id in &topological_order {
                if let Some(node) = self.graph.get_node(node_id) {
                    if matches!(node, GraphNode::Distribution { .. } | GraphNode::SufficientStats { .. }) {
                        self.adjoint_storage.accumulate(node_id, 1.0)?;
                    }
                }
            }
        }

        // Process nodes in reverse topological order for backpropagation
        for &node_id in topological_order.iter().rev() {
            // Skip nodes that don't have gradients flowing through them
            if self.adjoint_storage.get(node_id).is_none() {
                continue;
            }

            // Clone the node to avoid borrow checker issues
            if let Some(node) = self.graph.get_node(node_id).cloned() {
                self.backward_node(node_id, &node)?;
            }
        }

        Ok(())
    }

    /// Process a single node during backward pass.
    #[allow(clippy::indexing_slicing)] // All array accesses are bounds checked
    fn backward_node(&mut self, node_id: NodeId, node: &GraphNode) -> Result<(), AutodiffError> {
        let adjoint = self.adjoint_storage.get(node_id).unwrap_or(0.0);

        match node {
            GraphNode::Parameter {
                param_idx,
                transform,
                is_constrained,
            } => {
                // For constrained parameters, apply transform chain rule
                let final_adjoint = if *is_constrained {
                    // Apply chain rule: ∂L/∂u = ∂L/∂c * ∂c/∂u
                    let param_values = self.evaluator.get_parameter_values();
                    let unconstrained_value = if *param_idx < param_values.len() {
                        param_values[*param_idx]
                    } else {
                        0.0 // Fallback for edge cases
                    };

                    let transform_derivative = compute_transform_derivative(*transform, unconstrained_value);
                    adjoint * transform_derivative
                } else {
                    adjoint
                };

                // Accumulate gradient for this parameter
                if *param_idx < self.parameter_gradients.len() {
                    self.parameter_gradients[*param_idx] += final_adjoint;
                }
            }
            GraphNode::Constant { .. } => {
                // Constants don't propagate gradients
            }
            GraphNode::Binary { op, lhs, rhs } => {
                self.backward_binary_op(*op, *lhs, *rhs, adjoint)?;
            }
            GraphNode::Unary { op, operand } => {
                self.backward_unary_op(*op, *operand, adjoint)?;
            }
            GraphNode::Ternary { op, a, b, c } => {
                self.backward_ternary_op(*op, *a, *b, *c, adjoint)?;
            }
            GraphNode::Distribution { dist_type, x, params } => {
                self.backward_distribution(*dist_type, *x, params, adjoint)?;
            }
            GraphNode::SufficientStats {
                dist_type,
                stats,
                params,
            } => {
                self.backward_sufficient_stats(*dist_type, stats, params, adjoint)?;
            }
        }

        Ok(())
    }

    /// Backward pass for binary operations using chain rule.
    fn backward_binary_op(
        &mut self,
        op: BinaryOp,
        lhs: NodeId,
        rhs: NodeId,
        adjoint: f64,
    ) -> Result<(), AutodiffError> {
        let lhs_val = self.get_node_value(lhs)?;
        let rhs_val = self.get_node_value(rhs)?;

        // Compute local gradients and apply chain rule
        match op {
            BinaryOp::Add => {
                // ∂(a + b)/∂a = 1, ∂(a + b)/∂b = 1
                self.accumulate_adjoint(lhs, adjoint)?;
                self.accumulate_adjoint(rhs, adjoint)?;
            }
            BinaryOp::Sub => {
                // ∂(a - b)/∂a = 1, ∂(a - b)/∂b = -1
                self.accumulate_adjoint(lhs, adjoint)?;
                self.accumulate_adjoint(rhs, -adjoint)?;
            }
            BinaryOp::Mul => {
                // ∂(a × b)/∂a = b, ∂(a × b)/∂b = a
                self.accumulate_adjoint(lhs, adjoint * rhs_val)?;
                self.accumulate_adjoint(rhs, adjoint * lhs_val)?;
            }
            BinaryOp::Div => {
                // ∂(a / b)/∂a = 1/b, ∂(a / b)/∂b = -a/b²
                if rhs_val.abs() > f64::EPSILON {
                    self.accumulate_adjoint(lhs, safe_div(adjoint, rhs_val))?;
                    #[allow(clippy::suspicious_operation_groupings)] // Correct: ∂(a/b)/∂b = -a/b²
                    self.accumulate_adjoint(rhs, safe_div(-adjoint * lhs_val, rhs_val * rhs_val))?;
                }
            }
            BinaryOp::Min => {
                // ∂min(a,b)/∂a = 1 if a < b, 0.5 if a = b, 0 if a > b
                // ∂min(a,b)/∂b = 0 if a < b, 0.5 if a = b, 1 if a > b
                if (lhs_val - rhs_val).abs() < f64::EPSILON {
                    // Equal case: gradient splits equally
                    self.accumulate_adjoint(lhs, adjoint * 0.5)?;
                    self.accumulate_adjoint(rhs, adjoint * 0.5)?;
                } else if lhs_val < rhs_val {
                    self.accumulate_adjoint(lhs, adjoint)?;
                } else {
                    self.accumulate_adjoint(rhs, adjoint)?;
                }
            }
            BinaryOp::Max => {
                // ∂max(a,b)/∂a = 1 if a > b, 0.5 if a = b, 0 if a < b
                // ∂max(a,b)/∂b = 0 if a > b, 0.5 if a = b, 1 if a < b
                if (lhs_val - rhs_val).abs() < f64::EPSILON {
                    // Equal case: gradient splits equally
                    self.accumulate_adjoint(lhs, adjoint * 0.5)?;
                    self.accumulate_adjoint(rhs, adjoint * 0.5)?;
                } else if lhs_val > rhs_val {
                    self.accumulate_adjoint(lhs, adjoint)?;
                } else {
                    self.accumulate_adjoint(rhs, adjoint)?;
                }
            }
        }

        Ok(())
    }

    /// Backward pass for ternary operations.
    fn backward_ternary_op(
        &mut self,
        op: TernaryOp,
        a: NodeId,
        b: NodeId,
        c: NodeId,
        adjoint: f64,
    ) -> Result<(), AutodiffError> {
        let a_val = self.get_node_value(a)?;
        let b_val = self.get_node_value(b)?;
        let c_val = self.get_node_value(c)?;

        match op {
            TernaryOp::MulAdd => {
                // f(a,b,c) = a*b + c
                // ∂f/∂a = b, ∂f/∂b = a, ∂f/∂c = 1
                self.accumulate_adjoint(a, adjoint * b_val)?;
                self.accumulate_adjoint(b, adjoint * a_val)?;
                self.accumulate_adjoint(c, adjoint)?;
            }
            TernaryOp::MulSub => {
                // f(a,b,c) = a*b - c
                // ∂f/∂a = b, ∂f/∂b = a, ∂f/∂c = -1
                self.accumulate_adjoint(a, adjoint * b_val)?;
                self.accumulate_adjoint(b, adjoint * a_val)?;
                self.accumulate_adjoint(c, -adjoint)?;
            }
            TernaryOp::Clamp => {
                // f(x,min,max) = clamp(x, min, max)
                // Gradient flows through x only when min < x < max
                if a_val > b_val && a_val < c_val {
                    // Value is not clamped, gradient flows through
                    self.accumulate_adjoint(a, adjoint)?;
                } else if a_val <= b_val {
                    // Value is clamped to min
                    self.accumulate_adjoint(b, adjoint)?;
                } else {
                    // Value is clamped to max
                    self.accumulate_adjoint(c, adjoint)?;
                }
            }
        }

        Ok(())
    }

    /// Backward pass for unary operations using chain rule.
    fn backward_unary_op(&mut self, op: UnaryOp, operand: NodeId, adjoint: f64) -> Result<(), AutodiffError> {
        let operand_val = self.get_node_value(operand)?;

        let local_gradient = match op {
            UnaryOp::Neg => -1.0, // ∂(-x)/∂x = -1
            UnaryOp::Log => {
                // ∂log(x)/∂x = 1/x for x > 0, undefined otherwise
                if operand_val > 0.0 {
                    1.0 / operand_val
                } else {
                    0.0 // Gradient undefined for non-positive inputs
                }
            }
            UnaryOp::Exp => safe_exp(operand_val), // ∂exp(x)/∂x = exp(x)
            UnaryOp::Sqrt => safe_div(0.5, safe_sqrt(operand_val)), // ∂sqrt(x)/∂x = 1/(2*sqrt(x))
            UnaryOp::Sigmoid => {
                // ∂sigmoid(x)/∂x = sigmoid(x) * (1 - sigmoid(x))
                let s = 1.0 / (1.0 + safe_exp(-operand_val));
                s * (1.0 - s)
            }
            UnaryOp::Logit => {
                // logit(x) = log(x / (1 - x))
                // ∂logit(x)/∂x = 1 / (x * (1 - x))
                if operand_val > 0.0 && operand_val < 1.0 {
                    1.0 / (operand_val * (1.0 - operand_val))
                } else {
                    0.0
                }
            }
            UnaryOp::Softplus => {
                // softplus(x) = log(1 + exp(x))
                // ∂softplus(x)/∂x = sigmoid(x)
                1.0 / (1.0 + safe_exp(-operand_val))
            }
        };

        if local_gradient.is_finite() {
            self.accumulate_adjoint(operand, adjoint * local_gradient)?;
        }

        Ok(())
    }

    /// Backward pass for probability distributions.
    #[allow(clippy::indexing_slicing)] // Parameter indices are bounds-checked via len() checks
    fn backward_distribution(
        &mut self,
        dist_type: DistributionType,
        x_node: NodeId,
        param_nodes: &[NodeId],
        adjoint: f64,
    ) -> Result<(), AutodiffError> {
        let x = self.get_node_value(x_node)?;

        match dist_type {
            DistributionType::Normal => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Normal distribution requires 2 parameters".to_string(),
                    ));
                }
                let mu = self.get_node_value(param_nodes[0])?;
                let sigma = self.get_node_value(param_nodes[1])?;

                let (x_grad, mu_grad, sigma_grad) = normal_gradients(x, mu, sigma);
                self.accumulate_adjoint(x_node, adjoint * x_grad)?;
                self.accumulate_adjoint(param_nodes[0], adjoint * mu_grad)?;
                self.accumulate_adjoint(param_nodes[1], adjoint * sigma_grad)?;
            }
            DistributionType::Gamma => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Gamma distribution requires 2 parameters".to_string(),
                    ));
                }
                let alpha = self.get_node_value(param_nodes[0])?;
                let beta = self.get_node_value(param_nodes[1])?;

                let digamma_alpha = digamma(alpha);
                let (x_grad, alpha_grad, beta_grad) = gamma_gradients(x, alpha, beta, digamma_alpha);

                if x_grad.is_finite() {
                    self.accumulate_adjoint(x_node, adjoint * x_grad)?;
                }
                if alpha_grad.is_finite() {
                    self.accumulate_adjoint(param_nodes[0], adjoint * alpha_grad)?;
                }
                if beta_grad.is_finite() {
                    self.accumulate_adjoint(param_nodes[1], adjoint * beta_grad)?;
                }
            }
            DistributionType::Beta => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Beta distribution requires 2 parameters".to_string(),
                    ));
                }
                let alpha = self.get_node_value(param_nodes[0])?;
                let beta = self.get_node_value(param_nodes[1])?;

                let digamma_alpha = digamma(alpha);
                let digamma_beta = digamma(beta);
                let digamma_sum = digamma(alpha + beta);

                let (x_grad, alpha_grad, beta_grad) =
                    beta_gradients(x, alpha, beta, digamma_alpha, digamma_beta, digamma_sum);

                if x_grad.is_finite() {
                    self.accumulate_adjoint(x_node, adjoint * x_grad)?;
                }
                if alpha_grad.is_finite() {
                    self.accumulate_adjoint(param_nodes[0], adjoint * alpha_grad)?;
                }
                if beta_grad.is_finite() {
                    self.accumulate_adjoint(param_nodes[1], adjoint * beta_grad)?;
                }
            }
            DistributionType::Uniform => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Uniform distribution requires 2 parameters".to_string(),
                    ));
                }
                let min = self.get_node_value(param_nodes[0])?;
                let max = self.get_node_value(param_nodes[1])?;

                let (min_grad, max_grad) = uniform_gradients(x, min, max);
                self.accumulate_adjoint(param_nodes[0], adjoint * min_grad)?;
                self.accumulate_adjoint(param_nodes[1], adjoint * max_grad)?;
            }
            DistributionType::Bernoulli => {
                if param_nodes.len() != 1 {
                    return Err(AutodiffError::Graph(
                        "Bernoulli distribution requires 1 parameter".to_string(),
                    ));
                }
                let p = self.get_node_value(param_nodes[0])?;

                let p_grad = bernoulli_gradient(x, p);
                if p_grad.is_finite() {
                    self.accumulate_adjoint(param_nodes[0], adjoint * p_grad)?;
                }
            }
        }

        Ok(())
    }

    /// Backward pass for sufficient statistics nodes.
    #[allow(clippy::indexing_slicing)] // Parameter indices are bounds-checked via len() checks
    fn backward_sufficient_stats(
        &mut self,
        dist_type: DistributionType,
        stats: &SufficientStatsValues,
        param_nodes: &[NodeId],
        adjoint: f64,
    ) -> Result<(), AutodiffError> {
        match (dist_type, stats) {
            (DistributionType::Normal, SufficientStatsValues::Normal { sum, sum_sq, count }) => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Normal sufficient stats requires 2 parameters (mu, sigma)".to_string(),
                    ));
                }
                let mu = self.get_node_value(param_nodes[0])?;
                let sigma = self.get_node_value(param_nodes[1])?;

                if sigma > 0.0 {
                    let n = *count as f64;
                    let sigma_sq = sigma * sigma;

                    // ∂log_likelihood/∂μ = (sum - n*μ) / σ²
                    let mu_grad = n.mul_add(-mu, *sum) / sigma_sq;
                    self.accumulate_adjoint(param_nodes[0], adjoint * mu_grad)?;

                    // ∂log_likelihood/∂σ = -n/σ + (sum_sq - 2*μ*sum + n*μ²) / σ³
                    let sigma_grad = -n / sigma + (n * mu).mul_add(mu, sum_sq - 2.0 * mu * sum) / (sigma_sq * sigma);
                    self.accumulate_adjoint(param_nodes[1], adjoint * sigma_grad)?;
                }
            }
            (DistributionType::Bernoulli, SufficientStatsValues::Bernoulli { successes, count }) => {
                if param_nodes.len() != 1 {
                    return Err(AutodiffError::Graph(
                        "Bernoulli sufficient stats requires 1 parameter".to_string(),
                    ));
                }
                let p = self.get_node_value(param_nodes[0])?;

                if p > 0.0 && p < 1.0 {
                    let s = *successes as f64;
                    let n = *count as f64;

                    // ∂log_likelihood/∂p = s/p - (n-s)/(1-p)
                    let p_grad = s / p - (n - s) / (1.0 - p);
                    self.accumulate_adjoint(param_nodes[0], adjoint * p_grad)?;
                }
            }
            (DistributionType::Gamma, SufficientStatsValues::Gamma { sum, sum_log, count }) => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Gamma sufficient stats requires 2 parameters".to_string(),
                    ));
                }
                let alpha = self.get_node_value(param_nodes[0])?;
                let beta = self.get_node_value(param_nodes[1])?;

                if alpha > 0.0 && beta > 0.0 {
                    let n = *count as f64;

                    // ∂log_likelihood/∂α = n*log(β) - n*ψ(α) + sum_log
                    let alpha_grad = n.mul_add(beta.ln(), -(n * digamma(alpha))) + sum_log;
                    self.accumulate_adjoint(param_nodes[0], adjoint * alpha_grad)?;

                    // ∂log_likelihood/∂β = n*α/β - sum
                    let beta_grad = n * alpha / beta - sum;
                    self.accumulate_adjoint(param_nodes[1], adjoint * beta_grad)?;
                }
            }
            _ => {
                return Err(AutodiffError::Graph(
                    "Mismatched distribution type and sufficient statistics".to_string(),
                ));
            }
        }

        Ok(())
    }

    /// Get node value from evaluator or return error.
    fn get_node_value(&self, node_id: NodeId) -> Result<f64, AutodiffError> {
        self.evaluator
            .get_node_value(node_id)
            .ok_or_else(|| AutodiffError::Graph(format!("Node value not computed: {node_id}")))
    }

    /// Accumulate gradient to adjoint storage.
    fn accumulate_adjoint(&mut self, node_id: NodeId, gradient: f64) -> Result<(), AutodiffError> {
        self.adjoint_storage.accumulate(node_id, gradient)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
    use super::*;
    use crate::autodiff::compilation::graph::Transform;
    use crate::autodiff::compilation::graph_builder::GraphBuilder;

    #[test]
    fn test_simple_arithmetic_gradients() {
        let mut builder = GraphBuilder::new();

        // Build: f(x, y) = x + y
        let x = builder.add_parameter(0, Transform::Identity, false);
        let y = builder.add_parameter(1, Transform::Identity, false);
        let result = builder.add(x, y);

        // Create constants separately to avoid multiple mutable borrows
        let mu = builder.add_constant(0.0);
        let sigma = builder.add_constant(1.0);

        // Create a distribution to have something that contributes to log prob
        let _log_prob = builder.normal_log_pdf(result, mu, sigma);

        let graph = builder.build().unwrap();
        let mut engine = AutoDiffEngine::new(graph).unwrap();

        let (_log_prob_val, gradients) = engine.forward_and_backward(&[2.0, 3.0]).unwrap();

        // Check that gradients are computed
        assert_eq!(gradients.len(), 2);
        // For Normal(x+y; 0, 1), ∂log_pdf/∂x = ∂log_pdf/∂y = -(x+y-0)/1 = -(5-0) = -5
        assert!((gradients[0] - (-5.0)).abs() < 1e-10);
        assert!((gradients[1] - (-5.0)).abs() < 1e-10);
    }

    #[test]
    fn test_multiplication_gradients() {
        let mut builder = GraphBuilder::new();

        // Build: f(x, y) = x * y
        let x = builder.add_parameter(0, Transform::Identity, false);
        let y = builder.add_parameter(1, Transform::Identity, false);
        let result = builder.mul(x, y);

        // Create constants separately to avoid multiple mutable borrows
        let mu = builder.add_constant(0.0);
        let sigma = builder.add_constant(1.0);

        // Create a distribution to have something that contributes to log prob
        let _log_prob = builder.normal_log_pdf(result, mu, sigma);

        let graph = builder.build().unwrap();
        let mut engine = AutoDiffEngine::new(graph).unwrap();

        let (_log_prob_val, gradients) = engine.forward_and_backward(&[2.0, 3.0]).unwrap();

        // For f(x,y) = x*y and Normal(f; 0, 1):
        // ∂log_pdf/∂x = ∂log_pdf/∂f * ∂f/∂x = -(x*y)/1 * y = -6 * 3 = -18
        // ∂log_pdf/∂y = ∂log_pdf/∂f * ∂f/∂y = -(x*y)/1 * x = -6 * 2 = -12
        assert!((gradients[0] - (-18.0)).abs() < 1e-10);
        assert!((gradients[1] - (-12.0)).abs() < 1e-10);
    }

    #[test]
    fn test_transform_gradients() {
        let mut builder = GraphBuilder::new();

        // Build: exp-transformed parameter
        let x = builder.add_parameter(0, Transform::Exp, true);
        let mu = builder.add_constant(0.0);
        let _log_prob = builder.normal_log_pdf(x, mu, x); // Use x as both observation and sigma

        let graph = builder.build().unwrap();
        let mut engine = AutoDiffEngine::new(graph).unwrap();

        let (_log_prob_val, gradients) = engine.forward_and_backward(&[0.0]).unwrap(); // log(sigma) = 0 => sigma = 1

        // Gradient should include transform chain rule: ∂L/∂log(σ) = ∂L/∂σ * ∂σ/∂log(σ) = ∂L/∂σ * σ
        assert_eq!(gradients.len(), 1);
        // For Normal(σ; 0, σ), the gradient w.r.t σ is complex but computable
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
        let engine = AutoDiffEngine::new(graph).unwrap();

        let requirements = engine.memory_requirements();
        assert_eq!(requirements.num_values, 5); // 5 nodes
    }

    #[test]
    fn test_sigmoid_transform_gradients() {
        let mut builder = GraphBuilder::new();

        // Build: sigmoid-transformed parameter (for probability)
        let logit_p = builder.add_parameter(0, Transform::Sigmoid, true);
        let x = builder.add_constant(1.0); // Success observation
        let _log_prob = builder.bernoulli_log_prob(x, logit_p);

        let graph = builder.build().unwrap();
        let mut engine = AutoDiffEngine::new(graph).unwrap();

        // logit(p) = 0 => p = 0.5
        let (_log_prob_val, gradients) = engine.forward_and_backward(&[0.0]).unwrap();

        // For Bernoulli(1|p=0.5), ∂log_pdf/∂p = 1/p = 2
        // Chain rule: ∂L/∂logit(p) = ∂L/∂p * ∂p/∂logit(p) = 2 * p(1-p) = 2 * 0.25 = 0.5
        assert!((gradients[0] - 0.5).abs() < 1e-10);
    }
}
