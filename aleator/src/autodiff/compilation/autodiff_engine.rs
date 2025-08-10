//! Automatic differentiation engine using reverse-mode AD.
//!
//! This module implements the core automatic differentiation algorithm that
//! eliminates manual gradient implementation. It automatically computes gradients
//! via the chain rule, providing mathematical guarantees of correctness.
//!
//! ## Reverse-Mode AD Algorithm
//!
//! 1. **Forward Pass**: Compute values in topological order
//! 2. **Backward Pass**: Compute gradients in reverse topological order using chain rule
//! 3. **Chain Rule**: ∂L/∂x = Σᵢ (∂L/∂yᵢ × ∂yᵢ/∂x) for all operations yᵢ that depend on x

use super::graph::{
    BinaryOp, ComputationGraph, DistributionType, GraphNode, NodeId, SufficientStatsValues, TernaryOp, Transform,
    UnaryOp,
};
use super::graph_evaluator::{GraphEvaluator, GraphMemoryRequirements};
use super::memory_layout::{AdjointMemoryPool, InlineAdjointStorage, MemoryLayoutOptimizer};
use crate::autodiff::error::AutodiffError;

/// Memory strategy for adjoint storage.
#[derive(Debug)]
enum AdjointStorage {
    /// Inline storage for small graphs (≤32 parameters).
    Inline(Box<InlineAdjointStorage>),
    /// Pool storage for larger graphs.
    Pool(AdjointMemoryPool),
}

impl AdjointStorage {
    /// Create storage based on graph size.
    fn new(graph: &ComputationGraph) -> Result<Self, AutodiffError> {
        let param_count = graph.parameter_nodes().len();
        if param_count <= 32 {
            Ok(Self::Inline(Box::default()))
        } else {
            let optimizer = MemoryLayoutOptimizer::new(graph.clone());
            Ok(Self::Pool(optimizer.create_optimized_pool()?))
        }
    }

    /// Accumulate gradient for a node.
    fn accumulate(&mut self, node_id: NodeId, gradient: f64) -> Result<(), AutodiffError> {
        match self {
            Self::Inline(storage) => storage.accumulate(node_id, gradient),
            Self::Pool(pool) => pool.accumulate_adjoint(node_id, gradient),
        }
    }

    /// Get adjoint value for a node.
    fn get(&self, node_id: NodeId) -> Option<f64> {
        match self {
            Self::Inline(storage) => storage.get(node_id),
            Self::Pool(pool) => pool.get_adjoint(node_id),
        }
    }

    /// Clear all adjoints.
    fn clear(&mut self) {
        match self {
            Self::Inline(storage) => storage.clear(),
            Self::Pool(pool) => pool.clear(),
        }
    }
}

/// Automatic differentiation engine for computation graphs.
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
    /// Compute the derivative of a parameter transform.
    ///
    /// For transform f, computes ∂f(u)/∂u where u is the unconstrained parameter.
    fn compute_transform_derivative(transform: Transform, unconstrained_value: f64) -> f64 {
        match transform {
            Transform::Identity => 1.0,                  // ∂u/∂u = 1
            Transform::Exp => unconstrained_value.exp(), // ∂exp(u)/∂u = exp(u)
            Transform::Sigmoid => {
                // ∂sigmoid(u)/∂u = sigmoid(u) * (1 - sigmoid(u))
                let sigmoid_val = 1.0 / (1.0 + (-unconstrained_value).exp());
                sigmoid_val * (1.0 - sigmoid_val)
            }
        }
    }

    /// More accurate digamma (ψ) function approximation using Stirling's series.
    ///
    /// This provides much better accuracy than the crude approximation,
    /// especially important for NUTS where gradient accuracy matters.
    fn digamma(x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0; // Invalid domain, return 0 to avoid NaN propagation
        }

        // For very small x, use recurrence relation to shift to larger values
        let mut z = x;
        let mut result = 0.0;

        // Use recurrence relation ψ(x) = ψ(x+1) - 1/x until x > 6
        #[allow(clippy::float_cmp, clippy::while_float)] // Safe: comparing against exact constant, finite iterations
        while z < 6.0 {
            result -= 1.0 / z;
            z += 1.0;
        }

        // Stirling's series approximation for z >= 6
        // ψ(z) ≈ ln(z) - 1/(2z) - 1/(12z²) + 1/(120z⁴) - 1/(252z⁶) + ...
        let z_inv = 1.0 / z;
        let z_sq_inv = z_inv * z_inv;

        result += 0.5f64.mul_add(-z_inv, z.ln()) - z_sq_inv / 12.0 + z_sq_inv * z_sq_inv / 120.0
            - z_sq_inv * z_sq_inv * z_sq_inv / 252.0;

        result
    }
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
        // The log probability is the sum of all distribution log-pdf contributions
        let topological_order = self.graph.topological_order().to_vec(); // Clone to avoid borrow issues

        // Find all nodes that contribute to log probability and seed them
        for &node_id in &topological_order {
            if let Some(node) = self.graph.get_node(node_id) {
                if matches!(node, GraphNode::Distribution { .. } | GraphNode::SufficientStats { .. }) {
                    self.adjoint_storage.accumulate(node_id, 1.0)?;
                }
            }
        }

        // Process nodes in reverse topological order for backpropagation
        for &node_id in topological_order.iter().rev() {
            // Skip nodes that don't have gradients flowing through them
            if self.adjoint_storage.get(node_id).is_none() {
                continue;
            }

            let node = self
                .graph
                .get_node(node_id)
                .ok_or_else(|| AutodiffError::Graph(format!("Node not found: {node_id}")))?
                .clone(); // Clone to avoid borrow issues

            self.backward_node(node_id, &node)?;
        }

        Ok(())
    }

    /// Compute gradients for a single node using automatic differentiation.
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

                    let transform_derivative = Self::compute_transform_derivative(*transform, unconstrained_value);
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
                self.backward_distribution(dist_type, *x, params, adjoint)?;
            }
            GraphNode::SufficientStats {
                dist_type,
                stats,
                params,
            } => {
                self.backward_sufficient_stats(dist_type, stats, params, adjoint)?;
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
                    self.accumulate_adjoint(lhs, adjoint / rhs_val)?;
                    #[allow(clippy::suspicious_operation_groupings)] // Correct: ∂(a/b)/∂b = -a/b²
                    self.accumulate_adjoint(rhs, -adjoint * lhs_val / (rhs_val * rhs_val))?;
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

    /// Backward pass for ternary operations using chain rule.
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
                // f(a,b,c) = a * b + c
                // ∂f/∂a = b, ∂f/∂b = a, ∂f/∂c = 1
                self.accumulate_adjoint(a, adjoint * b_val)?;
                self.accumulate_adjoint(b, adjoint * a_val)?;
                self.accumulate_adjoint(c, adjoint)?;
            }
            TernaryOp::MulSub => {
                // f(a,b,c) = a * b - c
                // ∂f/∂a = b, ∂f/∂b = a, ∂f/∂c = -1
                self.accumulate_adjoint(a, adjoint * b_val)?;
                self.accumulate_adjoint(b, adjoint * a_val)?;
                self.accumulate_adjoint(c, -adjoint)?;
            }
            TernaryOp::Clamp => {
                // clamp(x, min, max) = max(min, min(x, max))
                // Gradient flows through x if min < x < max
                // Gradient flows through min if x <= min
                // Gradient flows through max if x >= max
                if a_val <= b_val {
                    // x <= min, gradient flows to min
                    self.accumulate_adjoint(b, adjoint)?;
                } else if a_val >= c_val {
                    // x >= max, gradient flows to max
                    self.accumulate_adjoint(c, adjoint)?;
                } else {
                    // min < x < max, gradient flows to x
                    self.accumulate_adjoint(a, adjoint)?;
                }
                // Note: min and max bounds don't receive gradients when they're not active
            }
        }

        Ok(())
    }

    /// Backward pass for unary operations using chain rule.
    fn backward_unary_op(&mut self, op: UnaryOp, operand: NodeId, adjoint: f64) -> Result<(), AutodiffError> {
        let operand_val = self.get_node_value(operand)?;

        // Compute local gradient and apply chain rule
        let local_grad = match op {
            UnaryOp::Neg => -1.0, // ∂(-x)/∂x = -1
            UnaryOp::Log => {
                // ∂log(x)/∂x = 1/x
                if operand_val > 0.0 {
                    1.0 / operand_val
                } else {
                    0.0 // Gradient is undefined/zero for non-positive values
                }
            }
            UnaryOp::Exp => operand_val.exp(), // ∂exp(x)/∂x = exp(x)
            UnaryOp::Sqrt => {
                // ∂√x/∂x = 1/(2√x)
                if operand_val > 0.0 {
                    0.5 / operand_val.sqrt()
                } else {
                    0.0 // Gradient is undefined/zero for non-positive values
                }
            }
            UnaryOp::Sigmoid => {
                // ∂sigmoid(x)/∂x = sigmoid(x) × (1 - sigmoid(x))
                let sigmoid_val = 1.0 / (1.0 + (-operand_val).exp());
                sigmoid_val * (1.0 - sigmoid_val)
            }
            UnaryOp::Logit => {
                // ∂logit(x)/∂x = 1/(x × (1-x))
                if operand_val > 0.0 && operand_val < 1.0 {
                    1.0 / (operand_val * (1.0 - operand_val))
                } else {
                    0.0
                }
            }
            UnaryOp::Softplus => {
                // ∂softplus(x)/∂x = sigmoid(x)
                1.0 / (1.0 + (-operand_val).exp())
            }
        };

        self.accumulate_adjoint(operand, adjoint * local_grad)?;
        Ok(())
    }

    /// Backward pass for distribution log-pdf using automatic differentiation.
    #[allow(clippy::indexing_slicing)] // Parameter array accesses are bounds checked
    fn backward_distribution(
        &mut self,
        dist_type: &DistributionType,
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

                if sigma > 0.0 {
                    let diff = x - mu;
                    let sigma_sq = sigma * sigma;

                    // ∂log_pdf/∂x = -(x - μ) / σ²
                    self.accumulate_adjoint(x_node, adjoint * (-diff / sigma_sq))?;

                    // ∂log_pdf/∂μ = (x - μ) / σ²
                    self.accumulate_adjoint(param_nodes[0], adjoint * (diff / sigma_sq))?;

                    // ∂log_pdf/∂σ = -1/σ + (x - μ)² / σ³
                    #[allow(clippy::suspicious_operation_groupings)] // Correct: diff² / σ³
                    let sigma_grad = -1.0 / sigma + (diff * diff) / (sigma_sq * sigma);
                    self.accumulate_adjoint(param_nodes[1], adjoint * sigma_grad)?;
                }
            }
            DistributionType::Gamma => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Gamma distribution requires 2 parameters".to_string(),
                    ));
                }
                let alpha = self.get_node_value(param_nodes[0])?;
                let beta = self.get_node_value(param_nodes[1])?;

                if alpha > f64::EPSILON && beta > f64::EPSILON && x > f64::EPSILON {
                    // ∂log_pdf/∂x = (α - 1) / x - β
                    let x_grad = (alpha - 1.0) / x - beta;
                    if x_grad.is_finite() {
                        self.accumulate_adjoint(x_node, adjoint * x_grad)?;
                    }

                    // ∂log_pdf/∂α = log(x) + log(β) - ψ(α) where ψ is digamma
                    let alpha_grad = x.ln() + beta.ln() - Self::digamma(alpha);
                    if alpha_grad.is_finite() {
                        self.accumulate_adjoint(param_nodes[0], adjoint * alpha_grad)?;
                    }

                    // ∂log_pdf/∂β = α / β - x
                    let beta_grad = alpha / beta - x;
                    if beta_grad.is_finite() {
                        self.accumulate_adjoint(param_nodes[1], adjoint * beta_grad)?;
                    }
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

                if alpha > f64::EPSILON && beta > f64::EPSILON && x > f64::EPSILON && x < (1.0 - f64::EPSILON) {
                    // ∂log_pdf/∂x = (α - 1) / x - (β - 1) / (1 - x)
                    let x_grad = (alpha - 1.0) / x - (beta - 1.0) / (1.0 - x);
                    if x_grad.is_finite() {
                        self.accumulate_adjoint(x_node, adjoint * x_grad)?;
                    }

                    // ∂log_pdf/∂α = log(x) - ψ(α) + ψ(α + β)
                    // ∂log_pdf/∂β = log(1-x) - ψ(β) + ψ(α + β)
                    let digamma_alpha = Self::digamma(alpha);
                    let digamma_beta = Self::digamma(beta);
                    let digamma_sum = Self::digamma(alpha + beta);

                    let alpha_grad = x.ln() - digamma_alpha + digamma_sum;
                    let beta_grad = (1.0 - x).ln() - digamma_beta + digamma_sum;

                    if alpha_grad.is_finite() {
                        self.accumulate_adjoint(param_nodes[0], adjoint * alpha_grad)?;
                    }
                    if beta_grad.is_finite() {
                        self.accumulate_adjoint(param_nodes[1], adjoint * beta_grad)?;
                    }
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

                // Uniform log-pdf is constant within [min, max], so gradients w.r.t. x are 0
                // ∂log_pdf/∂x = 0 (within bounds)

                // Gradients w.r.t. bounds are more complex (discontinuous)
                // For practical purposes, we treat them as 0 when x is within bounds
                if x >= min && x <= max && max > min {
                    // ∂log_pdf/∂min = 1/(max - min) if x at boundary, 0 otherwise
                    // ∂log_pdf/∂max = -1/(max - min) if x at boundary, 0 otherwise
                    // For simplicity, we ignore boundary effects (they're measure zero)
                }
            }
            DistributionType::Bernoulli => {
                if param_nodes.len() != 1 {
                    return Err(AutodiffError::Graph(
                        "Bernoulli distribution requires 1 parameter".to_string(),
                    ));
                }
                let p = self.get_node_value(param_nodes[0])?;

                if p > 0.0 && p < 1.0 {
                    // ∂log_pdf/∂x = 0 (x is discrete)

                    // ∂log_pdf/∂p = x/p - (1-x)/(1-p)
                    let p_grad = if (x - 1.0).abs() < f64::EPSILON {
                        // x = 1
                        1.0 / p
                    } else if x.abs() < f64::EPSILON {
                        // x = 0
                        -1.0 / (1.0 - p)
                    } else {
                        0.0 // Invalid discrete value
                    };

                    self.accumulate_adjoint(param_nodes[0], adjoint * p_grad)?;
                }
            }
        }

        Ok(())
    }

    /// Backward pass for sufficient statistics using automatic differentiation.
    #[allow(clippy::indexing_slicing)] // Parameter array accesses are bounds checked
    fn backward_sufficient_stats(
        &mut self,
        dist_type: &DistributionType,
        stats: &SufficientStatsValues,
        param_nodes: &[NodeId],
        adjoint: f64,
    ) -> Result<(), AutodiffError> {
        match (dist_type, stats) {
            (DistributionType::Normal, SufficientStatsValues::Normal { sum, sum_sq, count }) => {
                if param_nodes.len() != 2 {
                    return Err(AutodiffError::Graph(
                        "Normal sufficient stats requires 2 parameters".to_string(),
                    ));
                }
                let mu = self.get_node_value(param_nodes[0])?;
                let sigma = self.get_node_value(param_nodes[1])?;

                if sigma > 0.0 {
                    let n = *count as f64;
                    let sigma_sq = sigma * sigma;

                    // ∂log_likelihood/∂μ = (sum - n*μ) / σ²
                    let mu_grad = (sum - n * mu) / sigma_sq;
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
                    let alpha_grad = n.mul_add(beta.ln(), -(n * Self::digamma(alpha))) + sum_log;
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

    /// Get the computed value for a node.
    fn get_node_value(&self, node_id: NodeId) -> Result<f64, AutodiffError> {
        self.evaluator
            .get_node_value(node_id)
            .ok_or_else(|| AutodiffError::Graph(format!("Node value not computed: {node_id}")))
    }

    /// Accumulate adjoint (gradient) for a node using the chain rule.
    fn accumulate_adjoint(&mut self, node_id: NodeId, gradient: f64) -> Result<(), AutodiffError> {
        self.adjoint_storage.accumulate(node_id, gradient)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]
    use approx::assert_relative_eq;

    use super::*;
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

        // For Normal(x*y; 0, 1), ∂log_pdf/∂(x*y) = -(x*y-0)/1 = -6
        // ∂(x*y)/∂x = y = 3, ∂(x*y)/∂y = x = 2
        // By chain rule: ∂log_pdf/∂x = -6 * 3 = -18, ∂log_pdf/∂y = -6 * 2 = -12
        assert!((gradients[0] - (-18.0)).abs() < 1e-10);
        assert!((gradients[1] - (-12.0)).abs() < 1e-10);
    }

    #[test]
    fn test_transform_gradients() {
        let mut builder = GraphBuilder::new();

        // Build: f(x) = exp(x) (transform from unconstrained to positive)
        let _unconstrained = builder.add_parameter(0, Transform::Exp, false);
        let constrained = builder.add_parameter(0, Transform::Exp, true);

        // Create constants separately to avoid multiple mutable borrows
        let x_val = builder.add_constant(2.0);
        let beta = builder.add_constant(1.0);

        // Use constrained value in distribution
        let _log_prob = builder.gamma_log_pdf(x_val, constrained, beta);

        let graph = builder.build().unwrap();
        let mut engine = AutoDiffEngine::new(graph).unwrap();

        // x = 1.0, so exp(x) = e ≈ 2.718
        let (_log_prob_val, gradients) = engine.forward_and_backward(&[1.0]).unwrap();

        // The gradient should include the chain rule through the exponential transform
        assert_eq!(gradients.len(), 1);
        // Gradient should be non-zero (exact value depends on Gamma log-pdf gradient)
        assert!(gradients[0].abs() > 1e-10);
    }

    #[test]
    fn test_digamma_accuracy() {
        let mut builder = GraphBuilder::new();
        let _x = builder.add_parameter(0, Transform::Identity, false);
        let _graph = builder.build().unwrap();

        // Test known digamma values
        // ψ(1) ≈ -0.5772156649 (negative of Euler-Mascheroni constant)
        let result = AutoDiffEngine::digamma(1.0);
        assert!(
            (result + 0.577_215_664_9).abs() < 1e-6,
            "digamma(1) should be ≈ -0.5772, got {result}"
        );

        // ψ(2) = ψ(1) + 1 ≈ 0.4227843351
        let result = AutoDiffEngine::digamma(2.0);
        assert!(
            (result - 0.422_784_335_1).abs() < 1e-6,
            "digamma(2) should be ≈ 0.4228, got {result}"
        );

        // ψ(0.5) ≈ -1.9635100260 (exact value involves γ + 2ln(2))
        let result = AutoDiffEngine::digamma(0.5);
        assert!(
            (result + 1.963_510_026_0).abs() < 1e-4,
            "digamma(0.5) should be ≈ -1.9635, got {result}"
        );

        // Large value test: ψ(10) ≈ 2.2517525890
        let result = AutoDiffEngine::digamma(10.0);
        assert!(
            (result - 2.251_752_589_0).abs() < 1e-6,
            "digamma(10) should be ≈ 2.2518, got {result}"
        );

        // Edge case: very small positive values should not panic
        let result = AutoDiffEngine::digamma(1e-10);
        assert!(result.is_finite(), "digamma should handle small values gracefully");

        // Edge case: zero and negative should return 0
        assert_relative_eq!(AutoDiffEngine::digamma(0.0), 0.0);
        assert_relative_eq!(AutoDiffEngine::digamma(-1.0), 0.0);
    }

    #[test]
    fn test_transform_chain_rule() {
        let mut builder = GraphBuilder::new();

        // Test exp transform: constrained = exp(unconstrained)
        let constrained = builder.add_parameter(0, Transform::Exp, true);

        // Use constrained value in a normal distribution: N(constrained; mu=5.0, sigma=1.0)
        // This tests ∂log_pdf/∂unconstrained through the exp transform
        let observed = builder.add_constant(3.0);
        let _mu = builder.add_constant(5.0);
        let sigma = builder.add_constant(1.0);
        let _log_prob = builder.normal_log_pdf(observed, constrained, sigma);

        let graph = builder.build().unwrap();
        let mut engine = AutoDiffEngine::new(graph).unwrap();

        // Test with unconstrained value = 1.0, so constrained = exp(1) ≈ 2.718
        let unconstrained_val = 1.0_f64;
        let constrained_val = unconstrained_val.exp(); // ≈ 2.718

        let (_log_prob_val, gradients) = engine.forward_and_backward(&[unconstrained_val]).unwrap();

        // Analytical gradient for Normal(3.0; exp(u), 1.0):
        // log_pdf = -0.5 * log(2π) - log(σ) - 0.5 * ((x - μ)/σ)²
        // ∂log_pdf/∂μ = (x - μ) / σ²
        // With chain rule: ∂log_pdf/∂u = ∂log_pdf/∂μ * ∂μ/∂u = ∂log_pdf/∂μ * exp(u)
        let x = 3.0;
        let mu_val = constrained_val;
        let sigma_val = 1.0;
        #[allow(clippy::suspicious_operation_groupings)] // Correct: (x - μ) / σ²
        let dlogpdf_dmu = (x - mu_val) / (sigma_val * sigma_val);
        let expected_grad = dlogpdf_dmu * constrained_val; // Chain rule with exp transform

        assert_eq!(gradients.len(), 1);
        assert!(
            (gradients[0] - expected_grad).abs() < 1e-10,
            "Expected gradient {}, got {}. Transform chain rule may not be working correctly.",
            expected_grad,
            gradients[0]
        );
    }

    #[test]
    fn test_sigmoid_transform_gradients() {
        let mut builder = GraphBuilder::new();

        // Test sigmoid transform: constrained = sigmoid(unconstrained)
        let constrained = builder.add_parameter(0, Transform::Sigmoid, true);

        // Use constrained value as probability in Bernoulli distribution
        // This tests ∂log_pdf/∂unconstrained through the sigmoid transform
        let observed = builder.add_constant(1.0); // Success
        let _log_prob = builder.bernoulli_log_prob(observed, constrained);

        let graph = builder.build().unwrap();
        let mut engine = AutoDiffEngine::new(graph).unwrap();

        // Test with unconstrained value = 2.0
        let unconstrained_val = 2.0_f64;
        let sigmoid_val = 1.0 / (1.0 + (-unconstrained_val).exp());

        let (_log_prob_val, gradients) = engine.forward_and_backward(&[unconstrained_val]).unwrap();

        // Analytical gradient for Bernoulli(1; sigmoid(u)):
        // log_pdf = x * log(p) + (1-x) * log(1-p) = log(p) when x=1
        // ∂log_pdf/∂p = 1/p
        // With chain rule: ∂log_pdf/∂u = ∂log_pdf/∂p * ∂p/∂u
        // where ∂p/∂u = sigmoid'(u) = sigmoid(u) * (1 - sigmoid(u))
        let dlogpdf_dp = 1.0 / sigmoid_val;
        let sigmoid_derivative = sigmoid_val * (1.0 - sigmoid_val);
        let expected_grad = dlogpdf_dp * sigmoid_derivative;

        assert_eq!(gradients.len(), 1);
        assert!(
            (gradients[0] - expected_grad).abs() < 1e-10,
            "Expected sigmoid gradient {}, got {}",
            expected_grad,
            gradients[0]
        );
    }

    #[test]
    fn test_memory_requirements() {
        let mut builder = GraphBuilder::new();

        let x = builder.add_parameter(0, Transform::Identity, false);
        let const_val = builder.add_constant(2.0);
        let _result = builder.mul(x, const_val);

        let graph = builder.build().unwrap();
        let engine = AutoDiffEngine::new(graph).unwrap();

        let requirements = engine.memory_requirements();
        assert!(requirements.num_values > 0);
        assert!(requirements.estimated_bytes > 0);
    }

    #[test]
    fn test_mul_add_gradients() {
        let mut builder = GraphBuilder::new();

        // Build: f(a, b, c) = a * b + c
        let a = builder.add_parameter(0, Transform::Identity, false);
        let b = builder.add_parameter(1, Transform::Identity, false);
        let c = builder.add_parameter(2, Transform::Identity, false);
        let result = builder.mul_add(a, b, c);

        // Create constants for distribution
        let mu = builder.add_constant(0.0);
        let sigma = builder.add_constant(1.0);

        // Create a distribution to have something that contributes to log prob
        let _log_prob = builder.normal_log_pdf(result, mu, sigma);

        let graph = builder.build().unwrap();
        let mut engine = AutoDiffEngine::new(graph).unwrap();

        // Test with a=2, b=3, c=4 → result = 2*3+4 = 10
        let (_log_prob_val, gradients) = engine.forward_and_backward(&[2.0, 3.0, 4.0]).unwrap();

        // For Normal(10; 0, 1), ∂log_pdf/∂result = -(10-0)/1 = -10
        // ∂result/∂a = b = 3, ∂result/∂b = a = 2, ∂result/∂c = 1
        // By chain rule: ∂log_pdf/∂a = -10 * 3 = -30, ∂log_pdf/∂b = -10 * 2 = -20, ∂log_pdf/∂c = -10 * 1 = -10
        assert_eq!(gradients.len(), 3);
        assert!((gradients[0] - (-30.0)).abs() < 1e-10);
        assert!((gradients[1] - (-20.0)).abs() < 1e-10);
        assert!((gradients[2] - (-10.0)).abs() < 1e-10);
    }

    #[test]
    fn test_min_max_gradients() {
        let mut builder = GraphBuilder::new();

        // Test min operation
        let x = builder.add_parameter(0, Transform::Identity, false);
        let y = builder.add_parameter(1, Transform::Identity, false);
        let min_result = builder.min(x, y);

        let mu = builder.add_constant(0.0);
        let sigma = builder.add_constant(1.0);
        let _log_prob = builder.normal_log_pdf(min_result, mu, sigma);

        let graph = builder.build().unwrap();
        let mut engine = AutoDiffEngine::new(graph).unwrap();

        // Test with x=3, y=5 → min(3,5) = 3
        let (_log_prob_val, gradients) = engine.forward_and_backward(&[3.0, 5.0]).unwrap();

        // For Normal(3; 0, 1), ∂log_pdf/∂result = -(3-0)/1 = -3
        // Since x < y, gradient flows only to x
        assert!((gradients[0] - (-3.0)).abs() < 1e-10); // x gets full gradient
        assert!(gradients[1].abs() < 1e-10); // y gets no gradient
    }

    #[test]
    fn test_clamp_gradients() {
        let mut builder = GraphBuilder::new();

        // Test clamp operation
        let x = builder.add_parameter(0, Transform::Identity, false);
        let min_val = builder.add_constant(0.0);
        let max_val = builder.add_constant(1.0);
        let clamped = builder.clamp(x, min_val, max_val);

        let mu = builder.add_constant(0.5);
        let sigma = builder.add_constant(1.0);
        let _log_prob = builder.normal_log_pdf(clamped, mu, sigma);

        let graph = builder.build().unwrap();
        let mut engine = AutoDiffEngine::new(graph).unwrap();

        // Test with x=0.7 (within bounds) → clamp(0.7, 0, 1) = 0.7
        let (_log_prob_val, gradients) = engine.forward_and_backward(&[0.7]).unwrap();
        // For Normal(0.7; 0.5, 1), ∂log_pdf/∂result = -(0.7-0.5)/1 = -0.2
        // Since 0 < 0.7 < 1, gradient flows to x
        assert!((gradients[0] - (-0.2)).abs() < 1e-10);

        // Test with x=2.0 (above max) → clamp(2.0, 0, 1) = 1.0
        let (_log_prob_val, gradients) = engine.forward_and_backward(&[2.0]).unwrap();
        // Result is clamped to 1.0, but gradient should be 0 since x is not in active range
        assert_relative_eq!(gradients[0], 0.0); // x gets no gradient when clamped

        // Test with x=-1.0 (below min) → clamp(-1.0, 0, 1) = 0.0
        let (_log_prob_val, gradients) = engine.forward_and_backward(&[-1.0]).unwrap();
        // Result is clamped to 0.0, gradient should be 0
        assert_relative_eq!(gradients[0], 0.0); // x gets no gradient when clamped
    }
}
