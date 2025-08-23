//! Backward pass for reverse-mode automatic differentiation.
//!
//! This module implements the backpropagation algorithm to compute gradients
//! of the log probability with respect to all parameters. It traverses the
//! computation graph in reverse topological order, accumulating gradients
//! according to the chain rule.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use super::accumulate::accumulate_gradient;
use super::{observations, samples};
use crate::infrastructure::ir::{Constraint, Graph, Node, NodeId, OpType};
use crate::jit::ir_compiler::math::{
    emit_cos_approx, emit_digamma_approx, emit_exp_approx, emit_log_approx, emit_sigmoid_approx, emit_sin_approx,
    emit_trigamma_approx,
};

/// Emit backward pass to compute gradients via reverse-mode AD.
///
/// This function implements the core backpropagation algorithm:
/// 1. Seeds gradient for output nodes with 1.0
/// 2. Traverses nodes in reverse topological order
/// 3. Applies chain rule to propagate gradients
/// 4. Handles constraint transforms for parameters
/// 5. Stores final gradients to output array
///
/// # Why Reverse-Mode
///
/// We use reverse-mode AD (backpropagation) because we have many parameters
/// but only one output (log probability). This gives us O(1) passes vs O(n)
/// for forward-mode AD.
#[allow(clippy::too_many_lines)]
pub fn emit_backward_pass(
    builder: &mut FunctionBuilder,
    graph: &Graph,
    order: &[NodeId],
    node_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_transforms: &FxHashMap<usize, Constraint>,
    grads_ptr: Value,
) {
    let mut node_grads: FxHashMap<NodeId, Value> = FxHashMap::default();

    // Seed gradients based on computation pattern
    // This is CRITICAL for correct gradient computation
    match &graph.pattern {
        crate::infrastructure::ir::ComputationPattern::DirectOutput { output_node } => {
            // For direct outputs, seed the output node with 1.0
            node_grads.insert(*output_node, builder.ins().f64const(1.0));
        }
        crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            // For log probability accumulation, we need to seed the log PDF terms.
            // Each term contributes to the final log_prob with coefficient 1.0,
            // so we seed each with 1.0. This is NOT double counting because:
            // 1. In forward pass: log_prob = sum(log_pdf_terms)
            // 2. In backward pass: d(log_prob)/d(log_pdf_i) = 1.0
            // The accumulation happens in the forward pass only.
            for &term_id in log_pdf_terms {
                node_grads.insert(term_id, builder.ins().f64const(1.0));
            }
        }
    }

    // Traverse in reverse topological order for backpropagation
    for &node_id in order.iter().rev() {
        let node = graph.get_node(node_id).expect("Node must exist");

        // Only process if this node has a gradient
        if let Some(&grad) = node_grads.get(&node_id) {
            match node {
                Node::Parameter { index, .. } => {
                    // Apply chain rule through constraint transform AND add Jacobian adjustment gradient
                    let final_grad = if let Some(&constraint) = param_transforms.get(index) {
                        // Check if we need Jacobian adjustment (only for log prob accumulation)
                        let include_jacobian = matches!(
                            graph.pattern,
                            crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { .. }
                        );
                        compute_parameter_gradient(
                            builder,
                            grad,
                            constraint,
                            node_id,
                            constrained_values,
                            include_jacobian,
                        )
                    } else {
                        grad
                    };

                    // Store gradient to output array
                    let offset = builder.ins().iconst(types::I64, (*index as i64) * 8);
                    let addr = builder.ins().iadd(grads_ptr, offset);
                    builder.ins().store(MemFlags::trusted(), final_grad, addr, 0);
                }

                Node::Constant(_) => {
                    // Constants have no gradient to propagate
                }

                Node::Operation { op, inputs } => {
                    // Get input values for operations that need them
                    let input_vals: Vec<Value> =
                        get_input_values(inputs, op, node_values, constrained_values, param_transforms);

                    // Propagate gradients based on operation type
                    propagate_operation_gradients(
                        builder,
                        op,
                        inputs,
                        &input_vals,
                        grad,
                        node_id,
                        node_values,
                        &mut node_grads,
                    );
                }
            }
        }
    }
}

/// Compute gradient for a parameter through its constraint transform.
///
/// # Parameters
/// - `include_jacobian`: If true, includes the Jacobian adjustment gradient term
///   (used for log probability computation). If false, only applies chain rule
///   (used for direct output computation).
fn compute_parameter_gradient(
    builder: &mut FunctionBuilder,
    grad: Value,
    constraint: Constraint,
    node_id: NodeId,
    constrained_values: &FxHashMap<NodeId, Value>,
    include_jacobian: bool,
) -> Value {
    match constraint {
        Constraint::Positive => {
            // Chain rule: gradient through exp(x) transform
            // dy/dx = exp(x), so gradient = grad * exp(x)
            let constrained_val = constrained_values.get(&node_id).expect("Must have constrained value");
            let chain_rule_grad = builder.ins().fmul(grad, *constrained_val);

            if include_jacobian {
                // For log probability, add Jacobian adjustment gradient
                // Log Jacobian for exp transform is x, so gradient contribution is 1
                let jacobian_grad = builder.ins().f64const(1.0);
                builder.ins().fadd(chain_rule_grad, jacobian_grad)
            } else {
                // For direct output, only chain rule applies
                chain_rule_grad
            }
        }
        Constraint::UnitInterval => {
            // Chain rule: gradient through sigmoid(x) transform
            // dy/dx = sigmoid(x) * (1 - sigmoid(x))
            let constrained_val = constrained_values.get(&node_id).expect("Must have constrained value");
            let one = builder.ins().f64const(1.0);
            let one_minus_sig = builder.ins().fsub(one, *constrained_val);
            let derivative = builder.ins().fmul(*constrained_val, one_minus_sig);
            let chain_rule_grad = builder.ins().fmul(grad, derivative);

            if include_jacobian {
                // For log probability, add Jacobian adjustment gradient
                // Log Jacobian for sigmoid is log(sigmoid(x)) + log(1-sigmoid(x))
                // Its gradient is: 1 - 2*sigmoid(x)
                let two = builder.ins().f64const(2.0);
                let two_sig = builder.ins().fmul(two, *constrained_val);
                let jacobian_grad = builder.ins().fsub(one, two_sig);
                builder.ins().fadd(chain_rule_grad, jacobian_grad)
            } else {
                // For direct output, only chain rule applies
                chain_rule_grad
            }
        }
        Constraint::Unconstrained => grad,
    }
}

/// Get input values for gradient computation.
fn get_input_values(
    inputs: &[NodeId],
    op: &OpType,
    node_values: &FxHashMap<NodeId, Value>,
    constrained_values: &FxHashMap<NodeId, Value>,
    param_transforms: &FxHashMap<usize, Constraint>,
) -> Vec<Value> {
    inputs
        .iter()
        .map(|&id| {
            // For sample operations, use the same value selection as forward pass
            if matches!(
                op,
                OpType::GammaSampleLogPdf
                    | OpType::BetaSampleLogPdf
                    | OpType::NormalSampleLogPdf
                    | OpType::UniformSampleLogPdf
            ) {
                // Use constrained values for parameters, regular for others
                if param_transforms.values().any(|_| true) && constrained_values.contains_key(&id) {
                    *constrained_values
                        .get(&id)
                        .unwrap_or_else(|| node_values.get(&id).expect("Value must exist"))
                } else {
                    *node_values.get(&id).expect("Value must exist")
                }
            } else {
                *node_values.get(&id).expect("Input must be computed")
            }
        })
        .collect()
}

/// Propagate gradients through an operation.
#[allow(clippy::too_many_lines)]
fn propagate_operation_gradients(
    builder: &mut FunctionBuilder,
    op: &OpType,
    inputs: &[NodeId],
    input_vals: &[Value],
    grad: Value,
    node_id: NodeId,
    node_values: &FxHashMap<NodeId, Value>,
    node_grads: &mut FxHashMap<NodeId, Value>,
) {
    #[allow(clippy::match_same_arms)]
    match op {
        // Unary operations
        OpType::Neg => {
            // d/dx (-x) = -1
            let neg_grad = builder.ins().fneg(grad);
            accumulate_gradient(node_grads, inputs[0], neg_grad, builder);
        }
        OpType::Exp => {
            // d/dx exp(x) = exp(x)
            // Use the computed exp(x) value from forward pass instead of recomputing
            let exp_x = *node_values.get(&node_id).expect("Exp value must exist");
            let grad_contrib = builder.ins().fmul(grad, exp_x);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Log => {
            // d/dx log(x) = 1/x
            let one = builder.ins().f64const(1.0);
            let inv_x = builder.ins().fdiv(one, input_vals[0]);
            let grad_contrib = builder.ins().fmul(grad, inv_x);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Sqrt => {
            // d/dx sqrt(x) = 1/(2*sqrt(x))
            let sqrt_x = builder.ins().sqrt(input_vals[0]);
            let two = builder.ins().f64const(2.0);
            let two_sqrt_x = builder.ins().fmul(two, sqrt_x);
            let one = builder.ins().f64const(1.0);
            let derivative = builder.ins().fdiv(one, two_sqrt_x);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Sigmoid => {
            // d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x))
            let sig_x = emit_sigmoid_approx(builder, input_vals[0]);
            let one = builder.ins().f64const(1.0);
            let one_minus_sig = builder.ins().fsub(one, sig_x);
            let derivative = builder.ins().fmul(sig_x, one_minus_sig);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Sin => {
            // d/dx sin(x) = cos(x)
            let cos_x = emit_cos_approx(builder, input_vals[0]);
            let grad_contrib = builder.ins().fmul(grad, cos_x);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Cos => {
            // d/dx cos(x) = -sin(x)
            let sin_x = emit_sin_approx(builder, input_vals[0]);
            let neg_sin_x = builder.ins().fneg(sin_x);
            let grad_contrib = builder.ins().fmul(grad, neg_sin_x);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Tan => {
            // d/dx tan(x) = sec²(x) = 1/cos²(x)
            let cos_x = emit_cos_approx(builder, input_vals[0]);
            let cos_sq = builder.ins().fmul(cos_x, cos_x);
            let one = builder.ins().f64const(1.0);
            let sec_sq = builder.ins().fdiv(one, cos_sq);
            let grad_contrib = builder.ins().fmul(grad, sec_sq);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Tanh => {
            // d/dx tanh(x) = 1 - tanh²(x)
            // We need to recompute tanh(x) here
            let two = builder.ins().f64const(2.0);
            let two_x = builder.ins().fmul(two, input_vals[0]);
            let exp_2x = emit_exp_approx(builder, two_x);
            let one = builder.ins().f64const(1.0);
            let exp_2x_minus_1 = builder.ins().fsub(exp_2x, one);
            let exp_2x_plus_1 = builder.ins().fadd(exp_2x, one);
            let tanh_x = builder.ins().fdiv(exp_2x_minus_1, exp_2x_plus_1);
            let tanh_sq = builder.ins().fmul(tanh_x, tanh_x);
            let derivative = builder.ins().fsub(one, tanh_sq);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::LogGamma => {
            // d/dx log_gamma(x) = digamma(x)
            let digamma_x = emit_digamma_approx(builder, input_vals[0]);
            let grad_contrib = builder.ins().fmul(grad, digamma_x);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Digamma => {
            // d/dx digamma(x) = trigamma(x)
            let trigamma_x = emit_trigamma_approx(builder, input_vals[0]);
            let grad_contrib = builder.ins().fmul(grad, trigamma_x);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Abs => {
            // d/dx |x| = sign(x)
            let zero = builder.ins().f64const(0.0);
            let one = builder.ins().f64const(1.0);
            let neg_one = builder.ins().f64const(-1.0);
            let is_pos = builder.ins().fcmp(FloatCC::GreaterThan, input_vals[0], zero);
            let is_neg = builder.ins().fcmp(FloatCC::LessThan, input_vals[0], zero);
            let pos_result = builder.ins().select(is_pos, one, zero);
            let sign = builder.ins().select(is_neg, neg_one, pos_result);
            let grad_contrib = builder.ins().fmul(grad, sign);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Signum => {
            // d/dx sign(x) = 0 (discontinuous)
            // No gradient to propagate
        }
        OpType::Exp2 => {
            // d/dx 2^x = 2^x * ln(2)
            let ln2 = builder.ins().f64const(2.0_f64.ln());
            let exp2_x = *node_values.get(&node_id).expect("Exp2 value must exist");
            let derivative = builder.ins().fmul(exp2_x, ln2);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::ExpM1 => {
            // d/dx (exp(x) - 1) = exp(x)
            let exp_x = emit_exp_approx(builder, input_vals[0]);
            let grad_contrib = builder.ins().fmul(grad, exp_x);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Log2 => {
            // d/dx log₂(x) = 1/(x * ln(2))
            let ln2 = builder.ins().f64const(2.0_f64.ln());
            let x_ln2 = builder.ins().fmul(input_vals[0], ln2);
            let one = builder.ins().f64const(1.0);
            let derivative = builder.ins().fdiv(one, x_ln2);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Log10 => {
            // d/dx log₁₀(x) = 1/(x * ln(10))
            let ln10 = builder.ins().f64const(10.0_f64.ln());
            let x_ln10 = builder.ins().fmul(input_vals[0], ln10);
            let one = builder.ins().f64const(1.0);
            let derivative = builder.ins().fdiv(one, x_ln10);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Ln1p => {
            // d/dx ln(1 + x) = 1/(1 + x)
            let one = builder.ins().f64const(1.0);
            let one_plus_x = builder.ins().fadd(one, input_vals[0]);
            let derivative = builder.ins().fdiv(one, one_plus_x);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Cbrt => {
            // d/dx x^(1/3) = (1/3) * x^(-2/3)
            let third = builder.ins().f64const(1.0 / 3.0);
            let two_thirds = builder.ins().f64const(-2.0 / 3.0);
            let abs_x = {
                let neg_x = builder.ins().fneg(input_vals[0]);
                builder.ins().fmax(input_vals[0], neg_x)
            };
            let log_abs = emit_log_approx(builder, abs_x);
            let log_pow = builder.ins().fmul(log_abs, two_thirds);
            let x_pow = emit_exp_approx(builder, log_pow);
            let derivative = builder.ins().fmul(third, x_pow);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::Inv => {
            // d/dx (1/x) = -1/x²
            let neg_one = builder.ins().f64const(-1.0);
            let x_sq = builder.ins().fmul(input_vals[0], input_vals[0]);
            let derivative = builder.ins().fdiv(neg_one, x_sq);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }

        // Binary operations
        OpType::Add => {
            // d/dx (x + y) = 1, d/dy (x + y) = 1
            accumulate_gradient(node_grads, inputs[0], grad, builder);
            accumulate_gradient(node_grads, inputs[1], grad, builder);
        }
        OpType::Sub => {
            // d/dx (x - y) = 1, d/dy (x - y) = -1
            accumulate_gradient(node_grads, inputs[0], grad, builder);
            let neg_grad = builder.ins().fneg(grad);
            accumulate_gradient(node_grads, inputs[1], neg_grad, builder);
        }
        OpType::Mul => {
            // d/dx (x * y) = y, d/dy (x * y) = x
            let grad_x = builder.ins().fmul(grad, input_vals[1]);
            let grad_y = builder.ins().fmul(grad, input_vals[0]);
            accumulate_gradient(node_grads, inputs[0], grad_x, builder);
            accumulate_gradient(node_grads, inputs[1], grad_y, builder);
        }
        OpType::Div => {
            // d/dx (x / y) = 1/y, d/dy (x / y) = -x/y²
            let one = builder.ins().f64const(1.0);
            let inv_y = builder.ins().fdiv(one, input_vals[1]);
            let grad_x = builder.ins().fmul(grad, inv_y);

            let x_div_y = builder.ins().fdiv(input_vals[0], input_vals[1]);
            let neg_x_div_y = builder.ins().fneg(x_div_y);
            let neg_x_div_y2 = builder.ins().fdiv(neg_x_div_y, input_vals[1]);
            let grad_y = builder.ins().fmul(grad, neg_x_div_y2);

            accumulate_gradient(node_grads, inputs[0], grad_x, builder);
            accumulate_gradient(node_grads, inputs[1], grad_y, builder);
        }
        OpType::Pow => {
            // d/dx x^y = y * x^(y-1)
            // d/dy x^y = x^y * log(x)
            let one = builder.ins().f64const(1.0);
            let y_minus_1 = builder.ins().fsub(input_vals[1], one);
            let log_x = emit_log_approx(builder, input_vals[0]);
            let log_pow = builder.ins().fmul(y_minus_1, log_x);
            let x_pow_y_minus_1 = emit_exp_approx(builder, log_pow);
            let grad_x = builder.ins().fmul(input_vals[1], x_pow_y_minus_1);
            let grad_x = builder.ins().fmul(grad, grad_x);

            let result = *node_values.get(&node_id).expect("Pow result must exist");
            let grad_y = builder.ins().fmul(result, log_x);
            let grad_y = builder.ins().fmul(grad, grad_y);

            accumulate_gradient(node_grads, inputs[0], grad_x, builder);
            accumulate_gradient(node_grads, inputs[1], grad_y, builder);
        }
        OpType::Max => {
            // Subgradient: gradient flows to the larger input
            let x = input_vals[0];
            let y = input_vals[1];
            let is_x_greater = builder.ins().fcmp(FloatCC::GreaterThan, x, y);
            let zero = builder.ins().f64const(0.0);
            let grad_x = builder.ins().select(is_x_greater, grad, zero);
            let grad_y = builder.ins().select(is_x_greater, zero, grad);
            accumulate_gradient(node_grads, inputs[0], grad_x, builder);
            accumulate_gradient(node_grads, inputs[1], grad_y, builder);
        }
        OpType::Min => {
            // Subgradient: gradient flows to the smaller input
            let x = input_vals[0];
            let y = input_vals[1];
            let is_x_less = builder.ins().fcmp(FloatCC::LessThan, x, y);
            let zero = builder.ins().f64const(0.0);
            let grad_x = builder.ins().select(is_x_less, grad, zero);
            let grad_y = builder.ins().select(is_x_less, zero, grad);
            accumulate_gradient(node_grads, inputs[0], grad_x, builder);
            accumulate_gradient(node_grads, inputs[1], grad_y, builder);
        }
        OpType::Atan2 => {
            // d/dy atan2(y, x) = x/(x² + y²)
            // d/dx atan2(y, x) = -y/(x² + y²)
            let y = input_vals[0];
            let x = input_vals[1];
            let x_sq = builder.ins().fmul(x, x);
            let y_sq = builder.ins().fmul(y, y);
            let denom = builder.ins().fadd(x_sq, y_sq);

            let grad_y = builder.ins().fdiv(x, denom);
            let grad_y = builder.ins().fmul(grad, grad_y);

            let neg_y = builder.ins().fneg(y);
            let grad_x = builder.ins().fdiv(neg_y, denom);
            let grad_x = builder.ins().fmul(grad, grad_x);

            accumulate_gradient(node_grads, inputs[0], grad_y, builder);
            accumulate_gradient(node_grads, inputs[1], grad_x, builder);
        }
        OpType::Copysign => {
            // Gradient flows only through magnitude (first argument)
            accumulate_gradient(node_grads, inputs[0], grad, builder);
            // Second argument (sign) has no gradient
        }

        // Ternary operations
        OpType::MulAdd => {
            // d/dx (x * y + z) = y
            // d/dy (x * y + z) = x
            // d/dz (x * y + z) = 1
            let grad_x = builder.ins().fmul(grad, input_vals[1]);
            let grad_y = builder.ins().fmul(grad, input_vals[0]);
            accumulate_gradient(node_grads, inputs[0], grad_x, builder);
            accumulate_gradient(node_grads, inputs[1], grad_y, builder);
            accumulate_gradient(node_grads, inputs[2], grad, builder);
        }

        // Distribution operations - observed value is constant, gradient w.r.t. parameters
        OpType::NormalObservationLogPdf { observed } => {
            // inputs[0] is mean, inputs[1] is std
            let observed_val = builder.ins().f64const(*observed);
            let mean = input_vals[0];
            let std = input_vals[1];

            // d/dμ log N(x | μ, σ) = (x - μ) / σ²
            let std_sq = builder.ins().fmul(std, std);
            let diff = builder.ins().fsub(observed_val, mean);
            let grad_mean = builder.ins().fdiv(diff, std_sq);
            let grad_mean = builder.ins().fmul(grad, grad_mean);
            accumulate_gradient(node_grads, inputs[0], grad_mean, builder);

            // d/dσ log N(x | μ, σ) = -1/σ + (x - μ)² / σ³
            let one = builder.ins().f64const(1.0);
            let neg_one_over_std = builder.ins().fdiv(one, std);
            let neg_one_over_std = builder.ins().fneg(neg_one_over_std);
            let diff_sq = builder.ins().fmul(diff, diff);
            let std_cubed = builder.ins().fmul(std_sq, std);
            let term2 = builder.ins().fdiv(diff_sq, std_cubed);
            let grad_std = builder.ins().fadd(neg_one_over_std, term2);
            let grad_std = builder.ins().fmul(grad, grad_std);
            accumulate_gradient(node_grads, inputs[1], grad_std, builder);
        }
        OpType::GammaObservationLogPdf { observed } => {
            // inputs[0] is shape, inputs[1] is rate
            let observed_val = builder.ins().f64const(*observed);
            let shape = input_vals[0];
            let rate = input_vals[1];

            // d/dα log Gamma(x | α, β) = log(β) + log(x) - digamma(α)
            let log_rate = emit_log_approx(builder, rate);
            let log_observed = emit_log_approx(builder, observed_val);
            let sum = builder.ins().fadd(log_rate, log_observed);
            let digamma_shape = emit_digamma_approx(builder, shape);
            let grad_shape = builder.ins().fsub(sum, digamma_shape);
            let grad_shape = builder.ins().fmul(grad, grad_shape);
            accumulate_gradient(node_grads, inputs[0], grad_shape, builder);

            // d/dβ log Gamma(x | α, β) = α / β - x
            let term1 = builder.ins().fdiv(shape, rate);
            let grad_rate = builder.ins().fsub(term1, observed_val);
            let grad_rate = builder.ins().fmul(grad, grad_rate);
            accumulate_gradient(node_grads, inputs[1], grad_rate, builder);
        }
        OpType::BetaObservationLogPdf { observed } => {
            // inputs[0] is alpha, inputs[1] is beta
            let observed_val = builder.ins().f64const(*observed);
            let alpha = input_vals[0];
            let beta = input_vals[1];

            // d/dα log Beta(x | α, β) = log(x) - digamma(α) + digamma(α + β)
            let log_observed = emit_log_approx(builder, observed_val);
            let digamma_alpha = emit_digamma_approx(builder, alpha);
            let alpha_plus_beta = builder.ins().fadd(alpha, beta);
            let digamma_sum = emit_digamma_approx(builder, alpha_plus_beta);
            let grad_alpha = builder.ins().fsub(log_observed, digamma_alpha);
            let grad_alpha = builder.ins().fadd(grad_alpha, digamma_sum);
            let grad_alpha = builder.ins().fmul(grad, grad_alpha);
            accumulate_gradient(node_grads, inputs[0], grad_alpha, builder);

            // d/dβ log Beta(x | α, β) = log(1 - x) - digamma(β) + digamma(α + β)
            let one = builder.ins().f64const(1.0);
            let one_minus_observed = builder.ins().fsub(one, observed_val);
            let log_one_minus_observed = emit_log_approx(builder, one_minus_observed);
            let digamma_beta = emit_digamma_approx(builder, beta);
            let grad_beta = builder.ins().fsub(log_one_minus_observed, digamma_beta);
            let grad_beta = builder.ins().fadd(grad_beta, digamma_sum);
            let grad_beta = builder.ins().fmul(grad, grad_beta);
            accumulate_gradient(node_grads, inputs[1], grad_beta, builder);
        }
        OpType::BernoulliObservationLogPmf { observed } => {
            // inputs[0] is p
            let obs = builder.ins().f64const(if *observed { 1.0 } else { 0.0 });
            let p = input_vals[0];

            // d/dp log Bernoulli(x | p) = x/p - (1-x)/(1-p)
            let one = builder.ins().f64const(1.0);
            let one_minus_p = builder.ins().fsub(one, p);
            let one_minus_obs = builder.ins().fsub(one, obs);

            let term1 = builder.ins().fdiv(obs, p);
            let term2 = builder.ins().fdiv(one_minus_obs, one_minus_p);
            let derivative = builder.ins().fsub(term1, term2);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient(node_grads, inputs[0], grad_contrib, builder);
        }
        OpType::UniformObservationLogPdf { .. } => {
            // Uniform distribution has zero gradient w.r.t. its value
            // (derivative of indicator function is 0 almost everywhere)
        }

        // Sample operations
        OpType::NormalSampleLogPdf => {
            samples::emit_normal_sample_grad(
                builder,
                input_vals[0], // param_value
                input_vals[1], // mean
                input_vals[2], // std
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::GammaSampleLogPdf => {
            samples::emit_gamma_sample_grad(
                builder,
                input_vals[0], // param_value
                input_vals[1], // shape
                input_vals[2], // rate
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::BetaSampleLogPdf => {
            samples::emit_beta_sample_grad(
                builder,
                input_vals[0], // param_value
                input_vals[1], // alpha
                input_vals[2], // beta
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::UniformSampleLogPdf => {
            samples::emit_uniform_sample_grad(builder, grad, inputs, node_grads);
        }

        OpType::Factor => {
            // Factor is an identity operation for gradients
            // Gradient passes through unchanged to the input
            accumulate_gradient(node_grads, inputs[0], grad, builder);
        }

        // Missing operations not yet implemented
        OpType::Sinh | OpType::Cosh | OpType::Floor | OpType::Ceil | OpType::Round | OpType::Trunc | OpType::Fract => {
            // For now, don't propagate gradients
            // TODO: Implement gradients for these operations
        }

        // Continuous Distribution Observation Gradients
        OpType::ExponentialObservationLogPdf { observed } => {
            let observed_val = builder.ins().f64const(*observed);
            observations::emit_exponential_observation_grad(
                builder,
                input_vals[0],
                observed_val,
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::LognormalObservationLogPdf { observed } => {
            let observed_val = builder.ins().f64const(*observed);
            observations::emit_lognormal_observation_grad(
                builder,
                input_vals[0],
                input_vals[1],
                observed_val,
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::LaplaceObservationLogPdf { observed } => {
            let observed_val = builder.ins().f64const(*observed);
            observations::emit_laplace_observation_grad(
                builder,
                input_vals[0],
                input_vals[1],
                observed_val,
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::CauchyObservationLogPdf { observed } => {
            let observed_val = builder.ins().f64const(*observed);
            observations::emit_cauchy_observation_grad(
                builder,
                input_vals[0],
                input_vals[1],
                observed_val,
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::StudentTObservationLogPdf { observed } => {
            let observed_val = builder.ins().f64const(*observed);
            observations::emit_student_t_observation_grad(
                builder,
                input_vals[0],
                input_vals[1],
                input_vals[2],
                observed_val,
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::InverseGammaObservationLogPdf { observed } => {
            let observed_val = builder.ins().f64const(*observed);
            observations::emit_inverse_gamma_observation_grad(
                builder,
                input_vals[0],
                input_vals[1],
                observed_val,
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::HalfCauchyObservationLogPdf { observed } => {
            let observed_val = builder.ins().f64const(*observed);
            observations::emit_half_cauchy_observation_grad(
                builder,
                input_vals[0],
                observed_val,
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::ChiSquareObservationLogPdf { observed } => {
            let observed_val = builder.ins().f64const(*observed);
            observations::emit_chi_square_observation_grad(
                builder,
                input_vals[0],
                observed_val,
                grad,
                inputs,
                node_grads,
            );
        }

        // Discrete Distribution Observation Gradients
        OpType::CategoricalObservationLogPmf { observed: _ } => {
            observations::emit_categorical_observation_grad(
                builder,
                input_vals[0], // Pre-selected log probability
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::BinomialObservationLogPmf { observed } => {
            observations::emit_binomial_observation_grad(
                builder,
                input_vals[0], // n
                input_vals[1], // p
                *observed,
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::GeometricObservationLogPmf { observed } => {
            observations::emit_geometric_observation_grad(
                builder,
                input_vals[0], // p
                *observed,
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::DiscreteUniformObservationLogPmf { observed: _ } => {
            observations::emit_discrete_uniform_observation_grad(
                builder,
                input_vals[0], // low
                input_vals[1], // high
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::NegativeBinomialObservationLogPmf { observed } => {
            observations::emit_negative_binomial_observation_grad(
                builder,
                input_vals[0], // r
                input_vals[1], // p
                *observed,
                grad,
                inputs,
                node_grads,
            );
        }

        // TODO: Implement remaining observation distributions
        OpType::LogisticObservationLogPdf { .. }
        | OpType::WeibullObservationLogPdf { .. }
        | OpType::FDistributionObservationLogPdf { .. } => {
            // These need more complex gradient implementations
            // For now, don't propagate gradients (placeholder)
        }

        // Sample distribution gradients - now implemented!
        OpType::ExponentialSampleLogPdf => {
            samples::emit_exponential_sample_grad(
                builder,
                input_vals[1], // rate
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::LognormalSampleLogPdf => {
            samples::emit_lognormal_sample_grad(
                builder,
                input_vals[0], // param_value
                input_vals[1], // mu
                input_vals[2], // sigma
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::LaplaceSampleLogPdf => {
            samples::emit_laplace_sample_grad(
                builder,
                input_vals[0], // param_value
                input_vals[1], // location
                input_vals[2], // scale
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::CauchySampleLogPdf => {
            samples::emit_cauchy_sample_grad(
                builder,
                input_vals[0], // param_value
                input_vals[1], // location
                input_vals[2], // scale
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::StudentTSampleLogPdf => {
            samples::emit_student_t_sample_grad(
                builder,
                input_vals[0], // param_value
                input_vals[1], // nu
                input_vals[2], // location
                input_vals[3], // scale
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::InverseGammaSampleLogPdf => {
            samples::emit_inverse_gamma_sample_grad(
                builder,
                input_vals[0], // param_value
                input_vals[1], // shape
                input_vals[2], // scale
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::HalfCauchySampleLogPdf => {
            samples::emit_half_cauchy_sample_grad(
                builder,
                input_vals[0], // param_value
                input_vals[1], // scale
                grad,
                inputs,
                node_grads,
            );
        }
        OpType::ChiSquareSampleLogPdf => {
            samples::emit_chi_square_sample_grad(
                builder,
                input_vals[0], // param_value
                input_vals[1], // nu
                grad,
                inputs,
                node_grads,
            );
        }
        // TODO: Implement remaining sample distributions
        OpType::LogisticSampleLogPdf | OpType::WeibullSampleLogPdf | OpType::FDistributionSampleLogPdf => {
            // These need more complex mathematical derivatives
            // For now, don't propagate gradients (placeholder)
        }
    }
}
