//! Backward pass for reverse-mode automatic differentiation.
//!
//! This module implements the backpropagation algorithm to compute gradients
//! of the log probability with respect to all parameters. It traverses the
//! computation graph in reverse topological order, accumulating gradients
//! according to the chain rule.

use cranelift::prelude::*;
use cranelift_codegen::ir::condcodes::FloatCC;
use fxhash::FxHashMap;

use super::accumulate::accumulate_gradient_with_debug;
use crate::infrastructure::ir::{Constraint, Expr, ExprId, Graph};
use crate::jit::ir_compiler::distributions::IRDistribution;
use crate::jit::ir_compiler::distributions::continuous::{
    Beta, Cauchy, ChiSquare, Exponential, FDistribution, Gamma, HalfCauchy, InverseGamma, Laplace, Logistic, Lognormal,
    Normal, StudentT, Uniform, Weibull,
};
use crate::jit::ir_compiler::distributions::discrete::{
    Bernoulli, Binomial, Categorical, DiscreteUniform, Geometric, Multinomial, NegativeBinomial, Poisson,
};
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
    order: &[ExprId],
    node_values: &FxHashMap<ExprId, Value>,
    constrained_values: &FxHashMap<ExprId, Value>,
    param_transforms: &FxHashMap<usize, Constraint>,
    grads_ptr: Value,
    check_domains: bool,
) {
    let mut node_grads: FxHashMap<ExprId, Value> = FxHashMap::default();

    // Seed gradients based on computation pattern
    // This is CRITICAL for correct gradient computation
    match &graph.pattern {
        crate::infrastructure::ir::ComputationPattern::DirectOutput { output_node } => {
            // For direct outputs, seed the output node with 1.0
            #[cfg(debug_assertions)]
            {
                let debug_name = graph.format_node_debug(*output_node);
                tracing::debug!("Seeding DirectOutput node {} with 1.0", debug_name);
            }
            #[cfg(not(debug_assertions))]
            tracing::debug!("Seeding DirectOutput node {:?} with 1.0", output_node);
            node_grads.insert(*output_node, builder.ins().f64const(1.0));
        }
        crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            // CORRECT IMPLEMENTATION: For LogProbAccumulation, we model the implicit sum operation.
            // The pattern log_prob = sum(log_pdf_terms) means each term contributes with coefficient 1.0.
            // In reverse mode: d(log_prob)/d(log_pdf_i) = 1.0 for each term.
            // Therefore, we seed each term with 1.0.
            tracing::debug!("Seeding {} log probability terms", log_pdf_terms.len());
            for (i, &term_id) in log_pdf_terms.iter().enumerate() {
                let node_description = graph.get_node(term_id).map_or("MISSING".to_string(), |node| {
                    #[cfg(debug_assertions)]
                    {
                        let debug_name = graph.format_node_debug(term_id);
                        match node {
                            crate::infrastructure::ir::Expr::Parameter { index, constraint } => {
                                format!("{debug_name} Parameter(index={index}, constraint={constraint:?})")
                            }
                            crate::infrastructure::ir::Expr::Constant(val) => {
                                format!("{debug_name} Constant({val})")
                            }
                            crate::infrastructure::ir::Expr::RandomVariable {
                                distribution,
                                parameters,
                                ..
                            } => {
                                let input_names: Vec<String> =
                                    parameters.iter().map(|&id| graph.format_node_debug(id)).collect();
                                format!(
                                    "{} RandomVariable({:?}, params=[{}])",
                                    debug_name,
                                    distribution,
                                    input_names.join(", ")
                                )
                            }
                            expr => {
                                let inputs = graph.get_inputs(term_id);
                                let input_names: Vec<String> =
                                    inputs.iter().map(|&id| graph.format_node_debug(id)).collect();
                                format!(
                                    "{} Operation({:?}, inputs=[{}])",
                                    debug_name,
                                    expr,
                                    input_names.join(", ")
                                )
                            }
                        }
                    }
                    #[cfg(not(debug_assertions))]
                    {
                        match node {
                            crate::infrastructure::ir::Expr::Parameter { index, constraint } => {
                                format!("Parameter(index={}, constraint={:?})", index, constraint)
                            }
                            crate::infrastructure::ir::Expr::Constant(val) => format!("Constant({})", val),
                            crate::infrastructure::ir::Expr::Computation { op, inputs } => {
                                format!("Operation({:?}, inputs={:?})", op, inputs)
                            }
                            crate::infrastructure::ir::Expr::RandomVariable {
                                distribution,
                                is_observed,
                                ..
                            } => {
                                format!("RandomVariable({:?}, observed={})", distribution, is_observed)
                            }
                        }
                    }
                });
                tracing::debug!("Seeding term {}: {}", i, node_description);
                node_grads.insert(term_id, builder.ins().f64const(1.0));
            }
        }
    }

    // Traverse in reverse topological order for backpropagation
    for &node_id in order.iter().rev() {
        let expr = graph.get_expr(node_id);
        if expr.is_none() {
            #[cfg(debug_assertions)]
            {
                let debug_name = graph.format_node_debug(node_id);
                tracing::error!("Node {} in topological order doesn't exist in graph", debug_name);
            }
            #[cfg(not(debug_assertions))]
            tracing::error!("Node {:?} in topological order doesn't exist in graph", node_id);

            tracing::error!("Graph has {} nodes", graph.node_count());
            tracing::error!("Node IDs in graph: {:?}", graph.nodes().collect::<Vec<_>>());
            panic!("Node must exist");
        }
        let expr = expr.unwrap();

        // Only process if this node has a gradient
        if let Some(&grad) = node_grads.get(&node_id) {
            match expr {
                Expr::Parameter { index, .. } => {
                    // Apply chain rule through constraint transform AND add Jacobian adjustment gradient
                    let final_grad = if let Some(&constraint) = param_transforms.get(index) {
                        // Check if we need Jacobian adjustment (only for log prob accumulation)
                        let include_jacobian = matches!(
                            graph.pattern,
                            crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { .. }
                        );
                        tracing::debug!(
                            "Parameter {:?} has constraint {:?}, jacobian={}",
                            node_id,
                            constraint,
                            include_jacobian
                        );
                        tracing::debug!("Input gradient: {:?}", grad);
                        let result = compute_parameter_gradient(
                            builder,
                            grad,
                            constraint,
                            node_id,
                            constrained_values,
                            include_jacobian,
                        );
                        tracing::debug!("Output gradient: {:?}", result);
                        result
                    } else {
                        tracing::debug!("Parameter {:?} unconstrained, grad={:?}", node_id, grad);
                        grad
                    };

                    // Store gradient to output array
                    tracing::debug!(
                        "Storing gradient for parameter {:?} (index {}): {:?}",
                        node_id,
                        index,
                        final_grad
                    );
                    let offset = builder.ins().iconst(types::I64, (*index as i64) * 8);
                    let addr = builder.ins().iadd(grads_ptr, offset);
                    builder.ins().store(MemFlags::trusted(), final_grad, addr, 0);
                }

                Expr::Constant(_) => {
                    // Constants have no gradient to propagate
                }

                Expr::RandomVariable { .. } => {
                    // RandomVariable nodes should not appear during reverse mode compilation
                    // They should have been converted to operations by optimization passes
                    panic!("RandomVariable nodes should not appear during JIT compilation");
                }

                _ => {
                    // All other expressions are operations that need gradient propagation
                    let inputs = graph.get_inputs(node_id);

                    // Get input values for operations that need them
                    let input_vals: Vec<Value> =
                        get_input_values(inputs, expr, node_values, constrained_values, param_transforms);

                    // Propagate gradients based on operation type
                    propagate_operation_gradients(
                        builder,
                        expr,
                        inputs,
                        &input_vals,
                        grad,
                        node_id,
                        node_values,
                        &mut node_grads,
                        graph,
                        check_domains,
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
    node_id: ExprId,
    constrained_values: &FxHashMap<ExprId, Value>,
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
    inputs: &[ExprId],
    expr: &Expr,
    node_values: &FxHashMap<ExprId, Value>,
    constrained_values: &FxHashMap<ExprId, Value>,
    param_transforms: &FxHashMap<usize, Constraint>,
) -> Vec<Value> {
    inputs
        .iter()
        .map(|&id| {
            // For sample operations, use the same value selection as forward pass
            if matches!(
                expr,
                Expr::GammaLogPdf | Expr::BetaLogPdf | Expr::NormalLogPdf | Expr::UniformLogPdf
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
    expr: &Expr,
    inputs: &[ExprId],
    input_vals: &[Value],
    grad: Value,
    node_id: ExprId,
    node_values: &FxHashMap<ExprId, Value>,
    node_grads: &mut FxHashMap<ExprId, Value>,
    graph: &Graph,
    check_domains: bool,
) {
    #[allow(clippy::match_same_arms)]
    match expr {
        // Unary operations
        Expr::Neg => {
            // d/dx (-x) = -1
            let neg_grad = builder.ins().fneg(grad);
            accumulate_gradient_with_debug(node_grads, inputs[0], neg_grad, builder, graph);
        }
        Expr::Exp => {
            // d/dx exp(x) = exp(x)
            // Use the computed exp(x) value from forward pass instead of recomputing
            let exp_x = *node_values.get(&node_id).expect("Exp value must exist");
            let grad_contrib = builder.ins().fmul(grad, exp_x);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Log => {
            // d/dx log(x) = 1/x
            // Domain: x > 0, gradient undefined for x <= 0
            let grad_contrib = if check_domains {
                // Check if x > 0 to ensure valid gradient
                let zero = builder.ins().f64const(0.0);
                let x = input_vals[0];
                let is_valid = builder.ins().fcmp(FloatCC::GreaterThan, x, zero);

                // Compute gradient: 1/x (only valid when x > 0)
                let one = builder.ins().f64const(1.0);
                let inv_x = builder.ins().fdiv(one, x);
                let raw_grad = builder.ins().fmul(grad, inv_x);

                // Return 0.0 gradient if domain violation (x <= 0)
                let safe_grad = builder.ins().f64const(0.0);
                builder.ins().select(is_valid, raw_grad, safe_grad)
            } else {
                // No domain checking - compute gradient directly
                let one = builder.ins().f64const(1.0);
                let inv_x = builder.ins().fdiv(one, input_vals[0]);
                builder.ins().fmul(grad, inv_x)
            };
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Sqrt => {
            // d/dx sqrt(x) = 1/(2*sqrt(x))
            // Domain: x >= 0, gradient undefined for x < 0 (and infinite at x = 0)
            let grad_contrib = if check_domains {
                // Check if x > 0 to ensure valid gradient
                // Note: gradient is technically infinite at x=0, we'll return 0 there too
                let zero = builder.ins().f64const(0.0);
                let x = input_vals[0];
                let is_valid = builder.ins().fcmp(FloatCC::GreaterThan, x, zero);

                // Compute gradient: 1/(2*sqrt(x))
                // Use the forward pass value if available to avoid recomputing sqrt
                let sqrt_x = node_values
                    .get(&node_id)
                    .copied()
                    .unwrap_or_else(|| builder.ins().sqrt(x));
                let two = builder.ins().f64const(2.0);
                let two_sqrt_x = builder.ins().fmul(two, sqrt_x);
                let one = builder.ins().f64const(1.0);
                let derivative = builder.ins().fdiv(one, two_sqrt_x);
                let raw_grad = builder.ins().fmul(grad, derivative);

                // Return 0.0 gradient if domain violation (x <= 0)
                let safe_grad = builder.ins().f64const(0.0);
                builder.ins().select(is_valid, raw_grad, safe_grad)
            } else {
                // No domain checking - compute gradient directly
                let sqrt_x = builder.ins().sqrt(input_vals[0]);
                let two = builder.ins().f64const(2.0);
                let two_sqrt_x = builder.ins().fmul(two, sqrt_x);
                let one = builder.ins().f64const(1.0);
                let derivative = builder.ins().fdiv(one, two_sqrt_x);
                builder.ins().fmul(grad, derivative)
            };
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Sigmoid => {
            // d/dx sigmoid(x) = sigmoid(x) * (1 - sigmoid(x))
            let sig_x = emit_sigmoid_approx(builder, input_vals[0]);
            let one = builder.ins().f64const(1.0);
            let one_minus_sig = builder.ins().fsub(one, sig_x);
            let derivative = builder.ins().fmul(sig_x, one_minus_sig);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Sin => {
            // d/dx sin(x) = cos(x)
            let cos_x = emit_cos_approx(builder, input_vals[0]);
            let grad_contrib = builder.ins().fmul(grad, cos_x);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Cos => {
            // d/dx cos(x) = -sin(x)
            let sin_x = emit_sin_approx(builder, input_vals[0]);
            let neg_sin_x = builder.ins().fneg(sin_x);
            let grad_contrib = builder.ins().fmul(grad, neg_sin_x);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Tan => {
            // d/dx tan(x) = sec²(x) = 1/cos²(x)
            let cos_x = emit_cos_approx(builder, input_vals[0]);
            let cos_sq = builder.ins().fmul(cos_x, cos_x);
            let one = builder.ins().f64const(1.0);
            let sec_sq = builder.ins().fdiv(one, cos_sq);
            let grad_contrib = builder.ins().fmul(grad, sec_sq);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::LogGamma => {
            // d/dx log_gamma(x) = digamma(x)
            let digamma_x = emit_digamma_approx(builder, input_vals[0]);
            let grad_contrib = builder.ins().fmul(grad, digamma_x);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Digamma => {
            // d/dx digamma(x) = trigamma(x)
            let trigamma_x = emit_trigamma_approx(builder, input_vals[0]);
            let grad_contrib = builder.ins().fmul(grad, trigamma_x);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Abs => {
            // d/dx |x| = sign(x)
            let zero = builder.ins().f64const(0.0);
            let one = builder.ins().f64const(1.0);
            let neg_one = builder.ins().f64const(-1.0);
            let is_pos = builder.ins().fcmp(FloatCC::GreaterThan, input_vals[0], zero);
            let is_neg = builder.ins().fcmp(FloatCC::LessThan, input_vals[0], zero);
            let pos_result = builder.ins().select(is_pos, one, zero);
            let sign = builder.ins().select(is_neg, neg_one, pos_result);
            let grad_contrib = builder.ins().fmul(grad, sign);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Signum => {
            // d/dx sign(x) = 0 (discontinuous)
            // No gradient to propagate
        }
        Expr::Exp2 => {
            // d/dx 2^x = 2^x * ln(2)
            let ln2 = builder.ins().f64const(2.0_f64.ln());
            let exp2_x = *node_values.get(&node_id).expect("Exp2 value must exist");
            let derivative = builder.ins().fmul(exp2_x, ln2);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::ExpM1 => {
            // d/dx (exp(x) - 1) = exp(x)
            let exp_x = emit_exp_approx(builder, input_vals[0]);
            let grad_contrib = builder.ins().fmul(grad, exp_x);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Log2 => {
            // d/dx log₂(x) = 1/(x * ln(2))
            let ln2 = builder.ins().f64const(2.0_f64.ln());
            let x_ln2 = builder.ins().fmul(input_vals[0], ln2);
            let one = builder.ins().f64const(1.0);
            let derivative = builder.ins().fdiv(one, x_ln2);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Log10 => {
            // d/dx log₁₀(x) = 1/(x * ln(10))
            let ln10 = builder.ins().f64const(10.0_f64.ln());
            let x_ln10 = builder.ins().fmul(input_vals[0], ln10);
            let one = builder.ins().f64const(1.0);
            let derivative = builder.ins().fdiv(one, x_ln10);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Ln1p => {
            // d/dx ln(1 + x) = 1/(1 + x)
            let one = builder.ins().f64const(1.0);
            let one_plus_x = builder.ins().fadd(one, input_vals[0]);
            let derivative = builder.ins().fdiv(one, one_plus_x);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Cbrt => {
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
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Inv => {
            // d/dx (1/x) = -1/x²
            let neg_one = builder.ins().f64const(-1.0);
            let x_sq = builder.ins().fmul(input_vals[0], input_vals[0]);
            let derivative = builder.ins().fdiv(neg_one, x_sq);
            let grad_contrib = builder.ins().fmul(grad, derivative);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Sinh => {
            // ∂(sinh(x))/∂x = cosh(x) = (exp(x) + exp(-x))/2
            let x = input_vals[0];
            let exp_x = emit_exp_approx(builder, x);
            let neg_x = builder.ins().fneg(x);
            let exp_neg_x = emit_exp_approx(builder, neg_x);
            let sum = builder.ins().fadd(exp_x, exp_neg_x);
            let two = builder.ins().f64const(2.0);
            let grad_contrib = builder.ins().fdiv(sum, two);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Cosh => {
            // ∂(cosh(x))/∂x = sinh(x) = (exp(x) - exp(-x))/2
            let x = input_vals[0];
            let exp_x = emit_exp_approx(builder, x);
            let neg_x = builder.ins().fneg(x);
            let exp_neg_x = emit_exp_approx(builder, neg_x);
            let diff = builder.ins().fsub(exp_x, exp_neg_x);
            let two = builder.ins().f64const(2.0);
            let grad_contrib = builder.ins().fdiv(diff, two);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Tanh => {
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
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Floor | Expr::Ceil | Expr::Round | Expr::Trunc => {
            // These operations have zero derivative almost everywhere
            let grad_contrib = builder.ins().f64const(0.0);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }
        Expr::Fract => {
            // ∂(fract(x))/∂x = 1 (except at integer values)
            let grad_contrib = builder.ins().f64const(1.0);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_contrib, builder, graph);
        }

        // Binary operations
        Expr::Add => {
            // d/dx (x + y) = 1, d/dy (x + y) = 1
            accumulate_gradient_with_debug(node_grads, inputs[0], grad, builder, graph);
            accumulate_gradient_with_debug(node_grads, inputs[1], grad, builder, graph);
        }
        Expr::Sub => {
            // d/dx (x - y) = 1, d/dy (x - y) = -1
            accumulate_gradient_with_debug(node_grads, inputs[0], grad, builder, graph);
            let neg_grad = builder.ins().fneg(grad);
            accumulate_gradient_with_debug(node_grads, inputs[1], neg_grad, builder, graph);
        }
        Expr::Mul => {
            // d/dx (x * y) = y, d/dy (x * y) = x
            let grad_x = builder.ins().fmul(grad, input_vals[1]);
            let grad_y = builder.ins().fmul(grad, input_vals[0]);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_x, builder, graph);
            accumulate_gradient_with_debug(node_grads, inputs[1], grad_y, builder, graph);
        }
        Expr::Div => {
            // d/dx (x / y) = 1/y, d/dy (x / y) = -x/y²
            // Domain: y != 0, gradients undefined for y = 0
            if check_domains {
                // Check if y != 0 to ensure valid gradients
                let zero = builder.ins().f64const(0.0);
                let y = input_vals[1];
                let is_valid = builder.ins().fcmp(FloatCC::NotEqual, y, zero);

                // Compute gradient w.r.t. x: 1/y
                let one = builder.ins().f64const(1.0);
                let inv_y = builder.ins().fdiv(one, y);
                let raw_grad_x = builder.ins().fmul(grad, inv_y);

                // Compute gradient w.r.t. y: -x/y²
                let x = input_vals[0];
                let x_div_y = builder.ins().fdiv(x, y);
                let neg_x_div_y = builder.ins().fneg(x_div_y);
                let neg_x_div_y2 = builder.ins().fdiv(neg_x_div_y, y);
                let raw_grad_y = builder.ins().fmul(grad, neg_x_div_y2);

                // Return 0.0 gradients if domain violation (y = 0)
                let safe_grad = builder.ins().f64const(0.0);
                let grad_x = builder.ins().select(is_valid, raw_grad_x, safe_grad);
                let grad_y = builder.ins().select(is_valid, raw_grad_y, safe_grad);

                accumulate_gradient_with_debug(node_grads, inputs[0], grad_x, builder, graph);
                accumulate_gradient_with_debug(node_grads, inputs[1], grad_y, builder, graph);
            } else {
                // No domain checking - compute gradients directly
                let one = builder.ins().f64const(1.0);
                let inv_y = builder.ins().fdiv(one, input_vals[1]);
                let grad_x = builder.ins().fmul(grad, inv_y);

                let x_div_y = builder.ins().fdiv(input_vals[0], input_vals[1]);
                let neg_x_div_y = builder.ins().fneg(x_div_y);
                let neg_x_div_y2 = builder.ins().fdiv(neg_x_div_y, input_vals[1]);
                let grad_y = builder.ins().fmul(grad, neg_x_div_y2);

                accumulate_gradient_with_debug(node_grads, inputs[0], grad_x, builder, graph);
                accumulate_gradient_with_debug(node_grads, inputs[1], grad_y, builder, graph);
            }
        }
        Expr::Pow => {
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

            accumulate_gradient_with_debug(node_grads, inputs[0], grad_x, builder, graph);
            accumulate_gradient_with_debug(node_grads, inputs[1], grad_y, builder, graph);
        }
        Expr::Max => {
            // Subgradient: gradient flows to the larger input
            let x = input_vals[0];
            let y = input_vals[1];
            let is_x_greater = builder.ins().fcmp(FloatCC::GreaterThan, x, y);
            let zero = builder.ins().f64const(0.0);
            let grad_x = builder.ins().select(is_x_greater, grad, zero);
            let grad_y = builder.ins().select(is_x_greater, zero, grad);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_x, builder, graph);
            accumulate_gradient_with_debug(node_grads, inputs[1], grad_y, builder, graph);
        }
        Expr::Min => {
            // Subgradient: gradient flows to the smaller input
            let x = input_vals[0];
            let y = input_vals[1];
            let is_x_less = builder.ins().fcmp(FloatCC::LessThan, x, y);
            let zero = builder.ins().f64const(0.0);
            let grad_x = builder.ins().select(is_x_less, grad, zero);
            let grad_y = builder.ins().select(is_x_less, zero, grad);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_x, builder, graph);
            accumulate_gradient_with_debug(node_grads, inputs[1], grad_y, builder, graph);
        }
        Expr::Atan2 => {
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

            accumulate_gradient_with_debug(node_grads, inputs[0], grad_y, builder, graph);
            accumulate_gradient_with_debug(node_grads, inputs[1], grad_x, builder, graph);
        }
        Expr::Copysign => {
            // Gradient flows only through magnitude (first argument)
            accumulate_gradient_with_debug(node_grads, inputs[0], grad, builder, graph);
            // Second argument (sign) has no gradient
        }

        // Ternary operations
        Expr::MulAdd => {
            // d/dx (x * y + z) = y
            // d/dy (x * y + z) = x
            // d/dz (x * y + z) = 1
            let grad_x = builder.ins().fmul(grad, input_vals[1]);
            let grad_y = builder.ins().fmul(grad, input_vals[0]);
            accumulate_gradient_with_debug(node_grads, inputs[0], grad_x, builder, graph);
            accumulate_gradient_with_debug(node_grads, inputs[1], grad_y, builder, graph);
            accumulate_gradient_with_debug(node_grads, inputs[2], grad, builder, graph);
        }

        // Batch operations
        Expr::Sum => {
            // d/dxᵢ (x₁ + x₂ + ... + xₙ) = 1 for all i
            // The gradient flows equally to all inputs
            for &input_id in inputs {
                accumulate_gradient_with_debug(node_grads, input_id, grad, builder, graph);
            }
        }
        Expr::Product => {
            // d/dxᵢ (x₁ * x₂ * ... * xₙ) = (x₁ * x₂ * ... * xₙ) / xᵢ
            // = Product / xᵢ
            // We need to avoid division by zero, so we compute it differently:
            // For each input, multiply all other inputs together

            if inputs.is_empty() {
                // No inputs, no gradients to propagate
                return;
            }

            // The output value is the product of all inputs
            let product = *node_values.get(&node_id).expect("Product output must exist");

            for (i, &input_id) in inputs.iter().enumerate() {
                // For numerical stability, avoid division by very small numbers
                let xi = input_vals[i];
                let epsilon = builder.ins().f64const(1e-30);
                let abs_xi = {
                    let neg_xi = builder.ins().fneg(xi);
                    builder.ins().fmax(xi, neg_xi)
                };

                // Check if xi is too small to safely divide
                let is_small = builder.ins().fcmp(FloatCC::LessThan, abs_xi, epsilon);

                // If xi is not small, compute product/xi, otherwise use 0
                let zero = builder.ins().f64const(0.0);
                let quotient = builder.ins().fdiv(product, xi);
                let grad_i_val = builder.ins().select(is_small, zero, quotient);
                let grad_i = builder.ins().fmul(grad, grad_i_val);

                accumulate_gradient_with_debug(node_grads, input_id, grad_i, builder, graph);
            }
        }

        Expr::Factor => {
            // Factor is an identity operation for gradients
            // Gradient passes through unchanged to the input
            accumulate_gradient_with_debug(node_grads, inputs[0], grad, builder, graph);
        }

        // Continuous Distribution Log PDF Gradients
        Expr::BetaLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Beta::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::CauchyLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Cauchy::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::ChiSquareLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            ChiSquare::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::ExponentialLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Exponential::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::FDistributionLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            FDistribution::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::GammaLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Gamma::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::HalfCauchyLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            HalfCauchy::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::InverseGammaLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            InverseGamma::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::LaplaceLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Laplace::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::LogisticLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Logistic::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::LognormalLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Lognormal::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::NormalLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]); // Use the actual input node ID, not the operation ID
            let param_ids = &inputs[1..];
            Normal::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::StudentTLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            StudentT::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::UniformLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Uniform::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::WeibullLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Weibull::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }

        // Discrete Distribution Log PMF Gradients
        Expr::BernoulliLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Bernoulli::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::BinomialLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Binomial::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::CategoricalLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Categorical::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::DiscreteUniformLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            DiscreteUniform::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::GeometricLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Geometric::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::MultinomialLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Multinomial::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::NegativeBinomialLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            NegativeBinomial::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }
        Expr::PoissonLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let x_id = Some(inputs[0]);
            let param_ids = &inputs[1..];
            Poisson::emit_grad(builder, grad, x, x_id, params, param_ids, node_grads);
        }

        // Batch operations - implement later with sufficient statistics
        Expr::NormalBatchLogPdf => {
            // For Normal(μ, σ) batch log PDF:
            // log p(x₁,...,xₙ | μ, σ) = -n/2 * log(2π) - n * log(σ) - 1/(2σ²) * Σ(xᵢ - μ)²
            //
            // Gradients:
            // ∂L/∂μ = 1/σ² * (Σxᵢ - nμ)
            // ∂L/∂σ = -n/σ + 1/σ³ * Σ(xᵢ - μ)²
            // ∂L/∂xᵢ = -1/σ² * (xᵢ - μ)

            // Get parameters
            let mu = input_vals[inputs.len() - 2];
            let sigma = input_vals[inputs.len() - 1];

            // Compute common terms
            let one = builder.ins().f64const(1.0);
            let sigma_sq = builder.ins().fmul(sigma, sigma);
            let inv_sigma_sq = builder.ins().fdiv(one, sigma_sq);

            // Count data points
            let n = (inputs.len() - 2) as f64;
            let n_val = builder.ins().f64const(n);

            // Compute sum of data points
            let mut sum_x = builder.ins().f64const(0.0);
            for &input_id in &inputs[..inputs.len() - 2] {
                let x_val = *node_values.get(&input_id).expect("Input value must exist");
                sum_x = builder.ins().fadd(sum_x, x_val);
            }

            // Gradient w.r.t. μ
            let n_mu = builder.ins().fmul(n_val, mu);
            let diff_sum = builder.ins().fsub(sum_x, n_mu);
            let grad_mu = builder.ins().fmul(inv_sigma_sq, diff_sum);
            let grad_mu_contrib = builder.ins().fmul(grad, grad_mu);
            accumulate_gradient_with_debug(node_grads, inputs[inputs.len() - 2], grad_mu_contrib, builder, graph);

            // Gradient w.r.t. σ
            let inv_sigma = builder.ins().fdiv(one, sigma);
            let neg_n = builder.ins().fneg(n_val);
            let neg_n_over_sigma = builder.ins().fmul(neg_n, inv_sigma);

            // Compute sum of squared differences
            let mut sum_sq_diff = builder.ins().f64const(0.0);
            for &input_id in &inputs[..inputs.len() - 2] {
                let x_val = *node_values.get(&input_id).expect("Input value must exist");
                let diff = builder.ins().fsub(x_val, mu);
                let diff_sq = builder.ins().fmul(diff, diff);
                sum_sq_diff = builder.ins().fadd(sum_sq_diff, diff_sq);
            }

            let sigma_cubed = builder.ins().fmul(sigma_sq, sigma);
            let inv_sigma_cubed = builder.ins().fdiv(one, sigma_cubed);
            let second_term = builder.ins().fmul(inv_sigma_cubed, sum_sq_diff);
            let grad_sigma = builder.ins().fadd(neg_n_over_sigma, second_term);
            let grad_sigma_contrib = builder.ins().fmul(grad, grad_sigma);
            accumulate_gradient_with_debug(node_grads, inputs[inputs.len() - 1], grad_sigma_contrib, builder, graph);

            // Gradient w.r.t. each data point xᵢ
            let neg_inv_sigma_sq = builder.ins().fneg(inv_sigma_sq);
            for &input_id in &inputs[..inputs.len() - 2] {
                let x_val = *node_values.get(&input_id).expect("Input value must exist");
                let diff = builder.ins().fsub(x_val, mu);
                let grad_xi = builder.ins().fmul(neg_inv_sigma_sq, diff);
                let grad_xi_contrib = builder.ins().fmul(grad, grad_xi);
                accumulate_gradient_with_debug(node_grads, input_id, grad_xi_contrib, builder, graph);
            }
        }
        Expr::ExponentialBatchLogPdf => {
            // For Exponential(λ) batch log PDF:
            // log p(x₁,...,xₙ | λ) = n * log(λ) - λ * Σxᵢ
            //
            // Gradients:
            // ∂L/∂λ = n/λ - Σxᵢ
            // ∂L/∂xᵢ = -λ

            // Get rate parameter
            let lambda = input_vals[inputs.len() - 1];

            // Count data points and compute sum
            let n = (inputs.len() - 1) as f64;
            let n_val = builder.ins().f64const(n);

            let mut sum_x = builder.ins().f64const(0.0);
            for &input_id in &inputs[..inputs.len() - 1] {
                let x_val = *node_values.get(&input_id).expect("Input value must exist");
                sum_x = builder.ins().fadd(sum_x, x_val);
            }

            // Gradient w.r.t. λ
            let one = builder.ins().f64const(1.0);
            let inv_lambda = builder.ins().fdiv(one, lambda);
            let n_over_lambda = builder.ins().fmul(n_val, inv_lambda);
            let grad_lambda = builder.ins().fsub(n_over_lambda, sum_x);
            let grad_lambda_contrib = builder.ins().fmul(grad, grad_lambda);
            accumulate_gradient_with_debug(
                node_grads,
                inputs[inputs.len() - 1],
                grad_lambda_contrib,
                builder,
                graph,
            );

            // Gradient w.r.t. each data point xᵢ
            let neg_lambda = builder.ins().fneg(lambda);
            let grad_xi_contrib = builder.ins().fmul(grad, neg_lambda);
            for &input_id in &inputs[..inputs.len() - 1] {
                accumulate_gradient_with_debug(node_grads, input_id, grad_xi_contrib, builder, graph);
            }
        }
        Expr::GammaBatchLogPdf => {
            // For Gamma(α, β) batch log PDF:
            // log p(x₁,...,xₙ | α, β) = n*α*log(β) - n*log(Γ(α)) + (α-1)*Σlog(xᵢ) - β*Σxᵢ
            //
            // Gradients:
            // ∂L/∂α = n*log(β) - n*ψ(α) + Σlog(xᵢ)
            // ∂L/∂β = n*α/β - Σxᵢ
            // ∂L/∂xᵢ = (α-1)/xᵢ - β

            // Get parameters
            let alpha = input_vals[inputs.len() - 2];
            let beta = input_vals[inputs.len() - 1];

            // Count data points
            let n = (inputs.len() - 2) as f64;
            let n_val = builder.ins().f64const(n);

            // Compute sufficient statistics
            let mut sum_x = builder.ins().f64const(0.0);
            let mut sum_log_x = builder.ins().f64const(0.0);
            for &input_id in &inputs[..inputs.len() - 2] {
                let x_val = *node_values.get(&input_id).expect("Input value must exist");
                sum_x = builder.ins().fadd(sum_x, x_val);
                let log_x = emit_log_approx(builder, x_val);
                sum_log_x = builder.ins().fadd(sum_log_x, log_x);
            }

            // Gradient w.r.t. α
            let log_beta = emit_log_approx(builder, beta);
            let n_log_beta = builder.ins().fmul(n_val, log_beta);
            let digamma_alpha = emit_digamma_approx(builder, alpha);
            let n_digamma_alpha = builder.ins().fmul(n_val, digamma_alpha);
            let grad_alpha = builder.ins().fsub(n_log_beta, n_digamma_alpha);
            let grad_alpha = builder.ins().fadd(grad_alpha, sum_log_x);
            let grad_alpha_contrib = builder.ins().fmul(grad, grad_alpha);
            accumulate_gradient_with_debug(node_grads, inputs[inputs.len() - 2], grad_alpha_contrib, builder, graph);

            // Gradient w.r.t. β
            let one = builder.ins().f64const(1.0);
            let inv_beta = builder.ins().fdiv(one, beta);
            let n_alpha = builder.ins().fmul(n_val, alpha);
            let n_alpha_over_beta = builder.ins().fmul(n_alpha, inv_beta);
            let grad_beta = builder.ins().fsub(n_alpha_over_beta, sum_x);
            let grad_beta_contrib = builder.ins().fmul(grad, grad_beta);
            accumulate_gradient_with_debug(node_grads, inputs[inputs.len() - 1], grad_beta_contrib, builder, graph);

            // Gradient w.r.t. each data point xᵢ
            let alpha_minus_1 = builder.ins().fsub(alpha, one);
            let neg_beta = builder.ins().fneg(beta);
            for &input_id in &inputs[..inputs.len() - 2] {
                let x_val = *node_values.get(&input_id).expect("Input value must exist");
                let inv_x = builder.ins().fdiv(one, x_val);
                let first_term = builder.ins().fmul(alpha_minus_1, inv_x);
                let grad_xi = builder.ins().fadd(first_term, neg_beta);
                let grad_xi_contrib = builder.ins().fmul(grad, grad_xi);
                accumulate_gradient_with_debug(node_grads, input_id, grad_xi_contrib, builder, graph);
            }
        }
        Expr::BetaBatchLogPdf => {
            // For Beta(α, β) batch log PDF:
            // log p(x₁,...,xₙ | α, β) = n*log(B(α,β)) + (α-1)*Σlog(xᵢ) + (β-1)*Σlog(1-xᵢ)
            // where log(B(α,β)) = log(Γ(α)) + log(Γ(β)) - log(Γ(α+β))
            //
            // Gradients:
            // ∂L/∂α = n*(ψ(α) - ψ(α+β)) + Σlog(xᵢ)
            // ∂L/∂β = n*(ψ(β) - ψ(α+β)) + Σlog(1-xᵢ)
            // ∂L/∂xᵢ = (α-1)/xᵢ - (β-1)/(1-xᵢ)

            // Get parameters
            let alpha = input_vals[inputs.len() - 2];
            let beta = input_vals[inputs.len() - 1];

            // Count data points
            let n = (inputs.len() - 2) as f64;
            let n_val = builder.ins().f64const(n);
            let one = builder.ins().f64const(1.0);

            // Compute sufficient statistics
            let mut sum_log_x = builder.ins().f64const(0.0);
            let mut sum_log_1_minus_x = builder.ins().f64const(0.0);
            for &input_id in &inputs[..inputs.len() - 2] {
                let x_val = *node_values.get(&input_id).expect("Input value must exist");
                let log_x = emit_log_approx(builder, x_val);
                sum_log_x = builder.ins().fadd(sum_log_x, log_x);

                let one_minus_x = builder.ins().fsub(one, x_val);
                let log_1_minus_x = emit_log_approx(builder, one_minus_x);
                sum_log_1_minus_x = builder.ins().fadd(sum_log_1_minus_x, log_1_minus_x);
            }

            // Common terms for gradients
            let alpha_plus_beta = builder.ins().fadd(alpha, beta);
            let digamma_alpha_plus_beta = emit_digamma_approx(builder, alpha_plus_beta);
            let n_digamma_alpha_plus_beta = builder.ins().fmul(n_val, digamma_alpha_plus_beta);

            // Gradient w.r.t. α
            let digamma_alpha = emit_digamma_approx(builder, alpha);
            let n_digamma_alpha = builder.ins().fmul(n_val, digamma_alpha);
            let grad_alpha = builder.ins().fsub(n_digamma_alpha, n_digamma_alpha_plus_beta);
            let grad_alpha = builder.ins().fadd(grad_alpha, sum_log_x);
            let grad_alpha_contrib = builder.ins().fmul(grad, grad_alpha);
            accumulate_gradient_with_debug(node_grads, inputs[inputs.len() - 2], grad_alpha_contrib, builder, graph);

            // Gradient w.r.t. β
            let digamma_beta = emit_digamma_approx(builder, beta);
            let n_digamma_beta = builder.ins().fmul(n_val, digamma_beta);
            let grad_beta = builder.ins().fsub(n_digamma_beta, n_digamma_alpha_plus_beta);
            let grad_beta = builder.ins().fadd(grad_beta, sum_log_1_minus_x);
            let grad_beta_contrib = builder.ins().fmul(grad, grad_beta);
            accumulate_gradient_with_debug(node_grads, inputs[inputs.len() - 1], grad_beta_contrib, builder, graph);

            // Gradient w.r.t. each data point xᵢ
            let alpha_minus_1 = builder.ins().fsub(alpha, one);
            let beta_minus_1 = builder.ins().fsub(beta, one);
            for &input_id in &inputs[..inputs.len() - 2] {
                let x_val = *node_values.get(&input_id).expect("Input value must exist");

                // (α-1)/xᵢ
                let inv_x = builder.ins().fdiv(one, x_val);
                let first_term = builder.ins().fmul(alpha_minus_1, inv_x);

                // -(β-1)/(1-xᵢ)
                let one_minus_x = builder.ins().fsub(one, x_val);
                let inv_one_minus_x = builder.ins().fdiv(one, one_minus_x);
                let second_term = builder.ins().fmul(beta_minus_1, inv_one_minus_x);
                let neg_second_term = builder.ins().fneg(second_term);

                let grad_xi = builder.ins().fadd(first_term, neg_second_term);
                let grad_xi_contrib = builder.ins().fmul(grad, grad_xi);
                accumulate_gradient_with_debug(node_grads, input_id, grad_xi_contrib, builder, graph);
            }
        }
        Expr::UniformBatchLogPdf => {
            // For Uniform(a, b) batch log PDF:
            // log p(x₁,...,xₙ | a, b) = -n * log(b - a) if all xᵢ ∈ [a, b], else -∞
            //
            // Gradients (when all points are in bounds):
            // ∂L/∂a = n/(b - a)
            // ∂L/∂b = -n/(b - a)
            // ∂L/∂xᵢ = 0 (constant w.r.t. data in the interior)

            // Get parameters
            let a = input_vals[inputs.len() - 2];
            let b = input_vals[inputs.len() - 1];

            // Count data points
            let n = (inputs.len() - 2) as f64;
            let n_val = builder.ins().f64const(n);

            // Compute gradient terms
            let b_minus_a = builder.ins().fsub(b, a);
            let one = builder.ins().f64const(1.0);
            let inv_b_minus_a = builder.ins().fdiv(one, b_minus_a);
            let n_over_b_minus_a = builder.ins().fmul(n_val, inv_b_minus_a);

            // Gradient w.r.t. a
            let grad_a_contrib = builder.ins().fmul(grad, n_over_b_minus_a);
            accumulate_gradient_with_debug(node_grads, inputs[inputs.len() - 2], grad_a_contrib, builder, graph);

            // Gradient w.r.t. b
            let neg_n_over_b_minus_a = builder.ins().fneg(n_over_b_minus_a);
            let grad_b_contrib = builder.ins().fmul(grad, neg_n_over_b_minus_a);
            accumulate_gradient_with_debug(node_grads, inputs[inputs.len() - 1], grad_b_contrib, builder, graph);

            // Gradient w.r.t. data points is zero (in the interior)
            // No need to accumulate anything for data points
        }

        // Marginalized discrete distributions
        Expr::BetaBinomialLogPmf => {
            // Beta-Binomial gradients: ∂log P / ∂α and ∂log P / ∂β
            // Using digamma functions for the derivatives
            if inputs.len() == 4 {
                let x = node_values[&inputs[0]];
                let alpha = node_values[&inputs[1]];
                let beta_param = node_values[&inputs[2]];
                let n = node_values[&inputs[3]];

                // Compute ∂log P / ∂α using digamma
                let x_plus_alpha = builder.ins().fadd(x, alpha);
                let alpha_plus_beta = builder.ins().fadd(alpha, beta_param);
                let n_minus_x = builder.ins().fsub(n, x);
                let n_plus_alpha_plus_beta = builder.ins().fadd(n, alpha_plus_beta);

                let digamma_x_plus_alpha = emit_digamma_approx(builder, x_plus_alpha);
                let digamma_alpha = emit_digamma_approx(builder, alpha);
                let digamma_n_plus_alpha_plus_beta = emit_digamma_approx(builder, n_plus_alpha_plus_beta);
                let digamma_alpha_plus_beta = emit_digamma_approx(builder, alpha_plus_beta);

                let grad_alpha = builder.ins().fsub(digamma_x_plus_alpha, digamma_alpha);
                let temp = builder
                    .ins()
                    .fsub(digamma_n_plus_alpha_plus_beta, digamma_alpha_plus_beta);
                let grad_alpha = builder.ins().fsub(grad_alpha, temp);
                let grad_alpha = builder.ins().fmul(grad, grad_alpha);

                // Compute ∂log P / ∂β using digamma
                let n_minus_x_plus_beta = builder.ins().fadd(n_minus_x, beta_param);
                let digamma_n_minus_x_plus_beta = emit_digamma_approx(builder, n_minus_x_plus_beta);
                let digamma_beta = emit_digamma_approx(builder, beta_param);

                let grad_beta = builder.ins().fsub(digamma_n_minus_x_plus_beta, digamma_beta);
                let grad_beta = builder.ins().fsub(grad_beta, temp); // reuse temp from above
                let grad_beta = builder.ins().fmul(grad, grad_beta);

                // Accumulate gradients (skip discrete variable x at inputs[0])
                accumulate_gradient_with_debug(node_grads, inputs[1], grad_alpha, builder, graph);
                accumulate_gradient_with_debug(node_grads, inputs[2], grad_beta, builder, graph);
                // Note: n (inputs[3]) is typically fixed, so no gradient needed
            }
        }

        Expr::GammaPoissonMarginalLogPmf => {
            // Gamma-Poisson (Negative Binomial) gradients
            if inputs.len() == 3 {
                let x = node_values[&inputs[0]];
                let alpha = node_values[&inputs[1]];
                let beta_param = node_values[&inputs[2]];

                let one = builder.ins().f64const(1.0);
                let one_plus_beta = builder.ins().fadd(one, beta_param);

                // Compute ∂log P / ∂α
                let x_plus_alpha = builder.ins().fadd(x, alpha);
                let digamma_x_plus_alpha = emit_digamma_approx(builder, x_plus_alpha);
                let digamma_alpha = emit_digamma_approx(builder, alpha);
                let log_beta = emit_log_approx(builder, beta_param);
                let log_one_plus_beta = emit_log_approx(builder, one_plus_beta);

                let grad_alpha = builder.ins().fsub(digamma_x_plus_alpha, digamma_alpha);
                let temp = builder.ins().fsub(log_beta, log_one_plus_beta);
                let grad_alpha = builder.ins().fadd(grad_alpha, temp);
                let grad_alpha = builder.ins().fmul(grad, grad_alpha);

                // Compute ∂log P / ∂β
                let alpha_over_beta = builder.ins().fdiv(alpha, beta_param);
                let x_plus_alpha_over_one_plus_beta = builder.ins().fdiv(x_plus_alpha, one_plus_beta);
                let grad_beta = builder.ins().fsub(alpha_over_beta, x_plus_alpha_over_one_plus_beta);
                let grad_beta = builder.ins().fmul(grad, grad_beta);

                // Accumulate gradients
                accumulate_gradient_with_debug(node_grads, inputs[1], grad_alpha, builder, graph);
                accumulate_gradient_with_debug(node_grads, inputs[2], grad_beta, builder, graph);
            }
        }

        Expr::BetaGeometricLogPmf => {
            // Beta-Geometric gradients
            if inputs.len() == 3 {
                let x = node_values[&inputs[0]];
                let alpha = node_values[&inputs[1]];
                let beta_param = node_values[&inputs[2]];

                let one = builder.ins().f64const(1.0);

                // Compute ∂log P / ∂α
                let x_plus_alpha_minus_1 = builder.ins().fadd(x, alpha);
                let x_plus_alpha_minus_1 = builder.ins().fsub(x_plus_alpha_minus_1, one);
                let beta_plus_1 = builder.ins().fadd(beta_param, one);
                let x_plus_alpha_plus_beta = builder.ins().fadd(x_plus_alpha_minus_1, beta_plus_1);
                let alpha_plus_beta = builder.ins().fadd(alpha, beta_param);

                let digamma_x_plus_alpha_minus_1 = emit_digamma_approx(builder, x_plus_alpha_minus_1);
                let digamma_x_plus_alpha_plus_beta = emit_digamma_approx(builder, x_plus_alpha_plus_beta);
                let digamma_alpha = emit_digamma_approx(builder, alpha);
                let digamma_alpha_plus_beta = emit_digamma_approx(builder, alpha_plus_beta);

                let grad_alpha = builder
                    .ins()
                    .fsub(digamma_x_plus_alpha_minus_1, digamma_x_plus_alpha_plus_beta);
                let temp = builder.ins().fsub(digamma_alpha, digamma_alpha_plus_beta);
                let grad_alpha = builder.ins().fsub(grad_alpha, temp);
                let grad_alpha = builder.ins().fmul(grad, grad_alpha);

                // Compute ∂log P / ∂β
                let digamma_beta_plus_1 = emit_digamma_approx(builder, beta_plus_1);
                let digamma_beta = emit_digamma_approx(builder, beta_param);

                let grad_beta = builder.ins().fsub(digamma_beta_plus_1, digamma_x_plus_alpha_plus_beta);
                let temp2 = builder.ins().fsub(digamma_beta, digamma_alpha_plus_beta);
                let grad_beta = builder.ins().fsub(grad_beta, temp2);
                let grad_beta = builder.ins().fmul(grad, grad_beta);

                // Accumulate gradients
                accumulate_gradient_with_debug(node_grads, inputs[1], grad_alpha, builder, graph);
                accumulate_gradient_with_debug(node_grads, inputs[2], grad_beta, builder, graph);
            }
        }

        Expr::BernoulliMarginalLogProb => {
            // Bernoulli marginal - typically integrated to a constant
            // No gradients to propagate for the marginalized variable
        }

        Expr::BinomialEnumerationMarginal => {
            // Binomial enumeration marginal - sums to 1, log is 0
            // No gradients to propagate for enumeration-based marginalization
        }

        Expr::StudentTMarginalLogPdf => {
            // Student-t gradients from InverseGamma-Normal marginalization
            // inputs: [x, alpha, mu, beta]
            if inputs.len() == 4 {
                let x = node_values[&inputs[0]];
                let alpha = node_values[&inputs[1]];
                let mu = node_values[&inputs[2]];
                let beta = node_values[&inputs[3]];

                let two = builder.ins().f64const(2.0);
                let one = builder.ins().f64const(1.0);
                let half = builder.ins().f64const(0.5);

                // Compute df = 2α and scale = √(β/α)
                let df = builder.ins().fmul(two, alpha);
                let beta_over_alpha = builder.ins().fdiv(beta, alpha);
                let scale = builder.ins().sqrt(beta_over_alpha);
                let scale_squared = builder.ins().fmul(scale, scale);

                // Compute z = (x - μ) / scale
                let x_minus_mu = builder.ins().fsub(x, mu);
                let z = builder.ins().fdiv(x_minus_mu, scale);
                let z_squared = builder.ins().fmul(z, z);

                // Common term: 1 + z²/df
                let z_squared_over_df = builder.ins().fdiv(z_squared, df);
                let one_plus_z_squared_over_df = builder.ins().fadd(one, z_squared_over_df);

                // ∂log p / ∂x = -(df+1) * (x-μ) / (scale² * df * (1 + z²/df))
                let df_plus_1 = builder.ins().fadd(df, one);
                let neg_df_plus_1 = builder.ins().fneg(df_plus_1);
                let scale_squared_df = builder.ins().fmul(scale_squared, df);
                let denominator = builder.ins().fmul(scale_squared_df, one_plus_z_squared_over_df);
                let grad_x = builder.ins().fdiv(x_minus_mu, denominator);
                let grad_x = builder.ins().fmul(neg_df_plus_1, grad_x);
                let _grad_x_final = builder.ins().fmul(grad, grad_x);

                // ∂log p / ∂μ = (df+1) * (x-μ) / (scale² * df * (1 + z²/df))
                let grad_mu = builder.ins().fdiv(x_minus_mu, denominator);
                let grad_mu = builder.ins().fmul(df_plus_1, grad_mu);
                let grad_mu = builder.ins().fmul(grad, grad_mu);

                // ∂log p / ∂α (complex - involves digamma functions)
                let df_plus_1_over_2 = builder.ins().fmul(df_plus_1, half);
                let df_over_2 = builder.ins().fmul(df, half);
                let digamma_df_plus_1_over_2 = emit_digamma_approx(builder, df_plus_1_over_2);
                let digamma_df_over_2 = emit_digamma_approx(builder, df_over_2);

                // Partial derivative contributions
                let digamma_diff = builder.ins().fsub(digamma_df_plus_1_over_2, digamma_df_over_2);
                let inv_df = builder.ins().fdiv(one, df);
                let log_one_plus = emit_log_approx(builder, one_plus_z_squared_over_df);

                // Additional terms for ∂log p / ∂α
                let term1 = digamma_diff;
                let term2 = builder.ins().fneg(inv_df);
                let term3 = builder.ins().fneg(log_one_plus);
                let df_plus_1_z_squared_over_df_squared = builder.ins().fmul(df_plus_1, z_squared_over_df);
                let df_plus_1_z_squared_over_df_squared = builder.ins().fdiv(df_plus_1_z_squared_over_df_squared, df);
                let term4 = builder
                    .ins()
                    .fdiv(df_plus_1_z_squared_over_df_squared, one_plus_z_squared_over_df);

                let grad_alpha = builder.ins().fadd(term1, term2);
                let grad_alpha = builder.ins().fadd(grad_alpha, term3);
                let grad_alpha = builder.ins().fadd(grad_alpha, term4);

                // Scale gradient by partial derivative of df and scale with respect to α
                let two_grad_alpha = builder.ins().fmul(two, grad_alpha); // df = 2α
                let scale_grad_alpha_factor = builder.ins().fdiv(beta, alpha);
                let scale_grad_alpha_factor = builder.ins().fdiv(scale_grad_alpha_factor, scale);
                let neg_half = builder.ins().fneg(half);
                let scale_grad_alpha_factor = builder.ins().fmul(neg_half, scale_grad_alpha_factor);
                let scale_grad_alpha_factor = builder.ins().fdiv(scale_grad_alpha_factor, alpha);

                let grad_alpha = builder.ins().fadd(two_grad_alpha, scale_grad_alpha_factor);
                let grad_alpha = builder.ins().fmul(grad, grad_alpha);

                // ∂log p / ∂β (affects scale)
                let inv_scale = builder.ins().fdiv(one, scale);
                let half_inv_beta = builder.ins().fdiv(half, beta);
                let grad_beta = builder.ins().fmul(inv_scale, half_inv_beta);

                // Additional contribution from the (1 + z²/df) term
                let df_plus_1_z_squared = builder.ins().fmul(df_plus_1, z_squared);
                let contribution = builder.ins().fdiv(df_plus_1_z_squared, one_plus_z_squared_over_df);
                let contribution = builder.ins().fdiv(contribution, scale_squared);
                let inv_beta = builder.ins().fdiv(one, beta);
                let contribution = builder.ins().fmul(contribution, inv_beta);

                let grad_beta = builder.ins().fsub(grad_beta, contribution);
                let grad_beta = builder.ins().fmul(grad, grad_beta);

                // Accumulate gradients (skip observation x at inputs[0])
                accumulate_gradient_with_debug(node_grads, inputs[1], grad_alpha, builder, graph);
                accumulate_gradient_with_debug(node_grads, inputs[2], grad_mu, builder, graph);
                accumulate_gradient_with_debug(node_grads, inputs[3], grad_beta, builder, graph);
            }
        }

        // Catch-all for unhandled expression types
        Expr::Constant(_) | Expr::Parameter { .. } | Expr::RandomVariable { .. } => {
            // Constants, parameters, and random variables don't contribute gradients
            // during backpropagation (they're leaf nodes or handled separately)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::api::context::record_program_to_graph;
    use crate::api::distributions::normal;
    use crate::{CompilerConfig, GradientComputer, GradientContext};
    use aleator_core::{ContextError, Program};

    /// Simple Gaussian model for debugging
    #[derive(Clone)]
    struct DebugGaussianModel {
        prior_mean: f64,
        prior_std: f64,
        obs_std: f64,
        observation: f64,
    }

    impl Program<GradientContext> for DebugGaussianModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            let mu = ctx.sample("mu", &normal(self.prior_mean, self.prior_std))?;
            ctx.observe("obs", &normal(mu, self.obs_std), self.observation)?;
            Ok(())
        }
    }

    #[test]
    fn debug_reverse_mode_graph_structure() {
        let model = DebugGaussianModel {
            prior_mean: 0.0,
            prior_std: 1.0,
            obs_std: 1.0,
            observation: 2.0,
        };

        // For development debugging: record and optimize the graph to understand the structure
        let unoptimized_graph = record_program_to_graph(&model).expect("Failed to record graph");
        let optimizer = crate::compilation::optimization::graph_optimizer::GraphOptimizer::new();
        let _optimized_graph = optimizer.optimize(unoptimized_graph);

        // Test at mu=0 where the issue occurs
        let params = vec![0.0f64];

        // Forward mode
        let forward_computer = GradientComputer::new(&model, 1, CompilerConfig::forward())
            .expect("Failed to create forward mode computer");
        let forward_result = forward_computer
            .compute(&params)
            .expect("Failed to compute forward gradient");

        // Reverse mode
        let reverse_computer = GradientComputer::new(&model, 1, CompilerConfig::default())
            .expect("Failed to create reverse mode computer");
        let reverse_result = reverse_computer
            .compute(&params)
            .expect("Failed to compute reverse gradient");

        // Expected analytical gradient at mu=0:
        // d/dmu log P(mu, obs) = -(mu - prior_mean)/prior_std^2 + (obs - mu)/obs_std^2
        // = -(0 - 0)/1 + (2 - 0)/1 = 0 + 2 = 2
        let expected_grad = 2.0;
        assert!((forward_result.gradients[0] - expected_grad).abs() < 1e-8);
        assert!((reverse_result.gradients[0] - expected_grad).abs() < 1e-8);
        assert!((forward_result.gradients[0] - reverse_result.gradients[0]).abs() < 1e-6);
    }
}
