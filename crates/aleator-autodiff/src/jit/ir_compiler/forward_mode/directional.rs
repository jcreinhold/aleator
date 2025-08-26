//! Directional derivative computation for forward-mode AD.
//!
//! This module computes a single directional derivative for a given seed vector.
//! Each call computes ∂`f/∂x_i` for one parameter `x_i`.
//!
//! # Design Rationale
//!
//! We separated directional computation from full gradient to:
//! 1. Make the algorithm clearer and more testable
//! 2. Enable future optimizations (e.g., parallel seed computation)
//! 3. Clearly show the constraint handling at each step

use cranelift::prelude::*;
use cranelift_module::Module;
use fxhash::FxHashMap;

use super::super::distributions;
use super::super::math::{emit_cos_approx, emit_exp_approx, emit_log_approx, emit_sin_approx};
use super::constraints::apply_constraints_forward;
use crate::infrastructure::ir::{Graph, Node, NodeId, OpType};
use crate::jit::native_bridge::NativeFunctionIds;

/// Compute a single directional derivative for the given seed.
///
/// This function:
/// 1. Loads unconstrained parameters
/// 2. Sets up the seed vector (1 for `seed_idx`, 0 for others)
/// 3. Applies constraint transformations
/// 4. Propagates derivatives forward through the graph
/// 5. Returns the log probability and its derivative
pub fn compute_directional_derivative(
    builder: &mut FunctionBuilder,
    graph: &Graph,
    params_ptr: Value,
    seed_idx: usize,
    ordered_nodes: &[NodeId],
    module: &mut impl Module,
    native_functions: Option<&NativeFunctionIds>,
) -> (Value, Value) {
    let mut unconstrained_values = FxHashMap::default();
    let mut unconstrained_derivatives = FxHashMap::default();

    // Step 1: Load unconstrained parameters and set up seed vector
    let parameters = graph.parameters().collect::<Vec<_>>();
    for &(node_id, idx, _constraint) in &parameters {
        // Load unconstrained value
        let offset = builder.ins().iconst(types::I64, (idx as i64) * 8);
        let addr = builder.ins().iadd(params_ptr, offset);
        let value = builder.ins().load(types::F64, MemFlags::trusted(), addr, 0);
        unconstrained_values.insert(node_id, value);

        // Set derivative: 1.0 for seed_idx, 0.0 for others
        let derivative = if idx == seed_idx {
            builder.ins().f64const(1.0)
        } else {
            builder.ins().f64const(0.0)
        };
        unconstrained_derivatives.insert(node_id, derivative);
    }

    // Step 2: Apply constraint transformations
    let (mut values, mut derivatives, log_jacobian, log_jacobian_derivative) =
        apply_constraints_forward(builder, &parameters, &unconstrained_values, &unconstrained_derivatives);

    // Step 3: Process nodes in topological order
    for &node_id in ordered_nodes {
        match graph.get_node(node_id).unwrap() {
            Node::Parameter { .. } => {
                // Already handled above
            }
            Node::Constant(val) => {
                values.insert(node_id, builder.ins().f64const(*val));
                derivatives.insert(node_id, builder.ins().f64const(0.0));
            }
            Node::Operation { op, inputs } => {
                let (value, derivative) =
                    emit_operation_forward(builder, op, inputs, &values, &derivatives, module, native_functions);
                values.insert(node_id, value);
                derivatives.insert(node_id, derivative);
            }
        }
    }

    // Step 4: Compute final output and its derivative
    let (mut log_prob, output_derivative) = match &graph.pattern {
        crate::infrastructure::ir::ComputationPattern::DirectOutput { output_node } => {
            let value = values
                .get(output_node)
                .copied()
                .unwrap_or_else(|| builder.ins().f64const(0.0));
            let deriv = derivatives
                .get(output_node)
                .copied()
                .unwrap_or_else(|| builder.ins().f64const(0.0));
            (value, deriv)
        }
        crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            let mut total_value = builder.ins().f64const(0.0);
            let mut total_deriv = builder.ins().f64const(0.0);

            for &term_id in log_pdf_terms {
                if let Some(&term_value) = values.get(&term_id) {
                    total_value = builder.ins().fadd(total_value, term_value);
                }
                if let Some(&term_deriv) = derivatives.get(&term_id) {
                    total_deriv = builder.ins().fadd(total_deriv, term_deriv);
                }
            }

            (total_value, total_deriv)
        }
    };

    // Step 5: Add log Jacobian to log probability
    log_prob = builder.ins().fadd(log_prob, log_jacobian);

    // Step 6: Add derivative of log Jacobian to output derivative
    // The total derivative is: d(log_prob)/du = d(output)/du + d(log_jacobian)/du
    let total_derivative = builder.ins().fadd(output_derivative, log_jacobian_derivative);

    (log_prob, total_derivative)
}

/// Emit code for a single operation in forward mode.
fn emit_operation_forward(
    builder: &mut FunctionBuilder,
    op: &OpType,
    inputs: &[NodeId],
    values: &FxHashMap<NodeId, Value>,
    derivatives: &FxHashMap<NodeId, Value>,
    _module: &mut impl Module,
    _native_functions: Option<&NativeFunctionIds>,
) -> (Value, Value) {
    match op {
        OpType::Add => {
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            (builder.ins().fadd(x, y), builder.ins().fadd(dx, dy))
        }
        OpType::Sub => {
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            (builder.ins().fsub(x, y), builder.ins().fsub(dx, dy))
        }
        OpType::Mul => {
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            let value = builder.ins().fmul(x, y);
            // d(xy) = x*dy + y*dx
            let term1 = builder.ins().fmul(x, dy);
            let term2 = builder.ins().fmul(y, dx);
            let deriv = builder.ins().fadd(term1, term2);

            (value, deriv)
        }
        OpType::Div => {
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            let value = builder.ins().fdiv(x, y);
            // d(x/y) = (dx*y - x*dy) / y²
            let dx_y = builder.ins().fmul(dx, y);
            let x_dy = builder.ins().fmul(x, dy);
            let numerator = builder.ins().fsub(dx_y, x_dy);
            let y_squared = builder.ins().fmul(y, y);
            let deriv = builder.ins().fdiv(numerator, y_squared);

            (value, deriv)
        }
        OpType::Neg => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            (builder.ins().fneg(x), builder.ins().fneg(dx))
        }
        OpType::Exp => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = emit_exp_approx(builder, x);
            // d(e^x) = e^x * dx
            let deriv = builder.ins().fmul(value, dx);

            (value, deriv)
        }
        OpType::Log => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = emit_log_approx(builder, x);
            // d(ln(x)) = dx/x
            let deriv = builder.ins().fdiv(dx, x);

            (value, deriv)
        }
        OpType::Sqrt => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = builder.ins().sqrt(x);
            // d(√x) = dx / (2√x)
            let two = builder.ins().f64const(2.0);
            let two_sqrt_x = builder.ins().fmul(two, value);
            let deriv = builder.ins().fdiv(dx, two_sqrt_x);

            (value, deriv)
        }
        OpType::Sin => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = emit_sin_approx(builder, x);
            // d(sin(x)) = cos(x) * dx
            let cos_x = emit_cos_approx(builder, x);
            let deriv = builder.ins().fmul(cos_x, dx);

            (value, deriv)
        }
        OpType::Cos => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = emit_cos_approx(builder, x);
            // d(cos(x)) = -sin(x) * dx
            let sin_x = emit_sin_approx(builder, x);
            let neg_sin_x = builder.ins().fneg(sin_x);
            let deriv = builder.ins().fmul(neg_sin_x, dx);

            (value, deriv)
        }
        OpType::Pow => {
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            // x^y = exp(y * ln(x))
            let log_x = emit_log_approx(builder, x);
            let y_log_x = builder.ins().fmul(y, log_x);
            let value = emit_exp_approx(builder, y_log_x);

            // d(x^y) = x^y * (y*dx/x + dy*ln(x))
            let y_dx = builder.ins().fmul(y, dx);
            let y_dx_over_x = builder.ins().fdiv(y_dx, x);
            let dy_log_x = builder.ins().fmul(dy, log_x);
            let sum = builder.ins().fadd(y_dx_over_x, dy_log_x);
            let deriv = builder.ins().fmul(value, sum);

            (value, deriv)
        }

        // Distribution operations
        OpType::NormalLogPdf => {
            let x = values[&inputs[0]];
            let mean = values[&inputs[1]];
            let std = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_mean = derivatives[&inputs[1]];
            let d_std = derivatives[&inputs[2]];

            let value = distributions::continuous::Normal::log_pdf(builder, x, mean, std);
            let (partial_x, partial_mean, partial_std) =
                distributions::continuous::Normal::partials(builder, x, mean, std);

            // Total derivative via chain rule
            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_mean = builder.ins().fmul(partial_mean, d_mean);
            let deriv_std = builder.ins().fmul(partial_std, d_std);
            let deriv = builder.ins().fadd(deriv_x, deriv_mean);
            let deriv = builder.ins().fadd(deriv, deriv_std);

            (value, deriv)
        }
        OpType::ExponentialLogPdf => {
            let x = values[&inputs[0]];
            let rate = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let d_rate = derivatives[&inputs[1]];

            let value = distributions::continuous::Exponential::log_pdf(builder, x, rate);
            let (partial_x, partial_rate) = distributions::continuous::Exponential::partials(builder, x, rate);

            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_rate = builder.ins().fmul(partial_rate, d_rate);
            let deriv = builder.ins().fadd(deriv_x, deriv_rate);

            (value, deriv)
        }
        OpType::GammaLogPdf => {
            let x = values[&inputs[0]];
            let shape = values[&inputs[1]];
            let rate = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_shape = derivatives[&inputs[1]];
            let d_rate = derivatives[&inputs[2]];

            let value = distributions::continuous::Gamma::log_pdf(builder, x, shape, rate);
            let (partial_x, partial_shape, partial_rate) =
                distributions::continuous::Gamma::partials(builder, x, shape, rate);

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_shape = builder.ins().fmul(partial_shape, d_shape);
            let deriv = builder.ins().fadd(deriv, term_shape);
            let term_rate = builder.ins().fmul(partial_rate, d_rate);
            let deriv = builder.ins().fadd(deriv, term_rate);

            (value, deriv)
        }
        OpType::BetaLogPdf => {
            let x = values[&inputs[0]];
            let alpha = values[&inputs[1]];
            let beta = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_alpha = derivatives[&inputs[1]];
            let d_beta = derivatives[&inputs[2]];

            let value = distributions::continuous::Beta::log_pdf(builder, x, alpha, beta);
            let (partial_x, partial_alpha, partial_beta) =
                distributions::continuous::Beta::partials(builder, x, alpha, beta);

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_alpha = builder.ins().fmul(partial_alpha, d_alpha);
            let deriv = builder.ins().fadd(deriv, term_alpha);
            let term_beta = builder.ins().fmul(partial_beta, d_beta);
            let deriv = builder.ins().fadd(deriv, term_beta);

            (value, deriv)
        }
        OpType::UniformLogPdf => {
            let x = values[&inputs[0]];
            let low = values[&inputs[1]];
            let high = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_low = derivatives[&inputs[1]];
            let d_high = derivatives[&inputs[2]];

            let value = distributions::continuous::Uniform::log_pdf(builder, x, low, high);
            let (partial_x, partial_low, partial_high) =
                distributions::continuous::Uniform::partials(builder, x, low, high);

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_low = builder.ins().fmul(partial_low, d_low);
            let deriv = builder.ins().fadd(deriv, term_low);
            let term_high = builder.ins().fmul(partial_high, d_high);
            let deriv = builder.ins().fadd(deriv, term_high);

            (value, deriv)
        }
        OpType::BernoulliLogPmf => {
            let x = values[&inputs[0]];
            let p = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let d_p = derivatives[&inputs[1]];

            let value = distributions::discrete::Bernoulli::log_pdf(builder, x, p);
            let (partial_x, partial_p) = distributions::discrete::Bernoulli::partials(builder, x, p);

            // Total derivative via chain rule
            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_p = builder.ins().fmul(partial_p, d_p);
            let deriv = builder.ins().fadd(deriv_x, deriv_p);

            (value, deriv)
        }

        // For other operations, we could add them as needed
        _ => {
            // Default: return value without derivative
            let value = if inputs.is_empty() {
                builder.ins().f64const(0.0)
            } else {
                values
                    .get(&inputs[0])
                    .copied()
                    .unwrap_or_else(|| builder.ins().f64const(0.0))
            };
            (value, builder.ins().f64const(0.0))
        }
    }
}
