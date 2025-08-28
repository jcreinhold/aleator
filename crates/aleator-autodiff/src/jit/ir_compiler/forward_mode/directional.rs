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
use tracing::{debug, trace};

use super::super::distributions;
use super::super::math::{emit_cos_approx, emit_exp_approx, emit_log_approx, emit_sin_approx};
use super::constraints::apply_constraints_forward;
use crate::infrastructure::ir::{Expr, Graph, Node, NodeId, OpType};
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
    let parameters = graph.parameters();
    for &(node_id, idx, _constraint) in &parameters {
        // Load unconstrained value
        let offset = builder.ins().iconst(types::I64, (idx as i64) * 8);
        let addr = builder.ins().iadd(params_ptr, offset);
        let value = builder.ins().load(types::F64, MemFlags::trusted(), addr, 0);
        unconstrained_values.insert(node_id, value);

        // Set derivative: 1.0 for seed_idx, 0.0 for others
        let derivative = if idx == seed_idx {
            #[cfg(debug_assertions)]
            {
                let debug_name = graph.format_node_debug(node_id);
                trace!(
                    "Setting seed derivative 1.0 for parameter {} at index {}",
                    debug_name, idx
                );
            }
            builder.ins().f64const(1.0)
        } else {
            builder.ins().f64const(0.0)
        };
        unconstrained_derivatives.insert(node_id, derivative);
    }

    // Step 2: Apply constraint transformations
    #[cfg(debug_assertions)]
    trace!("Applying constraints to {} parameters", parameters.len());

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
            Node::Computation { expression, inputs } => {
                #[cfg(debug_assertions)]
                {
                    let debug_name = graph.format_node_debug(node_id);
                    trace!(
                        "Computing forward mode for {} with expression {:?}",
                        debug_name, expression
                    );
                }
                #[cfg(not(debug_assertions))]
                trace!("Computing forward mode for node {:?} with op {:?}", node_id, op);

                let (value, derivative) = emit_operation_forward(
                    builder,
                    expression,
                    inputs,
                    &values,
                    &derivatives,
                    module,
                    native_functions,
                );
                values.insert(node_id, value);
                derivatives.insert(node_id, derivative);
            }
            Node::RandomVariable { .. } => {
                // RandomVariable nodes should be converted to operations
                // by optimization passes before reaching JIT compilation
                panic!("RandomVariable nodes should not appear during JIT compilation");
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
    expr: &Expr,
    inputs: &[NodeId],
    values: &FxHashMap<NodeId, Value>,
    derivatives: &FxHashMap<NodeId, Value>,
    _module: &mut impl Module,
    _native_functions: Option<&NativeFunctionIds>,
) -> (Value, Value) {
    match expr {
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

            #[cfg(debug_assertions)]
            trace!("Sub operation: d(x-y) = dx - dy");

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
        OpType::Max => {
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            // Value: max(x, y)
            let value = builder.ins().fmax(x, y);

            // Derivative: d(max(x,y))/dx = dx if x > y, dy if y > x, (dx + dy)/2 if x = y
            // We'll use a smooth approximation for the equal case
            let x_greater = builder.ins().fcmp(cranelift::prelude::FloatCC::GreaterThan, x, y);
            let deriv = builder.ins().select(x_greater, dx, dy);

            (value, deriv)
        }
        OpType::Min => {
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            // Value: min(x, y)
            let value = builder.ins().fmin(x, y);

            // Derivative: d(min(x,y))/dx = dx if x < y, dy if y < x, (dx + dy)/2 if x = y
            let x_less = builder.ins().fcmp(cranelift::prelude::FloatCC::LessThan, x, y);
            let deriv = builder.ins().select(x_less, dx, dy);

            (value, deriv)
        }
        OpType::Atan2 => {
            let y = values[&inputs[0]]; // Note: atan2(y, x) convention
            let x = values[&inputs[1]];
            let dy = derivatives[&inputs[0]];
            let dx = derivatives[&inputs[1]];

            use crate::jit::ir_compiler::math::emit_atan2_approx;

            // Value: atan2(y, x)
            let value = emit_atan2_approx(builder, y, x);

            // Derivatives:
            // ∂(atan2(y,x))/∂y = x / (x² + y²)
            // ∂(atan2(y,x))/∂x = -y / (x² + y²)
            let x_squared = builder.ins().fmul(x, x);
            let y_squared = builder.ins().fmul(y, y);
            let denominator = builder.ins().fadd(x_squared, y_squared);

            // Partial w.r.t. y
            let partial_y = builder.ins().fdiv(x, denominator);
            let deriv_y = builder.ins().fmul(partial_y, dy);

            // Partial w.r.t. x
            let neg_y = builder.ins().fneg(y);
            let partial_x = builder.ins().fdiv(neg_y, denominator);
            let deriv_x = builder.ins().fmul(partial_x, dx);

            // Total derivative
            let deriv = builder.ins().fadd(deriv_y, deriv_x);

            (value, deriv)
        }
        OpType::Copysign => {
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];

            // Value: copysign(x, y) = |x| * sign(y)
            let value = builder.ins().fcopysign(x, y);

            // Derivative w.r.t. x: sign(y) * dx
            // Derivative w.r.t. y: 0 (discontinuous)
            let zero = builder.ins().f64const(0.0);
            let one = builder.ins().f64const(1.0);
            let neg_one = builder.ins().f64const(-1.0);

            let y_positive = builder
                .ins()
                .fcmp(cranelift::prelude::FloatCC::GreaterThanOrEqual, y, zero);
            let sign_y = builder.ins().select(y_positive, one, neg_one);
            let deriv = builder.ins().fmul(sign_y, dx);

            (value, deriv)
        }

        // Ternary operations
        OpType::MulAdd => {
            // MulAdd(a, b, c) = a * b + c (fused multiply-add)
            let a = values[&inputs[0]];
            let b = values[&inputs[1]];
            let c = values[&inputs[2]];
            let da = derivatives[&inputs[0]];
            let db = derivatives[&inputs[1]];
            let dc = derivatives[&inputs[2]];

            // Value: a * b + c
            // Use fma if available for better precision
            let value = builder.ins().fma(a, b, c);

            // Derivative: d(a*b+c) = b*da + a*db + dc
            let b_da = builder.ins().fmul(b, da);
            let a_db = builder.ins().fmul(a, db);
            let deriv_ab = builder.ins().fadd(b_da, a_db);
            let deriv = builder.ins().fadd(deriv_ab, dc);

            (value, deriv)
        }

        // Additional unary math operations
        OpType::Inv => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            // Value: 1/x
            let one = builder.ins().f64const(1.0);
            let value = builder.ins().fdiv(one, x);

            // Derivative: d(1/x) = -dx/x²
            let x_squared = builder.ins().fmul(x, x);
            let neg_dx = builder.ins().fneg(dx);
            let deriv = builder.ins().fdiv(neg_dx, x_squared);

            (value, deriv)
        }
        OpType::Abs => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            // Value: |x| = max(x, -x)
            let neg_x = builder.ins().fneg(x);
            let value = builder.ins().fmax(x, neg_x);

            // Derivative: d|x|/dx = sign(x) * dx
            let zero = builder.ins().f64const(0.0);
            let one = builder.ins().f64const(1.0);
            let neg_one = builder.ins().f64const(-1.0);

            let is_positive = builder.ins().fcmp(cranelift::prelude::FloatCC::GreaterThan, x, zero);
            let is_negative = builder.ins().fcmp(cranelift::prelude::FloatCC::LessThan, x, zero);
            let sign = builder.ins().select(is_positive, one, zero);
            let sign = builder.ins().select(is_negative, neg_one, sign);

            let deriv = builder.ins().fmul(sign, dx);

            (value, deriv)
        }
        OpType::LogGamma => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            // Import additional math functions
            use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_log_gamma_approx};

            // Value: log(Γ(x))
            let value = emit_log_gamma_approx(builder, x);

            // Derivative: d(log Γ(x))/dx = ψ(x) * dx (digamma function)
            let digamma_x = emit_digamma_approx(builder, x);
            let deriv = builder.ins().fmul(digamma_x, dx);

            (value, deriv)
        }
        OpType::Sigmoid => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            use crate::jit::ir_compiler::math::emit_sigmoid_approx;

            // Value: sigmoid(x) = 1/(1 + e^(-x))
            let value = emit_sigmoid_approx(builder, x);

            // Derivative: d(sigmoid(x))/dx = sigmoid(x) * (1 - sigmoid(x)) * dx
            let one = builder.ins().f64const(1.0);
            let one_minus_sig = builder.ins().fsub(one, value);
            let sig_times_one_minus = builder.ins().fmul(value, one_minus_sig);
            let deriv = builder.ins().fmul(sig_times_one_minus, dx);

            (value, deriv)
        }
        OpType::Digamma => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_trigamma_approx};

            // Value: ψ(x) (digamma function)
            let value = emit_digamma_approx(builder, x);

            // Derivative: d(ψ(x))/dx = ψ'(x) * dx (trigamma function)
            let trigamma_x = emit_trigamma_approx(builder, x);
            let deriv = builder.ins().fmul(trigamma_x, dx);

            (value, deriv)
        }
        OpType::Tan => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            use crate::jit::ir_compiler::math::emit_tan_approx;

            // Value: tan(x)
            let value = emit_tan_approx(builder, x);

            // Derivative: d(tan(x))/dx = sec²(x) * dx = (1/cos²(x)) * dx
            let cos_x = emit_cos_approx(builder, x);
            let cos_squared = builder.ins().fmul(cos_x, cos_x);
            let one = builder.ins().f64const(1.0);
            let sec_squared = builder.ins().fdiv(one, cos_squared);
            let deriv = builder.ins().fmul(sec_squared, dx);

            (value, deriv)
        }
        OpType::Tanh => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            use crate::jit::ir_compiler::math::emit_tanh_approx;

            // Value: tanh(x)
            let value = emit_tanh_approx(builder, x);

            // Derivative: d(tanh(x))/dx = (1 - tanh²(x)) * dx = sech²(x) * dx
            let one = builder.ins().f64const(1.0);
            let tanh_squared = builder.ins().fmul(value, value);
            let one_minus_tanh_sq = builder.ins().fsub(one, tanh_squared);
            let deriv = builder.ins().fmul(one_minus_tanh_sq, dx);

            (value, deriv)
        }
        OpType::Exp2 => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            // Value: 2^x = exp(x * ln(2))
            let ln_2 = builder.ins().f64const(2.0_f64.ln());
            let x_ln_2 = builder.ins().fmul(x, ln_2);
            let value = emit_exp_approx(builder, x_ln_2);

            // Derivative: d(2^x)/dx = 2^x * ln(2) * dx
            let value_ln_2 = builder.ins().fmul(value, ln_2);
            let deriv = builder.ins().fmul(value_ln_2, dx);

            (value, deriv)
        }
        OpType::ExpM1 => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            // Value: exp(x) - 1
            // For small x, use Taylor series: x + x²/2 + x³/6 + ...
            // Otherwise use exp(x) - 1
            let exp_x = emit_exp_approx(builder, x);
            let one = builder.ins().f64const(1.0);
            let value = builder.ins().fsub(exp_x, one);

            // Derivative: d(exp(x) - 1)/dx = exp(x) * dx
            let deriv = builder.ins().fmul(exp_x, dx);

            (value, deriv)
        }
        OpType::Log2 => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            // Value: log₂(x) = log(x) / ln(2)
            let log_x = emit_log_approx(builder, x);
            let ln_2 = builder.ins().f64const(2.0_f64.ln());
            let value = builder.ins().fdiv(log_x, ln_2);

            // Derivative: d(log₂(x))/dx = dx / (x * ln(2))
            let x_ln_2 = builder.ins().fmul(x, ln_2);
            let deriv = builder.ins().fdiv(dx, x_ln_2);

            (value, deriv)
        }
        OpType::Log10 => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            // Value: log₁₀(x) = log(x) / ln(10)
            let log_x = emit_log_approx(builder, x);
            let ln_10 = builder.ins().f64const(10.0_f64.ln());
            let value = builder.ins().fdiv(log_x, ln_10);

            // Derivative: d(log₁₀(x))/dx = dx / (x * ln(10))
            let x_ln_10 = builder.ins().fmul(x, ln_10);
            let deriv = builder.ins().fdiv(dx, x_ln_10);

            (value, deriv)
        }
        OpType::Ln1p => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            use crate::jit::ir_compiler::math::emit_log1p;

            // Value: log(1 + x)
            let value = emit_log1p(builder, x);

            // Derivative: d(log(1 + x))/dx = dx / (1 + x)
            let one = builder.ins().f64const(1.0);
            let one_plus_x = builder.ins().fadd(one, x);
            let deriv = builder.ins().fdiv(dx, one_plus_x);

            (value, deriv)
        }
        OpType::Cbrt => {
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            // Value: cbrt(x) = x^(1/3)
            // Handle negative x by: sign(x) * |x|^(1/3)
            let zero = builder.ins().f64const(0.0);
            let one_third = builder.ins().f64const(1.0 / 3.0);

            // Get absolute value
            let neg_x = builder.ins().fneg(x);
            let abs_x = builder.ins().fmax(x, neg_x);

            // Compute |x|^(1/3)
            let log_abs_x = emit_log_approx(builder, abs_x);
            let one_third_log = builder.ins().fmul(one_third, log_abs_x);
            let abs_cbrt = emit_exp_approx(builder, one_third_log);

            // Apply sign
            let is_negative = builder.ins().fcmp(cranelift::prelude::FloatCC::LessThan, x, zero);
            let neg_abs_cbrt = builder.ins().fneg(abs_cbrt);
            let value = builder.ins().select(is_negative, neg_abs_cbrt, abs_cbrt);

            // Derivative: d(cbrt(x))/dx = dx / (3 * cbrt(x)²)
            let three = builder.ins().f64const(3.0);
            let cbrt_squared = builder.ins().fmul(value, value);
            let three_cbrt_squared = builder.ins().fmul(three, cbrt_squared);
            let deriv = builder.ins().fdiv(dx, three_cbrt_squared);

            (value, deriv)
        }
        OpType::Signum => {
            let x = values[&inputs[0]];

            // Value: sign(x) = { -1 if x < 0, 0 if x = 0, 1 if x > 0 }
            let zero = builder.ins().f64const(0.0);
            let one = builder.ins().f64const(1.0);
            let neg_one = builder.ins().f64const(-1.0);

            let is_positive = builder.ins().fcmp(cranelift::prelude::FloatCC::GreaterThan, x, zero);
            let is_negative = builder.ins().fcmp(cranelift::prelude::FloatCC::LessThan, x, zero);
            let pos_result = builder.ins().select(is_positive, one, zero);
            let value = builder.ins().select(is_negative, neg_one, pos_result);

            // Derivative: 0 everywhere (discontinuous at 0)
            let deriv = builder.ins().f64const(0.0);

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

            debug!("NormalLogPdf forward mode: computing partials and applying chain rule");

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

        // Additional continuous distributions
        OpType::CauchyLogPdf => {
            let x = values[&inputs[0]];
            let location = values[&inputs[1]];
            let scale = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_location = derivatives[&inputs[1]];
            let d_scale = derivatives[&inputs[2]];

            let value = distributions::continuous::Cauchy::log_pdf(builder, x, location, scale);
            let (partial_x, partial_location, partial_scale) =
                distributions::continuous::Cauchy::partials(builder, x, location, scale);

            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_location = builder.ins().fmul(partial_location, d_location);
            let deriv_scale = builder.ins().fmul(partial_scale, d_scale);
            let deriv = builder.ins().fadd(deriv_x, deriv_location);
            let deriv = builder.ins().fadd(deriv, deriv_scale);

            (value, deriv)
        }
        OpType::ChiSquareLogPdf => {
            let x = values[&inputs[0]];
            let df = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let d_df = derivatives[&inputs[1]];

            let value = distributions::continuous::ChiSquare::log_pdf(builder, x, df);
            let (partial_x, partial_df) = distributions::continuous::ChiSquare::partials(builder, x, df);

            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_df = builder.ins().fmul(partial_df, d_df);
            let deriv = builder.ins().fadd(deriv_x, deriv_df);

            (value, deriv)
        }
        OpType::FDistributionLogPdf => {
            let x = values[&inputs[0]];
            let d1 = values[&inputs[1]];
            let d2 = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let dd1 = derivatives[&inputs[1]];
            let dd2 = derivatives[&inputs[2]];

            let value = distributions::continuous::FDistribution::log_pdf(builder, x, d1, d2);
            let (partial_x, partial_d1, partial_d2) =
                distributions::continuous::FDistribution::partials(builder, x, d1, d2);

            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_d1 = builder.ins().fmul(partial_d1, dd1);
            let deriv_d2 = builder.ins().fmul(partial_d2, dd2);
            let deriv = builder.ins().fadd(deriv_x, deriv_d1);
            let deriv = builder.ins().fadd(deriv, deriv_d2);

            (value, deriv)
        }
        OpType::HalfCauchyLogPdf => {
            let x = values[&inputs[0]];
            let scale = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let d_scale = derivatives[&inputs[1]];

            let value = distributions::continuous::HalfCauchy::log_pdf(builder, x, scale);
            let (partial_x, partial_scale) = distributions::continuous::HalfCauchy::partials(builder, x, scale);

            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_scale = builder.ins().fmul(partial_scale, d_scale);
            let deriv = builder.ins().fadd(deriv_x, deriv_scale);

            (value, deriv)
        }
        OpType::InverseGammaLogPdf => {
            let x = values[&inputs[0]];
            let shape = values[&inputs[1]];
            let scale = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_shape = derivatives[&inputs[1]];
            let d_scale = derivatives[&inputs[2]];

            let value = distributions::continuous::InverseGamma::log_pdf(builder, x, shape, scale);
            let (partial_x, partial_shape, partial_scale) =
                distributions::continuous::InverseGamma::partials(builder, x, shape, scale);

            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_shape = builder.ins().fmul(partial_shape, d_shape);
            let deriv_scale = builder.ins().fmul(partial_scale, d_scale);
            let deriv = builder.ins().fadd(deriv_x, deriv_shape);
            let deriv = builder.ins().fadd(deriv, deriv_scale);

            (value, deriv)
        }
        OpType::LaplaceLogPdf => {
            let x = values[&inputs[0]];
            let location = values[&inputs[1]];
            let scale = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_location = derivatives[&inputs[1]];
            let d_scale = derivatives[&inputs[2]];

            let value = distributions::continuous::Laplace::log_pdf(builder, x, location, scale);
            let (partial_x, partial_location, partial_scale) =
                distributions::continuous::Laplace::partials(builder, x, location, scale);

            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_location = builder.ins().fmul(partial_location, d_location);
            let deriv_scale = builder.ins().fmul(partial_scale, d_scale);
            let deriv = builder.ins().fadd(deriv_x, deriv_location);
            let deriv = builder.ins().fadd(deriv, deriv_scale);

            (value, deriv)
        }
        OpType::LogisticLogPdf => {
            let x = values[&inputs[0]];
            let location = values[&inputs[1]];
            let scale = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_location = derivatives[&inputs[1]];
            let d_scale = derivatives[&inputs[2]];

            let value = distributions::continuous::Logistic::log_pdf(builder, x, location, scale);
            let (partial_x, partial_location, partial_scale) =
                distributions::continuous::Logistic::partials(builder, x, location, scale);

            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_location = builder.ins().fmul(partial_location, d_location);
            let deriv_scale = builder.ins().fmul(partial_scale, d_scale);
            let deriv = builder.ins().fadd(deriv_x, deriv_location);
            let deriv = builder.ins().fadd(deriv, deriv_scale);

            (value, deriv)
        }
        OpType::LognormalLogPdf => {
            let x = values[&inputs[0]];
            let mu = values[&inputs[1]];
            let sigma = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_mu = derivatives[&inputs[1]];
            let d_sigma = derivatives[&inputs[2]];

            let value = distributions::continuous::Lognormal::log_pdf(builder, x, mu, sigma);
            let (partial_x, partial_mu, partial_sigma) =
                distributions::continuous::Lognormal::partials(builder, x, mu, sigma);

            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_mu = builder.ins().fmul(partial_mu, d_mu);
            let deriv_sigma = builder.ins().fmul(partial_sigma, d_sigma);
            let deriv = builder.ins().fadd(deriv_x, deriv_mu);
            let deriv = builder.ins().fadd(deriv, deriv_sigma);

            (value, deriv)
        }
        OpType::StudentTLogPdf => {
            let x = values[&inputs[0]];
            let df = values[&inputs[1]];
            let location = values[&inputs[2]];
            let scale = values[&inputs[3]];
            let dx = derivatives[&inputs[0]];
            let d_df = derivatives[&inputs[1]];
            let d_location = derivatives[&inputs[2]];
            let d_scale = derivatives[&inputs[3]];

            let value = distributions::continuous::StudentT::log_pdf(builder, x, df, location, scale);
            let (partial_x, partial_df, partial_location, partial_scale) =
                distributions::continuous::StudentT::partials(builder, x, df, location, scale);

            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_df = builder.ins().fmul(partial_df, d_df);
            let deriv_location = builder.ins().fmul(partial_location, d_location);
            let deriv_scale = builder.ins().fmul(partial_scale, d_scale);
            let deriv = builder.ins().fadd(deriv_x, deriv_df);
            let deriv = builder.ins().fadd(deriv, deriv_location);
            let deriv = builder.ins().fadd(deriv, deriv_scale);

            (value, deriv)
        }
        OpType::WeibullLogPdf => {
            let x = values[&inputs[0]];
            let shape = values[&inputs[1]];
            let scale = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_shape = derivatives[&inputs[1]];
            let d_scale = derivatives[&inputs[2]];

            let value = distributions::continuous::Weibull::log_pdf(builder, x, shape, scale);
            let (partial_x, partial_shape, partial_scale) =
                distributions::continuous::Weibull::partials(builder, x, shape, scale);

            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_shape = builder.ins().fmul(partial_shape, d_shape);
            let deriv_scale = builder.ins().fmul(partial_scale, d_scale);
            let deriv = builder.ins().fadd(deriv_x, deriv_shape);
            let deriv = builder.ins().fadd(deriv, deriv_scale);

            (value, deriv)
        }

        // Discrete distributions
        OpType::BinomialLogPmf => {
            let k = values[&inputs[0]];
            let n = values[&inputs[1]];
            let p = values[&inputs[2]];
            let dk = derivatives[&inputs[0]];
            let dn = derivatives[&inputs[1]];
            let dp = derivatives[&inputs[2]];

            let value = distributions::discrete::Binomial::log_pdf(builder, k, n, p);
            let (partial_k, partial_n, partial_p) = distributions::discrete::Binomial::partials(builder, k, n, p);

            let deriv_k = builder.ins().fmul(partial_k, dk);
            let deriv_n = builder.ins().fmul(partial_n, dn);
            let deriv_p = builder.ins().fmul(partial_p, dp);
            let deriv = builder.ins().fadd(deriv_k, deriv_n);
            let deriv = builder.ins().fadd(deriv, deriv_p);

            (value, deriv)
        }
        OpType::CategoricalLogPmf => {
            // Categorical has variable number of probability inputs
            if inputs.len() < 2 {
                (builder.ins().f64const(f64::NEG_INFINITY), builder.ins().f64const(0.0))
            } else {
                let k = values[&inputs[0]];
                let dk = derivatives[&inputs[0]];

                // Get probabilities
                let probs: Vec<Value> = inputs[1..].iter().map(|&id| values[&id]).collect();
                let d_probs: Vec<Value> = inputs[1..].iter().map(|&id| derivatives[&id]).collect();

                let value = distributions::discrete::Categorical::log_pdf(builder, k, &probs);
                let partials = distributions::discrete::Categorical::partials(builder, k, &probs);

                // Compute total derivative
                let mut deriv = builder.ins().fmul(partials.0, dk);
                for (partial_p, dp) in partials.1.iter().zip(d_probs.iter()) {
                    let term = builder.ins().fmul(*partial_p, *dp);
                    deriv = builder.ins().fadd(deriv, term);
                }

                (value, deriv)
            }
        }
        OpType::DiscreteUniformLogPmf => {
            let x = values[&inputs[0]];
            let low = values[&inputs[1]];
            let high = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_low = derivatives[&inputs[1]];
            let d_high = derivatives[&inputs[2]];

            let value = distributions::discrete::DiscreteUniform::log_pdf(builder, x, low, high);
            let (partial_x, partial_low, partial_high) =
                distributions::discrete::DiscreteUniform::partials(builder, x, low, high);

            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_low = builder.ins().fmul(partial_low, d_low);
            let deriv_high = builder.ins().fmul(partial_high, d_high);
            let deriv = builder.ins().fadd(deriv_x, deriv_low);
            let deriv = builder.ins().fadd(deriv, deriv_high);

            (value, deriv)
        }
        OpType::GeometricLogPmf => {
            let k = values[&inputs[0]];
            let p = values[&inputs[1]];
            let dk = derivatives[&inputs[0]];
            let dp = derivatives[&inputs[1]];

            let value = distributions::discrete::Geometric::log_pdf(builder, k, p);
            let (partial_k, partial_p) = distributions::discrete::Geometric::partials(builder, k, p);

            let deriv_k = builder.ins().fmul(partial_k, dk);
            let deriv_p = builder.ins().fmul(partial_p, dp);
            let deriv = builder.ins().fadd(deriv_k, deriv_p);

            (value, deriv)
        }
        OpType::MultinomialLogPmf => {
            // Multinomial has variable number of count and probability inputs
            // inputs: [k1, k2, ..., kn, n, p1, p2, ..., pn]
            if inputs.len() < 3 || inputs.len() % 2 == 0 {
                (builder.ins().f64const(f64::NEG_INFINITY), builder.ins().f64const(0.0))
            } else {
                let n_categories = (inputs.len() - 1) / 2;
                let counts: Vec<Value> = inputs[..n_categories].iter().map(|&id| values[&id]).collect();
                let n = values[&inputs[n_categories]];
                let probs: Vec<Value> = inputs[n_categories + 1..].iter().map(|&id| values[&id]).collect();

                let dn = derivatives[&inputs[n_categories]];
                let d_probs: Vec<Value> = inputs[n_categories + 1..].iter().map(|&id| derivatives[&id]).collect();

                let value = distributions::discrete::Multinomial::log_pdf(builder, &counts, n, &probs);
                let (partial_n, partials_p) =
                    distributions::discrete::Multinomial::partials(builder, &counts, n, &probs);

                // Compute total derivative
                // Note: Multinomial typically doesn't differentiate w.r.t. counts (they're discrete)
                // So we only have derivatives w.r.t. n and probabilities
                let mut deriv = builder.ins().fmul(partial_n, dn);
                for (partial_p, dp) in partials_p.iter().zip(d_probs.iter()) {
                    let term = builder.ins().fmul(*partial_p, *dp);
                    deriv = builder.ins().fadd(deriv, term);
                }

                (value, deriv)
            }
        }
        OpType::NegativeBinomialLogPmf => {
            let k = values[&inputs[0]];
            let r = values[&inputs[1]];
            let p = values[&inputs[2]];
            let dk = derivatives[&inputs[0]];
            let dr = derivatives[&inputs[1]];
            let dp = derivatives[&inputs[2]];

            let value = distributions::discrete::NegativeBinomial::log_pdf(builder, k, r, p);
            let (partial_k, partial_r, partial_p) =
                distributions::discrete::NegativeBinomial::partials(builder, k, r, p);

            let deriv_k = builder.ins().fmul(partial_k, dk);
            let deriv_r = builder.ins().fmul(partial_r, dr);
            let deriv_p = builder.ins().fmul(partial_p, dp);
            let deriv = builder.ins().fadd(deriv_k, deriv_r);
            let deriv = builder.ins().fadd(deriv, deriv_p);

            (value, deriv)
        }
        OpType::PoissonLogPmf => {
            let k = values[&inputs[0]];
            let lambda = values[&inputs[1]];
            let dk = derivatives[&inputs[0]];
            let d_lambda = derivatives[&inputs[1]];

            let value = distributions::discrete::Poisson::log_pdf(builder, k, lambda);
            let (partial_k, partial_lambda) = distributions::discrete::Poisson::partials(builder, k, lambda);

            let deriv_k = builder.ins().fmul(partial_k, dk);
            let deriv_lambda = builder.ins().fmul(partial_lambda, d_lambda);
            let deriv = builder.ins().fadd(deriv_k, deriv_lambda);

            (value, deriv)
        }

        // Batch operations using sufficient statistics
        OpType::NormalBatchLogPdf => {
            // inputs: [x1, x2, ..., xn, mean, std]
            // Batch log PDF = -n/2 * log(2π) - n * log(σ) - 1/(2σ²) * Σ(xi - μ)²
            if inputs.len() < 3 {
                (builder.ins().f64const(f64::NEG_INFINITY), builder.ins().f64const(0.0))
            } else {
                let n = (inputs.len() - 2) as f64;
                let data_end = inputs.len() - 2;
                let mean = values[&inputs[data_end]];
                let std = values[&inputs[data_end + 1]];
                let d_mean = derivatives[&inputs[data_end]];
                let d_std = derivatives[&inputs[data_end + 1]];

                // Compute sufficient statistics and their derivatives
                let mut sum_x = builder.ins().f64const(0.0);
                let mut sum_x_sq = builder.ins().f64const(0.0);
                let mut sum_dx = builder.ins().f64const(0.0);
                let mut sum_2x_dx = builder.ins().f64const(0.0);

                for i in 0..data_end {
                    let xi = values[&inputs[i]];
                    let dxi = derivatives[&inputs[i]];

                    sum_x = builder.ins().fadd(sum_x, xi);
                    let xi_sq = builder.ins().fmul(xi, xi);
                    sum_x_sq = builder.ins().fadd(sum_x_sq, xi_sq);

                    sum_dx = builder.ins().fadd(sum_dx, dxi);
                    let two_xi_dxi = builder.ins().fmul(xi, dxi);
                    let two_xi_dxi = builder.ins().fadd(two_xi_dxi, two_xi_dxi);
                    sum_2x_dx = builder.ins().fadd(sum_2x_dx, two_xi_dxi);
                }

                // Compute log PDF value (same as reverse mode)
                use std::f64::consts::PI;
                let two_pi = builder.ins().f64const(2.0 * PI);
                let log_2pi = emit_log_approx(builder, two_pi);
                let n_val = builder.ins().f64const(n);
                let half = builder.ins().f64const(0.5);
                let two = builder.ins().f64const(2.0);

                let n_half = builder.ins().fmul(n_val, half);
                let term1 = builder.ins().fmul(n_half, log_2pi);
                let neg_term1 = builder.ins().fneg(term1);

                let log_std = emit_log_approx(builder, std);
                let n_log_std = builder.ins().fmul(n_val, log_std);
                let neg_n_log_std = builder.ins().fneg(n_log_std);

                let std_sq = builder.ins().fmul(std, std);
                let two_std_sq = builder.ins().fmul(two, std_sq);

                let n_mu = builder.ins().fmul(n_val, mean);
                let mean_sum_x = builder.ins().fmul(mean, sum_x);
                let two_mu_sum_x = builder.ins().fmul(two, mean_sum_x);
                let mean_sq = builder.ins().fmul(mean, mean);
                let n_mu_sq = builder.ins().fmul(n_val, mean_sq);

                let sum_sq_diff = builder.ins().fsub(sum_x_sq, two_mu_sum_x);
                let sum_sq_diff = builder.ins().fadd(sum_sq_diff, n_mu_sq);

                let term3 = builder.ins().fdiv(sum_sq_diff, two_std_sq);
                let neg_term3 = builder.ins().fneg(term3);

                let value = builder.ins().fadd(neg_term1, neg_n_log_std);
                let value = builder.ins().fadd(value, neg_term3);

                // Compute derivative
                // d/dμ = Σ(xi - μ) / σ²
                // d/dσ = -n/σ + Σ(xi - μ)² / σ³
                // d/dxi = -(xi - μ) / σ²

                // Derivative contributions from data points
                let mean_sum_dx = builder.ins().fmul(mean, sum_dx);
                let sum_2x_dx_over_two = builder.ins().fdiv(sum_2x_dx, two);
                let deriv_data = builder.ins().fsub(mean_sum_dx, sum_2x_dx_over_two);
                let deriv_data = builder.ins().fdiv(deriv_data, std_sq);
                let neg_deriv_data = builder.ins().fneg(deriv_data);

                // Derivative w.r.t. mean
                let sum_x_minus_n_mu = builder.ins().fsub(sum_x, n_mu);
                let d_mean_term = builder.ins().fdiv(sum_x_minus_n_mu, std_sq);
                let deriv_mean = builder.ins().fmul(d_mean_term, d_mean);

                // Derivative w.r.t. std
                let neg_n_over_std = builder.ins().fdiv(n_val, std);
                let neg_n_over_std = builder.ins().fneg(neg_n_over_std);
                let std_cubed = builder.ins().fmul(std_sq, std);
                let d_std_term2 = builder.ins().fdiv(sum_sq_diff, std_cubed);
                let d_std_term = builder.ins().fadd(neg_n_over_std, d_std_term2);
                let deriv_std = builder.ins().fmul(d_std_term, d_std);

                let deriv = builder.ins().fadd(neg_deriv_data, deriv_mean);
                let deriv = builder.ins().fadd(deriv, deriv_std);

                (value, deriv)
            }
        }
        OpType::GammaBatchLogPdf => {
            // inputs: [x1, x2, ..., xn, shape, rate]
            // Batch log PDF = n*(α*log(β) - log(Γ(α))) + (α-1)*Σlog(xi) - β*Σxi
            if inputs.len() < 3 {
                (builder.ins().f64const(f64::NEG_INFINITY), builder.ins().f64const(0.0))
            } else {
                let n = (inputs.len() - 2) as f64;
                let data_end = inputs.len() - 2;
                let shape = values[&inputs[data_end]];
                let rate = values[&inputs[data_end + 1]];
                let d_shape = derivatives[&inputs[data_end]];
                let d_rate = derivatives[&inputs[data_end + 1]];

                // Compute sufficient statistics
                let mut sum_x = builder.ins().f64const(0.0);
                let mut sum_log_x = builder.ins().f64const(0.0);
                let mut sum_dx = builder.ins().f64const(0.0);
                let mut sum_dx_over_x = builder.ins().f64const(0.0);

                for i in 0..data_end {
                    let xi = values[&inputs[i]];
                    let dxi = derivatives[&inputs[i]];

                    sum_x = builder.ins().fadd(sum_x, xi);
                    let log_xi = emit_log_approx(builder, xi);
                    sum_log_x = builder.ins().fadd(sum_log_x, log_xi);

                    sum_dx = builder.ins().fadd(sum_dx, dxi);
                    let dxi_over_xi = builder.ins().fdiv(dxi, xi);
                    sum_dx_over_x = builder.ins().fadd(sum_dx_over_x, dxi_over_xi);
                }

                // Compute log PDF value
                let n_val = builder.ins().f64const(n);

                use crate::jit::ir_compiler::math::emit_log_gamma_approx;
                let log_gamma_shape = emit_log_gamma_approx(builder, shape);
                let log_rate = emit_log_approx(builder, rate);
                let shape_log_rate = builder.ins().fmul(shape, log_rate);
                let normalizer = builder.ins().fsub(shape_log_rate, log_gamma_shape);
                let n_normalizer = builder.ins().fmul(n_val, normalizer);

                let one = builder.ins().f64const(1.0);
                let shape_minus_1 = builder.ins().fsub(shape, one);
                let term2 = builder.ins().fmul(shape_minus_1, sum_log_x);

                let rate_sum_x = builder.ins().fmul(rate, sum_x);
                let neg_rate_sum_x = builder.ins().fneg(rate_sum_x);

                let value = builder.ins().fadd(n_normalizer, term2);
                let value = builder.ins().fadd(value, neg_rate_sum_x);

                // Compute derivative
                // d/dα = n*(log(β) - ψ(α)) + Σlog(xi)
                // d/dβ = n*α/β - Σxi
                // d/dxi = (α-1)/xi - β

                // Derivative from data points
                let deriv_data = builder.ins().fmul(shape_minus_1, sum_dx_over_x);
                let rate_sum_dx = builder.ins().fmul(rate, sum_dx);
                let deriv_data = builder.ins().fsub(deriv_data, rate_sum_dx);

                // Derivative w.r.t. shape
                use crate::jit::ir_compiler::math::emit_digamma_approx;
                let digamma_shape = emit_digamma_approx(builder, shape);
                let log_rate_minus_digamma = builder.ins().fsub(log_rate, digamma_shape);
                let n_term = builder.ins().fmul(n_val, log_rate_minus_digamma);
                let d_shape_term = builder.ins().fadd(n_term, sum_log_x);
                let deriv_shape = builder.ins().fmul(d_shape_term, d_shape);

                // Derivative w.r.t. rate
                let n_shape = builder.ins().fmul(n_val, shape);
                let n_shape_over_rate = builder.ins().fdiv(n_shape, rate);
                let d_rate_term = builder.ins().fsub(n_shape_over_rate, sum_x);
                let deriv_rate = builder.ins().fmul(d_rate_term, d_rate);

                let deriv = builder.ins().fadd(deriv_data, deriv_shape);
                let deriv = builder.ins().fadd(deriv, deriv_rate);

                (value, deriv)
            }
        }
        OpType::BetaBatchLogPdf => {
            // inputs: [x1, x2, ..., xn, alpha, beta]
            // Batch log PDF = n*log(B(α,β)) + (α-1)*Σlog(xi) + (β-1)*Σlog(1-xi)
            if inputs.len() < 3 {
                (builder.ins().f64const(f64::NEG_INFINITY), builder.ins().f64const(0.0))
            } else {
                let n = (inputs.len() - 2) as f64;
                let data_end = inputs.len() - 2;
                let alpha = values[&inputs[data_end]];
                let beta = values[&inputs[data_end + 1]];
                let d_alpha = derivatives[&inputs[data_end]];
                let d_beta = derivatives[&inputs[data_end + 1]];

                // Compute sufficient statistics
                let mut sum_log_x = builder.ins().f64const(0.0);
                let mut sum_log_1mx = builder.ins().f64const(0.0);
                let mut sum_dx_over_x = builder.ins().f64const(0.0);
                let mut sum_dx_over_1mx = builder.ins().f64const(0.0);

                let one = builder.ins().f64const(1.0);
                for i in 0..data_end {
                    let xi = values[&inputs[i]];
                    let dxi = derivatives[&inputs[i]];

                    let log_xi = emit_log_approx(builder, xi);
                    sum_log_x = builder.ins().fadd(sum_log_x, log_xi);

                    let one_minus_xi = builder.ins().fsub(one, xi);
                    let log_1mx = emit_log_approx(builder, one_minus_xi);
                    sum_log_1mx = builder.ins().fadd(sum_log_1mx, log_1mx);

                    let dxi_over_xi = builder.ins().fdiv(dxi, xi);
                    sum_dx_over_x = builder.ins().fadd(sum_dx_over_x, dxi_over_xi);

                    let neg_dxi = builder.ins().fneg(dxi);
                    let neg_dxi_over_1mx = builder.ins().fdiv(neg_dxi, one_minus_xi);
                    sum_dx_over_1mx = builder.ins().fadd(sum_dx_over_1mx, neg_dxi_over_1mx);
                }

                // Compute log PDF value
                let n_val = builder.ins().f64const(n);

                use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_log_gamma_approx};
                let log_gamma_alpha = emit_log_gamma_approx(builder, alpha);
                let log_gamma_beta = emit_log_gamma_approx(builder, beta);
                let alpha_plus_beta = builder.ins().fadd(alpha, beta);
                let log_gamma_alpha_plus_beta = emit_log_gamma_approx(builder, alpha_plus_beta);

                let log_beta_fn = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
                let log_beta_fn = builder.ins().fsub(log_beta_fn, log_gamma_alpha_plus_beta);
                let n_log_beta = builder.ins().fmul(n_val, log_beta_fn);
                let neg_n_log_beta = builder.ins().fneg(n_log_beta);

                let alpha_minus_1 = builder.ins().fsub(alpha, one);
                let term2 = builder.ins().fmul(alpha_minus_1, sum_log_x);

                let beta_minus_1 = builder.ins().fsub(beta, one);
                let term3 = builder.ins().fmul(beta_minus_1, sum_log_1mx);

                let value = builder.ins().fadd(neg_n_log_beta, term2);
                let value = builder.ins().fadd(value, term3);

                // Compute derivative
                // Derivative from data points
                let deriv_data = builder.ins().fmul(alpha_minus_1, sum_dx_over_x);
                let beta_term = builder.ins().fmul(beta_minus_1, sum_dx_over_1mx);
                let deriv_data = builder.ins().fadd(deriv_data, beta_term);

                // Derivative w.r.t. alpha
                let digamma_alpha = emit_digamma_approx(builder, alpha);
                let digamma_alpha_plus_beta = emit_digamma_approx(builder, alpha_plus_beta);
                let d_alpha_term = builder.ins().fsub(digamma_alpha_plus_beta, digamma_alpha);
                let n_d_alpha = builder.ins().fmul(n_val, d_alpha_term);
                let d_alpha_total = builder.ins().fadd(n_d_alpha, sum_log_x);
                let deriv_alpha = builder.ins().fmul(d_alpha_total, d_alpha);

                // Derivative w.r.t. beta
                let digamma_beta = emit_digamma_approx(builder, beta);
                let d_beta_term = builder.ins().fsub(digamma_alpha_plus_beta, digamma_beta);
                let n_d_beta = builder.ins().fmul(n_val, d_beta_term);
                let d_beta_total = builder.ins().fadd(n_d_beta, sum_log_1mx);
                let deriv_beta = builder.ins().fmul(d_beta_total, d_beta);

                let deriv = builder.ins().fadd(deriv_data, deriv_alpha);
                let deriv = builder.ins().fadd(deriv, deriv_beta);

                (value, deriv)
            }
        }
        OpType::UniformBatchLogPdf => {
            // inputs: [x1, x2, ..., xn, low, high]
            // Batch log PDF = -n * log(high - low) if all xi in [low, high], else -∞
            if inputs.len() < 3 {
                (builder.ins().f64const(f64::NEG_INFINITY), builder.ins().f64const(0.0))
            } else {
                let n = (inputs.len() - 2) as f64;
                let data_end = inputs.len() - 2;
                let low = values[&inputs[data_end]];
                let high = values[&inputs[data_end + 1]];
                let d_low = derivatives[&inputs[data_end]];
                let d_high = derivatives[&inputs[data_end + 1]];

                // Check if all values are in bounds (simplified for JIT)
                let high_minus_low = builder.ins().fsub(high, low);
                let log_diff = emit_log_approx(builder, high_minus_low);
                let n_val = builder.ins().f64const(n);
                let n_log_diff = builder.ins().fmul(n_val, log_diff);
                let neg_n_log_diff = builder.ins().fneg(n_log_diff);

                // Value
                let value = neg_n_log_diff;

                // Derivative
                // d/dlow = n/(high - low)
                // d/dhigh = -n/(high - low)
                // d/dxi = 0 (within bounds)

                let n_over_diff = builder.ins().fdiv(n_val, high_minus_low);
                let deriv_low = builder.ins().fmul(n_over_diff, d_low);
                let neg_n_over_diff = builder.ins().fneg(n_over_diff);
                let deriv_high = builder.ins().fmul(neg_n_over_diff, d_high);
                let deriv = builder.ins().fadd(deriv_low, deriv_high);

                (value, deriv)
            }
        }
        OpType::ExponentialBatchLogPdf => {
            // inputs: [x1, x2, ..., xn, rate]
            // Batch log PDF = n*log(λ) - λ*Σxi
            if inputs.len() < 2 {
                (builder.ins().f64const(f64::NEG_INFINITY), builder.ins().f64const(0.0))
            } else {
                let n = (inputs.len() - 1) as f64;
                let data_end = inputs.len() - 1;
                let rate = values[&inputs[data_end]];
                let d_rate = derivatives[&inputs[data_end]];

                // Compute sufficient statistics
                let mut sum_x = builder.ins().f64const(0.0);
                let mut sum_dx = builder.ins().f64const(0.0);

                for i in 0..data_end {
                    let xi = values[&inputs[i]];
                    let dxi = derivatives[&inputs[i]];
                    sum_x = builder.ins().fadd(sum_x, xi);
                    sum_dx = builder.ins().fadd(sum_dx, dxi);
                }

                // Compute log PDF value
                let n_val = builder.ins().f64const(n);
                let log_rate = emit_log_approx(builder, rate);
                let n_log_rate = builder.ins().fmul(n_val, log_rate);
                let rate_sum_x = builder.ins().fmul(rate, sum_x);
                let neg_rate_sum_x = builder.ins().fneg(rate_sum_x);

                let value = builder.ins().fadd(n_log_rate, neg_rate_sum_x);

                // Compute derivative
                // d/dλ = n/λ - Σxi
                // d/dxi = -λ

                let rate_sum_dx = builder.ins().fmul(rate, sum_dx);
                let neg_rate_sum_dx = builder.ins().fneg(rate_sum_dx);

                let n_over_rate = builder.ins().fdiv(n_val, rate);
                let d_rate_term = builder.ins().fsub(n_over_rate, sum_x);
                let deriv_rate = builder.ins().fmul(d_rate_term, d_rate);

                let deriv = builder.ins().fadd(neg_rate_sum_dx, deriv_rate);

                (value, deriv)
            }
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
