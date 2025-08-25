//! Forward-mode automatic differentiation code generation.
//!
//! This module generates Cranelift IR that computes both values and directional
//! derivatives simultaneously, propagating derivatives forward through the computation.
//!
//! ## Algorithm
//!
//! For each operation f(x), we compute:
//! - The value: y = f(x)
//! - The derivative: dy = f'(x) * dx
//!
//! This is more efficient than reverse mode when we have few inputs and many outputs,
//! as we can compute the full Jacobian matrix with `n_inputs` forward passes.

use cranelift::prelude::*;
use cranelift_module::Module;
use fxhash::FxHashMap;

use super::distributions;
use super::math::{
    emit_cos_approx, emit_exp_approx, emit_log_approx, emit_log_gamma_approx, emit_log1p, emit_sin_approx,
};
use crate::jit::native_bridge::NativeFunctionIds;
// StackSlotPool removed - Cranelift manages its own stack slots
use crate::infrastructure::ir::{Graph, Node, NodeId, OpType};

/// Emit forward-mode code for a computation graph.
///
/// This generates code that computes both the function value and its
/// directional derivative with respect to a single input parameter.
///
/// # Parameters
/// - `builder`: Cranelift function builder
/// - `graph`: Computation graph to compile
/// - `params_ptr`: Pointer to parameter array
/// - `grad_ptr`: Pointer to gradient output array
/// - `seed_idx`: Index of parameter to compute derivative for
/// - `module`: JIT module for function declarations
/// - `native_functions`: Optional native math functions
///
/// # Returns
/// The computed log probability value
pub fn emit_forward_mode(
    builder: &mut FunctionBuilder,
    graph: &Graph,
    params_ptr: Value,
    grad_ptr: Value,
    seed_idx: usize,
    module: &mut impl Module,
    native_functions: Option<&NativeFunctionIds>,
) -> Value {
    // Maps from NodeId to (value, derivative) pairs
    let mut values = FxHashMap::default();
    let mut derivatives = FxHashMap::default();

    // Initialize parameters with seed vector
    for (node_id, idx, _constraint) in graph.parameters() {
        // Load parameter value
        let offset = builder.ins().iconst(types::I64, (idx as i64) * 8);
        let addr = builder.ins().iadd(params_ptr, offset);
        let value = builder.ins().load(types::F64, MemFlags::trusted(), addr, 0);
        values.insert(node_id, value);

        // Set derivative: 1.0 for seed_idx, 0.0 for others
        let derivative = if idx == seed_idx {
            builder.ins().f64const(1.0)
        } else {
            builder.ins().f64const(0.0)
        };
        derivatives.insert(node_id, derivative);
    }

    // Process nodes in topological order
    let ordered_nodes = graph.topological_order().expect("Graph should not have cycles");

    for &node_id in &ordered_nodes {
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
                    emit_forward_operation(builder, op, inputs, &values, &derivatives, module, native_functions);
                values.insert(node_id, value);
                derivatives.insert(node_id, derivative);
            }
        }
    }

    // Store gradients for all parameters
    // In forward mode with seeding, derivatives[param_i] contains dOutput/dParam_i
    // when seed_idx matches param_i, and 0 otherwise
    for (node_id, idx, _constraint) in graph.parameters() {
        if let Some(&deriv) = derivatives.get(&node_id) {
            let offset = builder.ins().iconst(types::I64, (idx as i64) * 8);
            let addr = builder.ins().iadd(grad_ptr, offset);
            builder.ins().store(MemFlags::trusted(), deriv, addr, 0);
        }
    }

    // Return the function value based on computation pattern
    match &graph.pattern {
        crate::infrastructure::ir::ComputationPattern::DirectOutput { output_node } => {
            // Return the output value
            values
                .get(output_node)
                .copied()
                .unwrap_or_else(|| builder.ins().f64const(0.0))
        }
        crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            // Accumulate log probability from all PDF terms
            let mut log_prob = builder.ins().f64const(0.0);
            for &term_id in log_pdf_terms {
                if let Some(&term_value) = values.get(&term_id) {
                    log_prob = builder.ins().fadd(log_prob, term_value);
                }
            }
            log_prob
        }
    }
}

/// Emit code for a single operation in forward mode.
///
/// Computes both the value and its derivative according to the chain rule.
fn emit_forward_operation(
    builder: &mut FunctionBuilder,
    op: &OpType,
    inputs: &[NodeId],
    values: &FxHashMap<NodeId, Value>,
    derivatives: &FxHashMap<NodeId, Value>,
    module: &mut impl Module,
    native_functions: Option<&NativeFunctionIds>,
) -> (Value, Value) {
    match op {
        OpType::Add => {
            // f(x, y) = x + y
            // df = dx + dy
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            let value = builder.ins().fadd(x, y);
            let deriv = builder.ins().fadd(dx, dy);
            (value, deriv)
        }
        OpType::Sub => {
            // f(x, y) = x - y
            // df = dx - dy
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            let value = builder.ins().fsub(x, y);
            let deriv = builder.ins().fsub(dx, dy);
            (value, deriv)
        }
        OpType::Mul => {
            // f(x, y) = x * y
            // df = x * dy + y * dx
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            let value = builder.ins().fmul(x, y);
            let term1 = builder.ins().fmul(x, dy);
            let term2 = builder.ins().fmul(y, dx);
            let deriv = builder.ins().fadd(term1, term2);
            (value, deriv)
        }
        OpType::Div => {
            // f(x, y) = x / y
            // df = (dx * y - x * dy) / (y * y)
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            let value = builder.ins().fdiv(x, y);

            let dx_y = builder.ins().fmul(dx, y);
            let x_dy = builder.ins().fmul(x, dy);
            let numerator = builder.ins().fsub(dx_y, x_dy);
            let y_squared = builder.ins().fmul(y, y);
            let deriv = builder.ins().fdiv(numerator, y_squared);
            (value, deriv)
        }
        OpType::Neg => {
            // f(x) = -x
            // df = -dx
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = builder.ins().fneg(x);
            let deriv = builder.ins().fneg(dx);
            (value, deriv)
        }
        OpType::Exp => {
            // f(x) = exp(x)
            // df = exp(x) * dx
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = emit_exp_with_native(builder, x, module, native_functions);
            let deriv = builder.ins().fmul(value, dx);
            (value, deriv)
        }
        OpType::Log => {
            // f(x) = log(x)
            // df = dx / x
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = emit_log_with_native(builder, x, module, native_functions);
            let deriv = builder.ins().fdiv(dx, x);
            (value, deriv)
        }
        OpType::Sqrt => {
            // f(x) = sqrt(x)
            // df = dx / (2 * sqrt(x))
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = builder.ins().sqrt(x);
            let two = builder.ins().f64const(2.0);
            let two_sqrt_x = builder.ins().fmul(two, value);
            let deriv = builder.ins().fdiv(dx, two_sqrt_x);
            (value, deriv)
        }
        OpType::Sin => {
            // f(x) = sin(x)
            // df = cos(x) * dx
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = emit_sin_with_native(builder, x, module, native_functions);
            let cos_x = emit_cos_with_native(builder, x, module, native_functions);
            let deriv = builder.ins().fmul(cos_x, dx);
            (value, deriv)
        }
        OpType::Cos => {
            // f(x) = cos(x)
            // df = -sin(x) * dx
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = emit_cos_with_native(builder, x, module, native_functions);
            let sin_x = emit_sin_with_native(builder, x, module, native_functions);
            let neg_sin_x = builder.ins().fneg(sin_x);
            let deriv = builder.ins().fmul(neg_sin_x, dx);
            (value, deriv)
        }
        OpType::Pow => {
            // f(x, y) = x^y
            // df = x^y * (y * dx/x + dy * log(x))
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            let value = emit_pow_with_native(builder, x, y, module, native_functions);
            let log_x = emit_log_with_native(builder, x, module, native_functions);

            let y_dx = builder.ins().fmul(y, dx);
            let y_dx_over_x = builder.ins().fdiv(y_dx, x);
            let dy_log_x = builder.ins().fmul(dy, log_x);
            let sum = builder.ins().fadd(y_dx_over_x, dy_log_x);
            let deriv = builder.ins().fmul(value, sum);
            (value, deriv)
        }
        OpType::Abs => {
            // f(x) = |x|
            // df = sign(x) * dx
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = builder.ins().fabs(x);

            // sign(x) = x / |x| for x != 0
            let sign = builder.ins().fdiv(x, value);
            let deriv = builder.ins().fmul(sign, dx);
            (value, deriv)
        }
        OpType::Min => {
            // f(x, y) = min(x, y)
            // df = dx if x < y, dy if y < x, undefined at x = y (we use dx)
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            let value = builder.ins().fmin(x, y);

            // Select derivative based on which input is smaller
            let x_is_min = builder.ins().fcmp(FloatCC::LessThan, x, y);
            let deriv = builder.ins().select(x_is_min, dx, dy);
            (value, deriv)
        }
        OpType::Max => {
            // f(x, y) = max(x, y)
            // df = dx if x > y, dy if y > x, undefined at x = y (we use dx)
            let x = values[&inputs[0]];
            let y = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let dy = derivatives[&inputs[1]];

            let value = builder.ins().fmax(x, y);

            // Select derivative based on which input is larger
            let x_is_max = builder.ins().fcmp(FloatCC::GreaterThan, x, y);
            let deriv = builder.ins().select(x_is_max, dx, dy);
            (value, deriv)
        }
        OpType::Tanh => {
            // f(x) = tanh(x)
            // df = (1 - tanh²(x)) * dx = sech²(x) * dx
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            // Compute tanh(x) using (e^x - e^(-x))/(e^x + e^(-x))
            let exp_x = emit_exp_approx(builder, x);
            let neg_x = builder.ins().fneg(x);
            let exp_neg_x = emit_exp_approx(builder, neg_x);
            let numerator = builder.ins().fsub(exp_x, exp_neg_x);
            let denominator = builder.ins().fadd(exp_x, exp_neg_x);
            let value = builder.ins().fdiv(numerator, denominator);

            // Compute derivative: (1 - tanh²(x))
            let tanh_squared = builder.ins().fmul(value, value);
            let one = builder.ins().f64const(1.0);
            let one_minus_tanh_sq = builder.ins().fsub(one, tanh_squared);
            let deriv = builder.ins().fmul(one_minus_tanh_sq, dx);
            (value, deriv)
        }
        OpType::Tan => {
            // f(x) = tan(x)
            // df = sec²(x) * dx = (1 + tan²(x)) * dx
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let sin_x = emit_sin_approx(builder, x);
            let cos_x = emit_cos_approx(builder, x);
            let value = builder.ins().fdiv(sin_x, cos_x); // tan(x) = sin(x)/cos(x)

            // Compute derivative: sec²(x) = 1 + tan²(x)
            let tan_squared = builder.ins().fmul(value, value);
            let one = builder.ins().f64const(1.0);
            let sec_squared = builder.ins().fadd(one, tan_squared);
            let deriv = builder.ins().fmul(sec_squared, dx);
            (value, deriv)
        }
        OpType::Exp2 => {
            // f(x) = 2^x = exp(x * ln(2))
            // df = 2^x * ln(2) * dx
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let ln2 = builder.ins().f64const(std::f64::consts::LN_2);
            let x_ln2 = builder.ins().fmul(x, ln2);
            let value = emit_exp_approx(builder, x_ln2);

            let deriv = builder.ins().fmul(value, ln2);
            let deriv = builder.ins().fmul(deriv, dx);
            (value, deriv)
        }
        OpType::ExpM1 => {
            // f(x) = exp(x) - 1
            // df = exp(x) * dx
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let exp_x = emit_exp_approx(builder, x);
            let one = builder.ins().f64const(1.0);
            let value = builder.ins().fsub(exp_x, one);

            let deriv = builder.ins().fmul(exp_x, dx);
            (value, deriv)
        }
        OpType::Log2 => {
            // f(x) = log2(x) = log(x) / log(2)
            // df = dx / (x * ln(2))
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let ln2 = builder.ins().f64const(std::f64::consts::LN_2);
            let log_x = emit_log_approx(builder, x);
            let value = builder.ins().fdiv(log_x, ln2);

            let x_ln2 = builder.ins().fmul(x, ln2);
            let deriv = builder.ins().fdiv(dx, x_ln2);
            (value, deriv)
        }
        OpType::Log10 => {
            // f(x) = log10(x) = log(x) / log(10)
            // df = dx / (x * ln(10))
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let ln10 = builder.ins().f64const(std::f64::consts::LN_10);
            let log_x = emit_log_approx(builder, x);
            let value = builder.ins().fdiv(log_x, ln10);

            let x_ln10 = builder.ins().fmul(x, ln10);
            let deriv = builder.ins().fdiv(dx, x_ln10);
            (value, deriv)
        }
        OpType::Ln1p => {
            // f(x) = ln(1 + x)
            // df = dx / (1 + x)
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = emit_log1p(builder, x);

            let one = builder.ins().f64const(1.0);
            let one_plus_x = builder.ins().fadd(one, x);
            let deriv = builder.ins().fdiv(dx, one_plus_x);
            (value, deriv)
        }
        OpType::Cbrt => {
            // f(x) = x^(1/3)
            // df = (1/3) * x^(-2/3) * dx = dx / (3 * x^(2/3))
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let one_third = builder.ins().f64const(1.0 / 3.0);
            let log_x = emit_log_approx(builder, x);
            let log_cbrt = builder.ins().fmul(one_third, log_x);
            let value = emit_exp_approx(builder, log_cbrt); // cbrt(x) = exp(log(x)/3)

            let three = builder.ins().f64const(3.0);
            let value_squared = builder.ins().fmul(value, value);
            let three_cbrt_squared = builder.ins().fmul(three, value_squared);
            let deriv = builder.ins().fdiv(dx, three_cbrt_squared);
            (value, deriv)
        }
        OpType::Inv => {
            // f(x) = 1/x
            // df = -dx/x²
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let one = builder.ins().f64const(1.0);
            let value = builder.ins().fdiv(one, x);

            let x_squared = builder.ins().fmul(x, x);
            let neg_dx = builder.ins().fneg(dx);
            let deriv = builder.ins().fdiv(neg_dx, x_squared);
            (value, deriv)
        }
        OpType::Signum => {
            // f(x) = sign(x) = x/|x| for x ≠ 0
            // df = 0 everywhere (except undefined at x=0)
            let x = values[&inputs[0]];

            let abs_x = builder.ins().fabs(x);
            let value = builder.ins().fdiv(x, abs_x); // sign(x)

            let deriv = builder.ins().f64const(0.0); // Derivative is 0 almost everywhere
            (value, deriv)
        }
        OpType::LogGamma => {
            // f(x) = log(Γ(x))
            // df = ψ(x) * dx where ψ is the digamma function
            let x = values[&inputs[0]];
            let dx = derivatives[&inputs[0]];

            let value = emit_log_gamma_approx(builder, x);

            // Use digamma for derivative
            use super::math::emit_digamma_approx;
            let digamma_x = emit_digamma_approx(builder, x);
            let deriv = builder.ins().fmul(digamma_x, dx);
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

            // Compute log PDF value
            let value = distributions::continuous::Normal::log_pdf(builder, x, mean, std);

            // Compute derivative using partials
            let (partial_x, partial_mean, partial_std) =
                distributions::continuous::Normal::partials(builder, x, mean, std);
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

            // Compute value using existing method
            let value = distributions::continuous::Exponential::log_pdf(builder, x, rate);

            // Compute partials using existing method
            let (partial_x, partial_rate) = distributions::continuous::Exponential::partials(builder, x, rate);

            // Chain rule: accumulate partial derivatives
            let deriv_x = builder.ins().fmul(partial_x, dx);
            let deriv_rate = builder.ins().fmul(partial_rate, d_rate);
            let deriv = builder.ins().fadd(deriv_x, deriv_rate);

            (value, deriv)
        }
        OpType::BetaLogPdf => {
            let x = values[&inputs[0]];
            let alpha = values[&inputs[1]];
            let beta = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_alpha = derivatives[&inputs[1]];
            let d_beta = derivatives[&inputs[2]];

            // Compute value using existing method
            let value = distributions::continuous::Beta::log_pdf(builder, x, alpha, beta);

            // Compute partials using existing method
            let (partial_x, partial_alpha, partial_beta) =
                distributions::continuous::Beta::partials(builder, x, alpha, beta);

            // Chain rule: accumulate all partial derivatives
            let deriv = builder.ins().fmul(partial_x, dx);
            let term_alpha = builder.ins().fmul(partial_alpha, d_alpha);

            let deriv = builder.ins().fadd(deriv, term_alpha);
            let term_beta = builder.ins().fmul(partial_beta, d_beta);

            let deriv = builder.ins().fadd(deriv, term_beta);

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

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_location = builder.ins().fmul(partial_location, d_location);
            let deriv = builder.ins().fadd(deriv, term_location);
            let term_scale = builder.ins().fmul(partial_scale, d_scale);

            let deriv = builder.ins().fadd(deriv, term_scale);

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

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_location = builder.ins().fmul(partial_location, d_location);

            let deriv = builder.ins().fadd(deriv, term_location);
            let term_scale = builder.ins().fmul(partial_scale, d_scale);

            let deriv = builder.ins().fadd(deriv, term_scale);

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

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_location = builder.ins().fmul(partial_location, d_location);

            let deriv = builder.ins().fadd(deriv, term_location);
            let term_scale = builder.ins().fmul(partial_scale, d_scale);

            let deriv = builder.ins().fadd(deriv, term_scale);

            (value, deriv)
        }
        OpType::LognormalLogPdf => {
            let x = values[&inputs[0]];
            let mean = values[&inputs[1]];
            let std = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_mean = derivatives[&inputs[1]];
            let d_std = derivatives[&inputs[2]];

            let value = distributions::continuous::Lognormal::log_pdf(builder, x, mean, std);
            let (partial_x, partial_mean, partial_std) =
                distributions::continuous::Lognormal::partials(builder, x, mean, std);

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_mean = builder.ins().fmul(partial_mean, d_mean);

            let deriv = builder.ins().fadd(deriv, term_mean);
            let term_std = builder.ins().fmul(partial_std, d_std);

            let deriv = builder.ins().fadd(deriv, term_std);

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

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_df = builder.ins().fmul(partial_df, d_df);

            let deriv = builder.ins().fadd(deriv, term_df);
            let term_location = builder.ins().fmul(partial_location, d_location);

            let deriv = builder.ins().fadd(deriv, term_location);
            let term_scale = builder.ins().fmul(partial_scale, d_scale);

            let deriv = builder.ins().fadd(deriv, term_scale);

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

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_shape = builder.ins().fmul(partial_shape, d_shape);

            let deriv = builder.ins().fadd(deriv, term_shape);
            let term_scale = builder.ins().fmul(partial_scale, d_scale);

            let deriv = builder.ins().fadd(deriv, term_scale);

            (value, deriv)
        }
        OpType::ChiSquareLogPdf => {
            let x = values[&inputs[0]];
            let df = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let d_df = derivatives[&inputs[1]];

            let value = distributions::continuous::ChiSquare::log_pdf(builder, x, df);
            let (partial_x, partial_df) = distributions::continuous::ChiSquare::partials(builder, x, df);

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_df = builder.ins().fmul(partial_df, d_df);

            let deriv = builder.ins().fadd(deriv, term_df);

            (value, deriv)
        }
        OpType::FDistributionLogPdf => {
            let x = values[&inputs[0]];
            let df1 = values[&inputs[1]];
            let df2 = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_df1 = derivatives[&inputs[1]];
            let d_df2 = derivatives[&inputs[2]];

            let value = distributions::continuous::FDistribution::log_pdf(builder, x, df1, df2);
            let (partial_x, partial_df1, partial_df2) =
                distributions::continuous::FDistribution::partials(builder, x, df1, df2);

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_df1 = builder.ins().fmul(partial_df1, d_df1);

            let deriv = builder.ins().fadd(deriv, term_df1);
            let term_df2 = builder.ins().fmul(partial_df2, d_df2);

            let deriv = builder.ins().fadd(deriv, term_df2);

            (value, deriv)
        }
        OpType::HalfCauchyLogPdf => {
            let x = values[&inputs[0]];
            let scale = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let d_scale = derivatives[&inputs[1]];

            let value = distributions::continuous::HalfCauchy::log_pdf(builder, x, scale);
            let (partial_x, partial_scale) = distributions::continuous::HalfCauchy::partials(builder, x, scale);

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_scale = builder.ins().fmul(partial_scale, d_scale);

            let deriv = builder.ins().fadd(deriv, term_scale);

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

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_shape = builder.ins().fmul(partial_shape, d_shape);

            let deriv = builder.ins().fadd(deriv, term_shape);
            let term_scale = builder.ins().fmul(partial_scale, d_scale);

            let deriv = builder.ins().fadd(deriv, term_scale);

            (value, deriv)
        }

        // Discrete distributions
        OpType::BernoulliLogPmf => {
            let x = values[&inputs[0]];
            let p = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let d_p = derivatives[&inputs[1]];

            let value = distributions::discrete::Bernoulli::log_pdf(builder, x, p);
            let (partial_x, partial_p) = distributions::discrete::Bernoulli::partials(builder, x, p);

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_p = builder.ins().fmul(partial_p, d_p);

            let deriv = builder.ins().fadd(deriv, term_p);

            (value, deriv)
        }
        OpType::BinomialLogPmf => {
            let x = values[&inputs[0]];
            let n = values[&inputs[1]];
            let p = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_n = derivatives[&inputs[1]];
            let d_p = derivatives[&inputs[2]];

            let value = distributions::discrete::Binomial::log_pdf(builder, x, n, p);
            let (partial_x, partial_n, partial_p) = distributions::discrete::Binomial::partials(builder, x, n, p);

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_n = builder.ins().fmul(partial_n, d_n);

            let deriv = builder.ins().fadd(deriv, term_n);
            let term_p = builder.ins().fmul(partial_p, d_p);

            let deriv = builder.ins().fadd(deriv, term_p);

            (value, deriv)
        }
        OpType::CategoricalLogPmf => {
            // Categorical has variable number of probability parameters
            // For now, handle simple case with first probability
            if inputs.len() >= 2 {
                let x = values[&inputs[0]];
                let probs: Vec<Value> = inputs[1..].iter().map(|id| values[id]).collect();
                let dx = derivatives[&inputs[0]];
                let d_probs: Vec<Value> = inputs[1..].iter().map(|id| derivatives[id]).collect();

                let value = distributions::discrete::Categorical::log_pdf(builder, x, &probs);
                let (partial_x, partials_probs) = distributions::discrete::Categorical::partials(builder, x, &probs);

                let mut deriv = builder.ins().fmul(partial_x, dx);
                for (partial_p, d_p) in partials_probs.iter().zip(d_probs.iter()) {
                    let term = builder.ins().fmul(*partial_p, *d_p);

                    deriv = builder.ins().fadd(deriv, term);
                }

                (value, deriv)
            } else {
                let zero = builder.ins().f64const(0.0);
                (zero, zero)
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

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_low = builder.ins().fmul(partial_low, d_low);

            let deriv = builder.ins().fadd(deriv, term_low);
            let term_high = builder.ins().fmul(partial_high, d_high);

            let deriv = builder.ins().fadd(deriv, term_high);

            (value, deriv)
        }
        OpType::GeometricLogPmf => {
            let x = values[&inputs[0]];
            let p = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let d_p = derivatives[&inputs[1]];

            let value = distributions::discrete::Geometric::log_pdf(builder, x, p);
            let (partial_x, partial_p) = distributions::discrete::Geometric::partials(builder, x, p);

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_p = builder.ins().fmul(partial_p, d_p);

            let deriv = builder.ins().fadd(deriv, term_p);

            (value, deriv)
        }
        OpType::NegativeBinomialLogPmf => {
            let x = values[&inputs[0]];
            let r = values[&inputs[1]];
            let p = values[&inputs[2]];
            let dx = derivatives[&inputs[0]];
            let d_r = derivatives[&inputs[1]];
            let d_p = derivatives[&inputs[2]];

            let value = distributions::discrete::NegativeBinomial::log_pdf(builder, x, r, p);
            let (partial_x, partial_r, partial_p) =
                distributions::discrete::NegativeBinomial::partials(builder, x, r, p);

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_r = builder.ins().fmul(partial_r, d_r);

            let deriv = builder.ins().fadd(deriv, term_r);
            let term_p = builder.ins().fmul(partial_p, d_p);

            let deriv = builder.ins().fadd(deriv, term_p);

            (value, deriv)
        }
        OpType::PoissonLogPmf => {
            let x = values[&inputs[0]];
            let lambda = values[&inputs[1]];
            let dx = derivatives[&inputs[0]];
            let d_lambda = derivatives[&inputs[1]];

            let value = distributions::discrete::Poisson::log_pdf(builder, x, lambda);
            let (partial_x, partial_lambda) = distributions::discrete::Poisson::partials(builder, x, lambda);

            let deriv = builder.ins().fmul(partial_x, dx);
            let term_lambda = builder.ins().fmul(partial_lambda, d_lambda);

            let deriv = builder.ins().fadd(deriv, term_lambda);

            (value, deriv)
        }
        OpType::MultinomialLogPmf => {
            // Multinomial has variable size inputs
            // Skip for now as it requires special handling
            let zero = builder.ins().f64const(0.0);
            (zero, zero)
        }
        OpType::MulAdd => {
            // Fused multiply-add: a * b + c
            // df = da * b + a * db + dc
            if inputs.len() == 3 {
                let a = values[&inputs[0]];
                let b = values[&inputs[1]];
                let c = values[&inputs[2]];
                let da = derivatives[&inputs[0]];
                let db = derivatives[&inputs[1]];
                let dc = derivatives[&inputs[2]];

                // Value: a * b + c
                let value = builder.ins().fma(a, b, c);

                // Derivative: da * b + a * db + dc
                let term1 = builder.ins().fmul(da, b);
                let term2 = builder.ins().fmul(a, db);
                let deriv = builder.ins().fadd(term1, term2);
                let deriv = builder.ins().fadd(deriv, dc);

                (value, deriv)
            } else {
                let zero = builder.ins().f64const(0.0);
                (zero, zero)
            }
        }
        _ => {
            // For any remaining unsupported operations, return zero derivative
            let value = if inputs.is_empty() {
                builder.ins().f64const(0.0)
            } else {
                values[&inputs[0]]
            };
            let deriv = builder.ins().f64const(0.0);
            (value, deriv)
        }
    }
}

// Helper functions for native math operations
fn emit_exp_with_native(
    builder: &mut FunctionBuilder,
    x: Value,
    _module: &mut impl Module,
    _native_functions: Option<&NativeFunctionIds>,
) -> Value {
    emit_exp_approx(builder, x)
}

fn emit_log_with_native(
    builder: &mut FunctionBuilder,
    x: Value,
    _module: &mut impl Module,
    _native_functions: Option<&NativeFunctionIds>,
) -> Value {
    emit_log_approx(builder, x)
}

fn emit_sin_with_native(
    builder: &mut FunctionBuilder,
    x: Value,
    _module: &mut impl Module,
    _native_functions: Option<&NativeFunctionIds>,
) -> Value {
    emit_sin_approx(builder, x)
}

fn emit_cos_with_native(
    builder: &mut FunctionBuilder,
    x: Value,
    _module: &mut impl Module,
    _native_functions: Option<&NativeFunctionIds>,
) -> Value {
    emit_cos_approx(builder, x)
}

fn emit_pow_with_native(
    builder: &mut FunctionBuilder,
    x: Value,
    y: Value,
    module: &mut impl Module,
    native_functions: Option<&NativeFunctionIds>,
) -> Value {
    // x^y = exp(y * log(x))
    let log_x = emit_log_with_native(builder, x, module, native_functions);
    let y_log_x = builder.ins().fmul(y, log_x);
    emit_exp_with_native(builder, y_log_x, module, native_functions)
}
