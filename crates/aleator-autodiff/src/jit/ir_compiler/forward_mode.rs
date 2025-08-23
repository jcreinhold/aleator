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

use super::partials;
use super::math::{emit_cos_approx, emit_exp_approx, emit_log_approx, emit_sin_approx};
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
        match &graph.nodes[&node_id] {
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

    // Store gradients based on computation pattern
    match &graph.pattern {
        crate::infrastructure::ir::ComputationPattern::DirectOutput { output_node } => {
            // Store gradient for the single output
            if let Some(&deriv) = derivatives.get(output_node) {
                builder.ins().store(MemFlags::trusted(), deriv, grad_ptr, 0);
            }
            // Return the output value
            values
                .get(output_node)
                .copied()
                .unwrap_or_else(|| builder.ins().f64const(0.0))
        }
        crate::infrastructure::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
            // For probabilistic models, store gradients for each log PDF term
            for (idx, &term_id) in log_pdf_terms.iter().enumerate() {
                if let Some(&deriv) = derivatives.get(&term_id) {
                    let offset = builder.ins().iconst(types::I64, (idx as i64) * 8);
                    let addr = builder.ins().iadd(grad_ptr, offset);
                    builder.ins().store(MemFlags::trusted(), deriv, addr, 0);
                }
            }
            // Return the accumulated log probability
            // Note: Forward mode isn't typically used for probabilistic models
            builder.ins().f64const(0.0)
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
        // Distribution observation operations
        OpType::NormalObservationLogPdf { observed } => {
            let mean = values[&inputs[0]];
            let std = values[&inputs[1]];
            let d_mean = derivatives[&inputs[0]];
            let d_std = derivatives[&inputs[1]];
            
            // Compute log PDF value inline
            let observed_val = builder.ins().f64const(*observed);
            let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
            let neg_half = builder.ins().f64const(-0.5);
            let neg_half_log_2pi = builder.ins().fmul(neg_half, log_2pi);
            
            let log_std = emit_log_approx(builder, std);
            let neg_log_std = builder.ins().fneg(log_std);
            
            let diff = builder.ins().fsub(observed_val, mean);
            let normalized = builder.ins().fdiv(diff, std);
            let normalized_sq = builder.ins().fmul(normalized, normalized);
            let neg_half_normalized_sq = builder.ins().fmul(neg_half, normalized_sq);
            
            let log_prob = builder.ins().fadd(neg_half_log_2pi, neg_log_std);
            let value = builder.ins().fadd(log_prob, neg_half_normalized_sq);
            
            // Compute derivative using shared partials
            let (partial_mean, partial_std) = partials::continuous::normal_observation_partials(
                builder, *observed, mean, std
            );
            let deriv_mean = builder.ins().fmul(partial_mean, d_mean);
            let deriv_std = builder.ins().fmul(partial_std, d_std);
            let deriv = builder.ins().fadd(deriv_mean, deriv_std);
            
            (value, deriv)
        }
        OpType::ExponentialObservationLogPdf { observed } => {
            let rate = values[&inputs[0]];
            let d_rate = derivatives[&inputs[0]];
            
            // Compute log PDF value inline
            let observed_val = builder.ins().f64const(*observed);
            let log_rate = emit_log_approx(builder, rate);
            let rate_times_x = builder.ins().fmul(rate, observed_val);
            let neg_rate_times_x = builder.ins().fneg(rate_times_x);
            let value = builder.ins().fadd(log_rate, neg_rate_times_x);
            
            // Compute derivative using shared partial
            let partial_rate = partials::continuous::exponential_observation_partials(
                builder, *observed, rate
            );
            let deriv = builder.ins().fmul(partial_rate, d_rate);
            
            (value, deriv)
        }
        OpType::UniformObservationLogPdf { observed } => {
            let low = values[&inputs[0]];
            let high = values[&inputs[1]];
            let d_low = derivatives[&inputs[0]];
            let d_high = derivatives[&inputs[1]];
            
            // Compute log PDF value inline
            let range = builder.ins().fsub(high, low);
            let log_range = emit_log_approx(builder, range);
            let value = builder.ins().fneg(log_range);
            
            // Compute derivative using shared partials
            let (partial_low, partial_high) = partials::continuous::uniform_observation_partials(
                builder, *observed, low, high
            );
            let deriv_low = builder.ins().fmul(partial_low, d_low);
            let deriv_high = builder.ins().fmul(partial_high, d_high);
            let deriv = builder.ins().fadd(deriv_low, deriv_high);
            
            (value, deriv)
        }
        
        // Distribution sample operations
        OpType::NormalSampleLogPdf => {
            let param_value = values[&inputs[0]];
            let mean = values[&inputs[1]];
            let std = values[&inputs[2]];
            let d_param = derivatives[&inputs[0]];
            let d_mean = derivatives[&inputs[1]];
            let d_std = derivatives[&inputs[2]];
            
            // Compute log PDF value inline (same as observation)
            let log_2pi = builder.ins().f64const(1.837_877_066_409_345_3);
            let neg_half = builder.ins().f64const(-0.5);
            let neg_half_log_2pi = builder.ins().fmul(neg_half, log_2pi);
            
            let log_std = emit_log_approx(builder, std);
            let neg_log_std = builder.ins().fneg(log_std);
            
            let diff = builder.ins().fsub(param_value, mean);
            let normalized = builder.ins().fdiv(diff, std);
            let normalized_sq = builder.ins().fmul(normalized, normalized);
            let neg_half_normalized_sq = builder.ins().fmul(neg_half, normalized_sq);
            
            let log_prob = builder.ins().fadd(neg_half_log_2pi, neg_log_std);
            let value = builder.ins().fadd(log_prob, neg_half_normalized_sq);
            
            // Compute derivative using shared partials
            let (partial_param, partial_mean, partial_std) = 
                partials::continuous::normal_sample_partials(builder, param_value, mean, std);
            let deriv_param = builder.ins().fmul(partial_param, d_param);
            let deriv_mean = builder.ins().fmul(partial_mean, d_mean);
            let deriv_std = builder.ins().fmul(partial_std, d_std);
            let deriv = builder.ins().fadd(deriv_param, deriv_mean);
            let deriv = builder.ins().fadd(deriv, deriv_std);
            
            (value, deriv)
        }
        OpType::ExponentialSampleLogPdf => {
            let param_value = values[&inputs[0]];
            let rate = values[&inputs[1]];
            let d_param = derivatives[&inputs[0]];
            let d_rate = derivatives[&inputs[1]];
            
            // Compute log PDF value inline
            let log_rate = emit_log_approx(builder, rate);
            let rate_times_x = builder.ins().fmul(rate, param_value);
            let neg_rate_times_x = builder.ins().fneg(rate_times_x);
            let value = builder.ins().fadd(log_rate, neg_rate_times_x);
            
            // Compute derivative using shared partials
            let (partial_param, partial_rate) = 
                partials::continuous::exponential_sample_partials(builder, param_value, rate);
            let deriv_param = builder.ins().fmul(partial_param, d_param);
            let deriv_rate = builder.ins().fmul(partial_rate, d_rate);
            let deriv = builder.ins().fadd(deriv_param, deriv_rate);
            
            (value, deriv)
        }
        
        // TODO: Add remaining distribution operations
        _ => {
            // For unsupported operations, return zero derivative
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
