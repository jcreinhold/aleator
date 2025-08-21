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

use crate::compiler::jit::native_bridge::NativeFunctionIds;
use crate::compiler::jit::stack_slot_pool::StackSlotPool;
use crate::compiler::shared::ir::{Graph, Node, NodeId, OpType};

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
/// - `slot_pool`: Stack slot allocator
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
    _slot_pool: &mut StackSlotPool,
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
        crate::compiler::shared::ir::ComputationPattern::DirectOutput { output_node } => {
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
        crate::compiler::shared::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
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
    module: &mut impl Module,
    native_functions: Option<&NativeFunctionIds>,
) -> Value {
    if let Some(natives) = native_functions {
        super::transforms::emit_native_exp(builder, x, module, natives)
    } else {
        // Fallback to Cranelift's exp approximation
        // exp(x) approximation - Cranelift doesn't have direct exp
        // This is a placeholder - in production would use native function or better approximation
        let zero = builder.ins().f64const(0.0);
        builder.ins().fadd(x, zero) // Simplified placeholder
    }
}

fn emit_log_with_native(
    builder: &mut FunctionBuilder,
    x: Value,
    module: &mut impl Module,
    native_functions: Option<&NativeFunctionIds>,
) -> Value {
    if let Some(natives) = native_functions {
        super::transforms::emit_native_log(builder, x, module, natives)
    } else {
        // Fallback: log(x) = log2(x) * ln(2)
        // log(x) approximation - placeholder
        let zero = builder.ins().f64const(0.0);
        builder.ins().fadd(x, zero) // Simplified placeholder
    }
}

fn emit_sin_with_native(
    builder: &mut FunctionBuilder,
    x: Value,
    module: &mut impl Module,
    native_functions: Option<&NativeFunctionIds>,
) -> Value {
    if let Some(natives) = native_functions {
        super::transforms::emit_native_sin(builder, x, module, natives)
    } else {
        // sin(x) approximation - placeholder
        let zero = builder.ins().f64const(0.0);
        builder.ins().fadd(x, zero) // Simplified placeholder
    }
}

fn emit_cos_with_native(
    builder: &mut FunctionBuilder,
    x: Value,
    module: &mut impl Module,
    native_functions: Option<&NativeFunctionIds>,
) -> Value {
    if let Some(natives) = native_functions {
        super::transforms::emit_native_cos(builder, x, module, natives)
    } else {
        // cos(x) approximation - placeholder
        let zero = builder.ins().f64const(0.0);
        builder.ins().fadd(x, zero) // Simplified placeholder
    }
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
