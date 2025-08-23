//! Partial derivatives for constraint transformations.
//!
//! These functions compute the derivatives of the transformations used to
//! map unconstrained parameters to constrained spaces.

use cranelift::prelude::*;

use crate::jit::ir_compiler::math::emit_exp_approx;

/// Compute partial derivative for positive constraint transform (exp).
///
/// Returns ∂exp(x)/∂x = exp(x)
pub fn positive_transform_partial(
    builder: &mut FunctionBuilder,
    unconstrained: Value,
) -> Value {
    // The derivative of exp(x) is exp(x)
    emit_exp_approx(builder, unconstrained)
}

/// Compute partial derivative for unit interval constraint transform (sigmoid).
///
/// Returns ∂σ(x)/∂x = σ(x) * (1 - σ(x))
pub fn unit_interval_transform_partial(
    builder: &mut FunctionBuilder,
    unconstrained: Value,
) -> Value {
    // Compute sigmoid(x) = 1 / (1 + exp(-x))
    let one = builder.ins().f64const(1.0);
    let neg_x = builder.ins().fneg(unconstrained);
    let exp_neg_x = emit_exp_approx(builder, neg_x);
    let one_plus_exp = builder.ins().fadd(one, exp_neg_x);
    let sigmoid = builder.ins().fdiv(one, one_plus_exp);
    
    // Derivative is sigmoid(x) * (1 - sigmoid(x))
    let one_minus_sigmoid = builder.ins().fsub(one, sigmoid);
    builder.ins().fmul(sigmoid, one_minus_sigmoid)
}

/// Compute partial derivative for unconstrained transform (identity).
///
/// Returns ∂x/∂x = 1
pub fn unconstrained_transform_partial(
    builder: &mut FunctionBuilder,
) -> Value {
    builder.ins().f64const(1.0)
}