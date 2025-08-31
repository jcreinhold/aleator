//! Constraint transformation handling for forward-mode AD.
//!
//! This module handles the application of constraint transformations to parameters
//! and the computation of their derivatives. This is critical for correctness
//! because models expect constrained values, not the raw unconstrained parameters.
//!
//! # Design Rationale
//!
//! We separated constraint handling into its own module to make it explicit and
//! testable. Previous implementations failed because they ignored constraints,
//! leading to incorrect log probabilities and gradients.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use super::super::transforms::emit_constraint_transform_ir;
use crate::infrastructure::ir::{Constraint, ExprId};

/// Apply constraint transformations and compute their derivatives.
///
/// For each constrained parameter, this computes:
/// 1. The constrained value from the unconstrained input
/// 2. The derivative of the constraint transformation
/// 3. The log Jacobian adjustment for the transformation
///
/// # Returns
///
/// A tuple of (`constrained_values`, `constraint_derivatives`, `total_log_jacobian`)
pub fn apply_constraints_forward(
    builder: &mut FunctionBuilder<'_>,
    parameters: &[(ExprId, usize, Constraint)],
    unconstrained_values: &FxHashMap<ExprId, Value>,
    unconstrained_derivatives: &FxHashMap<ExprId, Value>,
) -> (FxHashMap<ExprId, Value>, FxHashMap<ExprId, Value>, Value, Value) {
    let mut constrained_values = FxHashMap::default();
    let mut constrained_derivatives = FxHashMap::default();
    let mut total_log_jacobian = builder.ins().f64const(0.0);
    let mut total_log_jacobian_derivative = builder.ins().f64const(0.0);

    for &(node_id, _idx, constraint) in parameters {
        let unconstrained = unconstrained_values[&node_id];
        let d_unconstrained = unconstrained_derivatives[&node_id];

        match constraint {
            Constraint::Unconstrained => {
                // No transformation needed
                constrained_values.insert(node_id, unconstrained);
                constrained_derivatives.insert(node_id, d_unconstrained);
            }
            Constraint::Positive => {
                // Transform: exp(u)
                // Derivative: exp(u) * du
                // Log Jacobian: u
                // Derivative of log Jacobian: d/du(u) = 1
                let (constrained, log_jacobian) = emit_constraint_transform_ir(builder, constraint, unconstrained);
                let d_constrained = builder.ins().fmul(constrained, d_unconstrained);

                constrained_values.insert(node_id, constrained);
                constrained_derivatives.insert(node_id, d_constrained);

                // Add log Jacobian and its derivative
                total_log_jacobian = builder.ins().fadd(total_log_jacobian, log_jacobian);
                // d/du(u) = 1, so derivative is just d_unconstrained
                total_log_jacobian_derivative = builder.ins().fadd(total_log_jacobian_derivative, d_unconstrained);
            }
            Constraint::UnitInterval => {
                // Transform: sigmoid(u) = 1/(1 + exp(-u))
                // Derivative: sigmoid(u) * (1 - sigmoid(u)) * du
                // Log Jacobian: log(sigmoid'(u)) = log(sigmoid(u)) + log(1 - sigmoid(u))
                let (constrained, log_jacobian) = emit_constraint_transform_ir(builder, constraint, unconstrained);

                // Compute 1 - sigmoid(u) for derivative
                let one = builder.ins().f64const(1.0);
                let one_minus_sigmoid = builder.ins().fsub(one, constrained);

                // Derivative: sigmoid * (1 - sigmoid) * du
                let sigmoid_prime = builder.ins().fmul(constrained, one_minus_sigmoid);
                let d_constrained = builder.ins().fmul(sigmoid_prime, d_unconstrained);

                constrained_values.insert(node_id, constrained);
                constrained_derivatives.insert(node_id, d_constrained);

                // Add log Jacobian
                total_log_jacobian = builder.ins().fadd(total_log_jacobian, log_jacobian);

                // Derivative of log Jacobian: d/du(log(s) + log(1-s)) where s = sigmoid(u)
                // = s'/(s) - s'/(1-s) where s' = s(1-s)
                // = (1-s) - s = 1 - 2s
                let two = builder.ins().f64const(2.0);
                let two_s = builder.ins().fmul(two, constrained);
                let one_minus_2s = builder.ins().fsub(one, two_s);
                let log_jac_deriv = builder.ins().fmul(one_minus_2s, d_unconstrained);
                total_log_jacobian_derivative = builder.ins().fadd(total_log_jacobian_derivative, log_jac_deriv);
            }
        }
    }

    (
        constrained_values,
        constrained_derivatives,
        total_log_jacobian,
        total_log_jacobian_derivative,
    )
}

/// Compute the derivative of a constraint transformation.
///
/// This is used when we need just the derivative without the full transformation.
#[allow(dead_code)] // Future optimization for forward mode gradients
pub fn constraint_derivative(builder: &mut FunctionBuilder<'_>, unconstrained: Value, constraint: Constraint) -> Value {
    match constraint {
        Constraint::Unconstrained => {
            // d/du (u) = 1
            builder.ins().f64const(1.0)
        }
        Constraint::Positive => {
            // d/du (exp(u)) = exp(u)
            let (constrained, _) = emit_constraint_transform_ir(builder, constraint, unconstrained);
            constrained
        }
        Constraint::UnitInterval => {
            // d/du (sigmoid(u)) = sigmoid(u) * (1 - sigmoid(u))
            let (sigmoid, _) = emit_constraint_transform_ir(builder, constraint, unconstrained);
            let one = builder.ins().f64const(1.0);
            let one_minus_sigmoid = builder.ins().fsub(one, sigmoid);
            builder.ins().fmul(sigmoid, one_minus_sigmoid)
        }
    }
}
