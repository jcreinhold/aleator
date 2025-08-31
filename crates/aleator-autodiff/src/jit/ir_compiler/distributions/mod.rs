//! Vertical distribution architecture for IR compilation.
//!
//! # Design Rationale
//!
//! We chose a vertical split (one file per distribution) over the previous
//! horizontal split (operations scattered across modules) because:
//!
//! - **Compile-time verification**: Trait ensures all operations are implemented
//! - **Single concern**: Each file completely handles ONE distribution
//! - **Better discoverability**: All logic for a distribution in one place
//! - **Prevents forgotten implementations**: Can't partially implement a distribution
//!
//! # Architecture
//!
//! Each distribution implements the `IRDistribution` trait which requires:
//! - Log probability computation (observation and sample)
//! - Gradient computation (observation and sample)
//!
//! This ensures we never forget to implement critical operations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::DistributionFamily;
use crate::infrastructure::ir::ExprId;

pub mod continuous;
pub mod discrete;

/// Container for all partial derivatives of a distribution's log-pdf.
#[derive(Debug, Clone)]
pub struct DistributionPartials {
    /// Partial derivative with respect to the random variable
    pub dx: Value,
    /// Partial derivatives with respect to distribution parameters
    pub dparams: Vec<Value>,
}

/// Core trait that all distributions must implement.
///
/// This trait provides a complete interface for distribution operations
/// in the JIT compiler, supporting both forward and reverse mode autodiff.
///
/// # Type Safety Through Families
///
/// The `Family` associated type must match the corresponding `ValueDistribution`
/// implementation. This ensures API and JIT layers reference the same
/// distribution types, preventing mismatches at compile time.
pub trait IRDistribution {
    /// The distribution family this JIT implementation belongs to.
    ///
    /// Must be the same family as the corresponding `ValueDistribution`.
    /// For example, both API Normal and JIT Normal use `NormalFamily`.
    type Family: DistributionFamily;

    /// Compute log probability.
    ///
    /// Computes log p(x | parameters) for any value x.
    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value;

    /// Compute all partial derivatives.
    ///
    /// Returns partial derivatives of log p(x | params) with respect to
    /// x and all parameters. This enables both forward and reverse mode.
    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials;

    /// Accumulate gradients for inputs that need them.
    ///
    /// Uses the partials to accumulate gradients for any subset of inputs.
    /// `x_id` is Some(id) if x needs gradient, None for observed constants.
    fn emit_grad(
        builder: &mut FunctionBuilder<'_>,
        grad: Value,
        x: Value,
        x_id: Option<ExprId>,
        params: &[Value],
        param_ids: &[ExprId],
        node_grads: &mut FxHashMap<ExprId, Value>,
    );
}

/// Helper for safe logarithm approximation.
///
/// Clamps input to avoid numerical issues at boundaries.
pub fn emit_log_approx(builder: &mut FunctionBuilder<'_>, x: Value) -> Value {
    let epsilon = builder.ins().f64const(1e-10);
    let clamped = builder.ins().fmax(x, epsilon);
    crate::jit::ir_compiler::math::emit_log_approx(builder, clamped)
}

/// Information about distribution parameters.
///
/// Used to track parameter indices and constraints for gradient computation.
#[derive(Debug, Clone)]
pub struct ParameterInfo {
    /// Maps `NodeId` to parameter index for parameters
    pub param_indices: FxHashMap<ExprId, usize>,
    /// Maps `NodeId` to constraint for parameters
    pub constraints: FxHashMap<ExprId, crate::infrastructure::ir::Constraint>,
}
