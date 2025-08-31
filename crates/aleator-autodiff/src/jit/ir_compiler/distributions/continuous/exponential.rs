//! Exponential distribution implementation.
//!
//! All Exponential distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::ExponentialFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Exponential;

impl Exponential {
    /// Compute log probability for Exponential distribution.
    /// Log PDF: log(λ) - λ*x
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, rate: Value) -> Value {
        // log(λ) - λ*x
        let log_rate = emit_log_approx(builder, rate);
        let rate_times_x = builder.ins().fmul(rate, x);
        let neg_rate_times_x = builder.ins().fneg(rate_times_x);
        builder.ins().fadd(log_rate, neg_rate_times_x)
    }

    /// Compute all partial derivatives for Exponential distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂rate`)
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, rate: Value) -> (Value, Value) {
        // ∂log_pdf/∂x = -rate
        let dx = builder.ins().fneg(rate);

        // ∂log_pdf/∂rate = 1/rate - x
        let one = builder.ins().f64const(1.0);
        let one_over_rate = builder.ins().fdiv(one, rate);
        let d_rate = builder.ins().fsub(one_over_rate, x);

        (dx, d_rate)
    }
}

impl IRDistribution for Exponential {
    type Family = ExponentialFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 1, "Exponential requires [rate]");
        Self::log_pdf(builder, x, params[0])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 1, "Exponential requires [rate]");
        let (dx, d_rate) = Self::partials(builder, x, params[0]);
        DistributionPartials {
            dx,
            dparams: vec![d_rate],
        }
    }

    fn emit_grad(
        builder: &mut FunctionBuilder<'_>,
        grad: Value,
        x: Value,
        x_id: Option<ExprId>,
        params: &[Value],
        param_ids: &[ExprId],
        node_grads: &mut FxHashMap<ExprId, Value>,
    ) {
        debug_assert_eq!(params.len(), 1, "Exponential requires [rate]");

        let partials = Self::compute_partials(builder, x, params);

        // Accumulate gradient for x if needed
        if let Some(id) = x_id {
            let scaled = emit_chain_rule_product(builder, grad, partials.dx);
            accumulate_gradient(node_grads, id, scaled, builder);
        }

        // Accumulate gradients for parameters
        for (i, &param_id) in param_ids.iter().enumerate() {
            if i < partials.dparams.len() {
                let scaled = emit_chain_rule_product(builder, grad, partials.dparams[i]);
                accumulate_gradient(node_grads, param_id, scaled, builder);
            }
        }
    }
}
