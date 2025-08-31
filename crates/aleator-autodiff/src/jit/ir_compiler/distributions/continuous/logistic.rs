//! Logistic distribution implementation.
//!
//! All Logistic distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::LogisticFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::math::emit_exp_approx;
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Logistic;

impl Logistic {
    /// Compute log probability for Logistic distribution.
    /// Log PDF: -(x - μ)/s - log(s) - 2*log(1 + exp(-(x - μ)/s))
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, location: Value, scale: Value) -> Value {
        let diff = builder.ins().fsub(x, location);
        let normalized = builder.ins().fdiv(diff, scale);
        let neg_normalized = builder.ins().fneg(normalized);

        let log_scale = emit_log_approx(builder, scale);
        let neg_log_scale = builder.ins().fneg(log_scale);

        let exp_neg_normalized = emit_exp_approx(builder, neg_normalized);
        let one = builder.ins().f64const(1.0);
        let one_plus_exp = builder.ins().fadd(one, exp_neg_normalized);
        let log_one_plus_exp = emit_log_approx(builder, one_plus_exp);
        let two = builder.ins().f64const(2.0);
        let two_log_one_plus_exp = builder.ins().fmul(two, log_one_plus_exp);
        let neg_two_log = builder.ins().fneg(two_log_one_plus_exp);

        let log_prob = builder.ins().fadd(neg_normalized, neg_log_scale);
        builder.ins().fadd(log_prob, neg_two_log)
    }

    /// Compute all partial derivatives for Logistic distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂location`, ∂`log_pdf/∂scale`)
    pub fn partials(
        builder: &mut FunctionBuilder<'_>,
        x: Value,
        location: Value,
        scale: Value,
    ) -> (Value, Value, Value) {
        let diff = builder.ins().fsub(x, location);
        let normalized = builder.ins().fdiv(diff, scale);

        // Compute exp(-(x-μ)/s)
        let neg_normalized = builder.ins().fneg(normalized);
        let exp_neg = emit_exp_approx(builder, neg_normalized);
        let one = builder.ins().f64const(1.0);
        let one_plus_exp = builder.ins().fadd(one, exp_neg);

        let two = builder.ins().f64const(2.0);
        let two_over_denom = builder.ins().fdiv(two, one_plus_exp);
        let common_term = builder.ins().fsub(one, two_over_denom);

        // ∂log_pdf/∂x = -1/s + 2*exp(-(x-μ)/s)/(s*(1 + exp(-(x-μ)/s)))
        let neg_one = builder.ins().f64const(-1.0);
        let neg_one_over_s = builder.ins().fdiv(neg_one, scale);
        let two_exp = builder.ins().fmul(two, exp_neg);
        let s_times_denom = builder.ins().fmul(scale, one_plus_exp);
        let term2 = builder.ins().fdiv(two_exp, s_times_denom);
        let dx = builder.ins().fadd(neg_one_over_s, term2);

        // ∂log_pdf/∂location = (1 - 2/(1 + exp(-(x-μ)/s))) / s
        let d_location = builder.ins().fdiv(common_term, scale);

        // ∂log_pdf/∂scale = ((x-μ)/s²) * (1 - 2/(1 + exp(-(x-μ)/s))) - 1/s
        let scale_sq = builder.ins().fmul(scale, scale);
        let diff_over_scale_sq = builder.ins().fdiv(diff, scale_sq);
        let prod = builder.ins().fmul(diff_over_scale_sq, common_term);
        let one_over_scale = builder.ins().fdiv(one, scale);
        let d_scale = builder.ins().fsub(prod, one_over_scale);

        (dx, d_location, d_scale)
    }
}

impl IRDistribution for Logistic {
    type Family = LogisticFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "Logistic requires [location, scale]");
        Self::log_pdf(builder, x, params[0], params[1])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "Logistic requires [location, scale]");
        let (dx, d_location, d_scale) = Self::partials(builder, x, params[0], params[1]);
        DistributionPartials {
            dx,
            dparams: vec![d_location, d_scale],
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
        debug_assert_eq!(params.len(), 2, "Logistic requires [location, scale]");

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
