//! Half-Cauchy distribution implementation.
//!
//! All Half-Cauchy distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::HalfCauchyFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct HalfCauchy;

impl HalfCauchy {
    /// Compute log probability for Half-Cauchy distribution.
    /// Log PDF: log(2) - log(π) - log(s) - log(1 + (x/s)²) for x ≥ 0
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, scale: Value) -> Value {
        // log(2) - log(π) - log(s) - log(1 + (x/s)²)
        let two = builder.ins().f64const(2.0);
        let log_2 = emit_log_approx(builder, two);

        let pi = builder.ins().f64const(std::f64::consts::PI);
        let log_pi = emit_log_approx(builder, pi);
        let neg_log_pi = builder.ins().fneg(log_pi);

        let log_scale = emit_log_approx(builder, scale);
        let neg_log_scale = builder.ins().fneg(log_scale);

        let normalized = builder.ins().fdiv(x, scale);
        let normalized_sq = builder.ins().fmul(normalized, normalized);
        let one = builder.ins().f64const(1.0);
        let one_plus_normalized_sq = builder.ins().fadd(one, normalized_sq);
        let log_one_plus = emit_log_approx(builder, one_plus_normalized_sq);
        let neg_log_one_plus = builder.ins().fneg(log_one_plus);

        let log_prob = builder.ins().fadd(log_2, neg_log_pi);
        let log_prob = builder.ins().fadd(log_prob, neg_log_scale);
        builder.ins().fadd(log_prob, neg_log_one_plus)
    }

    /// Compute all partial derivatives for Half-Cauchy distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂scale`)
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, scale: Value) -> (Value, Value) {
        let normalized = builder.ins().fdiv(x, scale);
        let normalized_sq = builder.ins().fmul(normalized, normalized);
        let one = builder.ins().f64const(1.0);
        let one_plus_normalized_sq = builder.ins().fadd(one, normalized_sq);

        // ∂log_pdf/∂x = -2x / (s² * (1 + (x/s)²))
        let neg_two = builder.ins().f64const(-2.0);
        let neg_two_x = builder.ins().fmul(neg_two, x);
        let scale_sq = builder.ins().fmul(scale, scale);
        let denominator = builder.ins().fmul(scale_sq, one_plus_normalized_sq);
        let dx = builder.ins().fdiv(neg_two_x, denominator);

        // ∂log_pdf/∂scale = (2x²/s³) / (1 + (x/s)²) - 1/s
        let two = builder.ins().f64const(2.0);
        let x_sq = builder.ins().fmul(x, x);
        let two_x_sq = builder.ins().fmul(two, x_sq);
        let scale_cubed = builder.ins().fmul(scale_sq, scale);
        let numerator = builder.ins().fdiv(two_x_sq, scale_cubed);
        let term1 = builder.ins().fdiv(numerator, one_plus_normalized_sq);
        let one_over_scale = builder.ins().fdiv(one, scale);
        let d_scale = builder.ins().fsub(term1, one_over_scale);

        (dx, d_scale)
    }
}

impl IRDistribution for HalfCauchy {
    type Family = HalfCauchyFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 1, "HalfCauchy requires [scale]");
        Self::log_pdf(builder, x, params[0])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 1, "HalfCauchy requires [scale]");
        let (dx, d_scale) = Self::partials(builder, x, params[0]);
        DistributionPartials {
            dx,
            dparams: vec![d_scale],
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
        debug_assert_eq!(params.len(), 1, "HalfCauchy requires [scale]");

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
