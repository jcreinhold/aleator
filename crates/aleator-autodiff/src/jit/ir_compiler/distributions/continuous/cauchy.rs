//! Cauchy distribution implementation.
//!
//! All Cauchy distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::CauchyFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Cauchy;

impl Cauchy {
    /// Compute log probability for Cauchy distribution.
    /// Log PDF: -log(π) - log(s) - log(1 + ((x - x₀)/s)²)
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, location: Value, scale: Value) -> Value {
        // -log(π) - log(s) - log(1 + ((x - x₀)/s)²)
        let pi = builder.ins().f64const(std::f64::consts::PI);
        let log_pi = emit_log_approx(builder, pi);
        let neg_log_pi = builder.ins().fneg(log_pi);

        let log_scale = emit_log_approx(builder, scale);
        let neg_log_scale = builder.ins().fneg(log_scale);

        let diff = builder.ins().fsub(x, location);
        let normalized = builder.ins().fdiv(diff, scale);
        let normalized_sq = builder.ins().fmul(normalized, normalized);
        let one = builder.ins().f64const(1.0);
        let one_plus_normalized_sq = builder.ins().fadd(one, normalized_sq);
        let log_one_plus = emit_log_approx(builder, one_plus_normalized_sq);
        let neg_log_one_plus = builder.ins().fneg(log_one_plus);

        let log_prob = builder.ins().fadd(neg_log_pi, neg_log_scale);
        builder.ins().fadd(log_prob, neg_log_one_plus)
    }

    /// Compute all partial derivatives for Cauchy distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂location`, ∂`log_pdf/∂scale`)
    pub fn partials(
        builder: &mut FunctionBuilder<'_>,
        x: Value,
        location: Value,
        scale: Value,
    ) -> (Value, Value, Value) {
        let diff = builder.ins().fsub(x, location);
        let scale_sq = builder.ins().fmul(scale, scale);
        let diff_sq = builder.ins().fmul(diff, diff);
        let denominator = builder.ins().fadd(scale_sq, diff_sq);

        let two = builder.ins().f64const(2.0);

        // ∂log_pdf/∂x = -2(x - x₀) / (s² + (x - x₀)²)
        let neg_two = builder.ins().f64const(-2.0);
        let neg_two_diff = builder.ins().fmul(neg_two, diff);
        let dx = builder.ins().fdiv(neg_two_diff, denominator);

        // ∂log_pdf/∂location = 2(x - x₀) / (s² + (x - x₀)²)
        let two_diff = builder.ins().fmul(two, diff);
        let d_location = builder.ins().fdiv(two_diff, denominator);

        // ∂log_pdf/∂scale = (2s(x - x₀)² / (s² + (x - x₀)²)²) - 1/s
        let numerator = builder.ins().fmul(two, scale);
        let numerator = builder.ins().fmul(numerator, diff_sq);
        let denom_sq = builder.ins().fmul(denominator, denominator);
        let term1 = builder.ins().fdiv(numerator, denom_sq);
        let one = builder.ins().f64const(1.0);
        let term2 = builder.ins().fdiv(one, scale);
        let d_scale = builder.ins().fsub(term1, term2);

        (dx, d_location, d_scale)
    }
}

impl IRDistribution for Cauchy {
    type Family = CauchyFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "Cauchy requires [location, scale]");
        Self::log_pdf(builder, x, params[0], params[1])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "Cauchy requires [location, scale]");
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
        debug_assert_eq!(params.len(), 2, "Cauchy requires [location, scale]");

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
