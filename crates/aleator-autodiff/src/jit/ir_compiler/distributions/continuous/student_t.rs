//! Student's t-distribution implementation.
//!
//! All Student's t-distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::StudentTFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_log_gamma_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct StudentT;

impl StudentT {
    /// Compute log probability for Student's t-distribution.
    /// Log PDF: log(Γ((ν+1)/2)) - log(Γ(ν/2)) - 0.5*log(πν) - ((ν+1)/2)*log(1 + x²/ν)
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, df: Value, location: Value, scale: Value) -> Value {
        // Standardize the value
        let diff = builder.ins().fsub(x, location);
        let standardized = builder.ins().fdiv(diff, scale);

        let one = builder.ins().f64const(1.0);
        let half = builder.ins().f64const(0.5);

        // log(Γ((ν+1)/2))
        let nu_plus_1 = builder.ins().fadd(df, one);
        let nu_plus_1_half = builder.ins().fmul(nu_plus_1, half);
        let log_gamma_nu_plus_1_half = emit_log_gamma_approx(builder, nu_plus_1_half);

        // log(Γ(ν/2))
        let nu_half = builder.ins().fmul(df, half);
        let log_gamma_nu_half = emit_log_gamma_approx(builder, nu_half);

        // -0.5*log(πν)
        let pi = builder.ins().f64const(std::f64::consts::PI);
        let pi_nu = builder.ins().fmul(pi, df);
        let log_pi_nu = emit_log_approx(builder, pi_nu);
        let neg_half = builder.ins().f64const(-0.5);
        let term3 = builder.ins().fmul(neg_half, log_pi_nu);

        // -((ν+1)/2)*log(1 + x²/ν)
        let x_sq = builder.ins().fmul(standardized, standardized);
        let x_sq_over_nu = builder.ins().fdiv(x_sq, df);
        let one_plus = builder.ins().fadd(one, x_sq_over_nu);
        let log_one_plus = emit_log_approx(builder, one_plus);
        let neg_nu_plus_1_half = builder.ins().fneg(nu_plus_1_half);
        let term4 = builder.ins().fmul(neg_nu_plus_1_half, log_one_plus);

        // -log(scale) for the scale parameter
        let log_scale = emit_log_approx(builder, scale);
        let neg_log_scale = builder.ins().fneg(log_scale);

        // Combine all terms
        let log_prob = builder.ins().fsub(log_gamma_nu_plus_1_half, log_gamma_nu_half);
        let log_prob = builder.ins().fadd(log_prob, term3);
        let log_prob = builder.ins().fadd(log_prob, term4);
        builder.ins().fadd(log_prob, neg_log_scale)
    }

    /// Compute all partial derivatives for Student's t-distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂df`, ∂`log_pdf/∂location`, ∂`log_pdf/∂scale`)
    pub fn partials(
        builder: &mut FunctionBuilder<'_>,
        x: Value,
        df: Value,
        location: Value,
        scale: Value,
    ) -> (Value, Value, Value, Value) {
        // Standardize the value
        let diff = builder.ins().fsub(x, location);
        let standardized = builder.ins().fdiv(diff, scale);
        let one = builder.ins().f64const(1.0);
        let half = builder.ins().f64const(0.5);

        // ∂log_pdf/∂x = -(ν+1) * x / (ν + x²) / σ
        let nu_plus_1 = builder.ins().fadd(df, one);
        let neg_nu_plus_1 = builder.ins().fneg(nu_plus_1);
        let x_sq = builder.ins().fmul(standardized, standardized);
        let nu_plus_x_sq = builder.ins().fadd(df, x_sq);
        let term1 = builder.ins().fdiv(standardized, nu_plus_x_sq);
        let term2 = builder.ins().fmul(neg_nu_plus_1, term1);
        let dx = builder.ins().fdiv(term2, scale);

        // ∂log_pdf/∂ν (simplified)
        let df_plus_1_half = builder.ins().fmul(nu_plus_1, half);
        let df_half = builder.ins().fmul(df, half);
        let digamma_1 = emit_digamma_approx(builder, df_plus_1_half);
        let digamma_2 = emit_digamma_approx(builder, df_half);
        let ddf = builder.ins().fsub(digamma_1, digamma_2);

        // ∂log_pdf/∂location = (ν+1) * (x-μ) / (σ² * (ν + ((x-μ)/σ)²))
        let scale_sq = builder.ins().fmul(scale, scale);
        let denom = builder.ins().fmul(scale_sq, nu_plus_x_sq);
        let numerator = builder.ins().fmul(nu_plus_1, diff);
        let dlocation = builder.ins().fdiv(numerator, denom);

        // ∂log_pdf/∂scale = -1/σ + (ν+1) * (x-μ)² / (σ³ * (ν + ((x-μ)/σ)²))
        let neg_one = builder.ins().f64const(-1.0);
        let inv_scale = builder.ins().fdiv(neg_one, scale);
        let diff_sq = builder.ins().fmul(diff, diff);
        let scale_cubed = builder.ins().fmul(scale_sq, scale);
        let denom2 = builder.ins().fmul(scale_cubed, nu_plus_x_sq);
        let numerator2 = builder.ins().fmul(nu_plus_1, diff_sq);
        let term2_scale = builder.ins().fdiv(numerator2, denom2);
        let dscale = builder.ins().fadd(inv_scale, term2_scale);

        (dx, ddf, dlocation, dscale)
    }
}

impl IRDistribution for StudentT {
    type Family = StudentTFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert!(
            params.len() == 1 || params.len() == 3,
            "StudentT requires [df] or [df, location, scale]"
        );
        let df = params[0];
        let location = if params.len() == 3 {
            params[1]
        } else {
            builder.ins().f64const(0.0)
        };
        let scale = if params.len() == 3 {
            params[2]
        } else {
            builder.ins().f64const(1.0)
        };
        Self::log_pdf(builder, x, df, location, scale)
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert!(
            params.len() == 1 || params.len() == 3,
            "StudentT requires [df] or [df, location, scale]"
        );
        let df = params[0];
        let location = if params.len() == 3 {
            params[1]
        } else {
            builder.ins().f64const(0.0)
        };
        let scale = if params.len() == 3 {
            params[2]
        } else {
            builder.ins().f64const(1.0)
        };
        let (dx, ddf, dlocation, dscale) = Self::partials(builder, x, df, location, scale);
        if params.len() == 3 {
            DistributionPartials {
                dx,
                dparams: vec![ddf, dlocation, dscale],
            }
        } else {
            DistributionPartials { dx, dparams: vec![ddf] }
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
        debug_assert!(
            params.len() == 1 || params.len() == 3,
            "StudentT requires [df] or [df, location, scale]"
        );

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
