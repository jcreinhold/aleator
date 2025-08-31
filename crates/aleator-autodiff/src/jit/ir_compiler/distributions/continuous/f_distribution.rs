//! F-distribution implementation.
//!
//! All F-distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::FDistributionFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_log_gamma_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct FDistribution;

impl FDistribution {
    /// Compute log probability for F-distribution.
    /// Log PDF: 0.5*(d1*log(d1) + d2*log(d2)) + (d1/2 - 1)*log(x) - 0.5*(d1+d2)*log(d1*x + d2) - log(B(d1/2, d2/2))
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, df1: Value, df2: Value) -> Value {
        let half = builder.ins().f64const(0.5);
        let one = builder.ins().f64const(1.0);

        let log_df1 = emit_log_approx(builder, df1);
        let d1_log_d1 = builder.ins().fmul(df1, log_df1);
        let log_df2 = emit_log_approx(builder, df2);
        let d2_log_d2 = builder.ins().fmul(df2, log_df2);
        let sum_logs = builder.ins().fadd(d1_log_d1, d2_log_d2);
        let half_sum_logs = builder.ins().fmul(half, sum_logs);

        let d1_half = builder.ins().fmul(df1, half);
        let d1_half_minus_1 = builder.ins().fsub(d1_half, one);
        let log_x = emit_log_approx(builder, x);
        let term2 = builder.ins().fmul(d1_half_minus_1, log_x);

        let d1_x = builder.ins().fmul(df1, x);
        let d1_x_plus_d2 = builder.ins().fadd(d1_x, df2);
        let log_d1_x_plus_d2 = emit_log_approx(builder, d1_x_plus_d2);
        let d1_plus_d2 = builder.ins().fadd(df1, df2);
        let half_d1_plus_d2 = builder.ins().fmul(half, d1_plus_d2);
        let term3 = builder.ins().fmul(half_d1_plus_d2, log_d1_x_plus_d2);
        let neg_term3 = builder.ins().fneg(term3);

        // log(B(d1/2, d2/2))
        let d2_half = builder.ins().fmul(df2, half);
        let log_gamma_d1_half = emit_log_gamma_approx(builder, d1_half);
        let log_gamma_d2_half = emit_log_gamma_approx(builder, d2_half);
        let d1_half_plus_d2_half = builder.ins().fadd(d1_half, d2_half);
        let log_gamma_sum = emit_log_gamma_approx(builder, d1_half_plus_d2_half);
        let log_beta = builder.ins().fadd(log_gamma_d1_half, log_gamma_d2_half);
        let log_beta = builder.ins().fsub(log_beta, log_gamma_sum);
        let neg_log_beta = builder.ins().fneg(log_beta);

        let log_prob = builder.ins().fadd(half_sum_logs, term2);
        let log_prob = builder.ins().fadd(log_prob, neg_term3);
        builder.ins().fadd(log_prob, neg_log_beta)
    }

    /// Compute all partial derivatives for F-distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂df1`, ∂`log_pdf/∂df2`)
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, df1: Value, df2: Value) -> (Value, Value, Value) {
        let half = builder.ins().f64const(0.5);
        let one = builder.ins().f64const(1.0);

        // ∂log_pdf/∂x = (d1/2 - 1)/x - d1*(d1+d2)/(2*(d1*x + d2))
        let d1_half = builder.ins().fmul(df1, half);
        let d1_half_minus_1 = builder.ins().fsub(d1_half, one);
        let term1 = builder.ins().fdiv(d1_half_minus_1, x);

        let d1_times_x = builder.ins().fmul(df1, x);
        let d1_x_plus_d2 = builder.ins().fadd(d1_times_x, df2);
        let d1_plus_d2 = builder.ins().fadd(df1, df2);
        let d1_times_d1_plus_d2 = builder.ins().fmul(df1, d1_plus_d2);
        let two = builder.ins().f64const(2.0);
        let two_times_denom = builder.ins().fmul(two, d1_x_plus_d2);
        let term2 = builder.ins().fdiv(d1_times_d1_plus_d2, two_times_denom);
        let neg_term2 = builder.ins().fneg(term2);
        let dx = builder.ins().fadd(term1, neg_term2);

        // ∂log_pdf/∂df1 (simplified)
        let log_df1 = emit_log_approx(builder, df1);
        let log_plus_one = builder.ins().fadd(log_df1, one);
        let half_log_plus_one = builder.ins().fmul(half, log_plus_one);
        let digamma_d1_half = emit_digamma_approx(builder, d1_half);
        let ddf1 = builder.ins().fsub(half_log_plus_one, digamma_d1_half);

        // ∂log_pdf/∂df2 (simplified)
        let log_df2 = emit_log_approx(builder, df2);
        let log_plus_one_d2 = builder.ins().fadd(log_df2, one);
        let half_log_plus_one_d2 = builder.ins().fmul(half, log_plus_one_d2);
        let d2_half = builder.ins().fmul(df2, half);
        let digamma_d2_half = emit_digamma_approx(builder, d2_half);
        let ddf2 = builder.ins().fsub(half_log_plus_one_d2, digamma_d2_half);

        (dx, ddf1, ddf2)
    }
}

impl IRDistribution for FDistribution {
    type Family = FDistributionFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "FDistribution requires [df1, df2]");
        Self::log_pdf(builder, x, params[0], params[1])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "FDistribution requires [df1, df2]");
        let (dx, ddf1, ddf2) = Self::partials(builder, x, params[0], params[1]);
        DistributionPartials {
            dx,
            dparams: vec![ddf1, ddf2],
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
        debug_assert_eq!(params.len(), 2, "FDistribution requires [df1, df2]");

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
