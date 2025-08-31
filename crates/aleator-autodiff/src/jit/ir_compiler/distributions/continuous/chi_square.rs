//! Chi-square distribution implementation.
//!
//! All Chi-square distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::ChiSquareFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_log_gamma_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct ChiSquare;

impl ChiSquare {
    /// Compute log probability for Chi-square distribution.
    /// Chi-square is a special case of Gamma(k/2, 1/2)
    /// Log PDF: (k/2 - 1)*log(x) - x/2 - k/2*log(2) - log(Γ(k/2))
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, df: Value) -> Value {
        let half = builder.ins().f64const(0.5);
        let shape = builder.ins().fmul(df, half); // k/2
        let rate = half; // 1/2

        // Use Gamma distribution formula with shape=k/2, rate=1/2
        // Gamma log PDF: (α - 1)*log(x) - β*x - log(Γ(α)) + α*log(β)
        let one = builder.ins().f64const(1.0);
        let shape_minus_one = builder.ins().fsub(shape, one);
        let log_x = emit_log_approx(builder, x);
        let term1 = builder.ins().fmul(shape_minus_one, log_x);

        let term2 = builder.ins().fmul(rate, x);
        let neg_term2 = builder.ins().fneg(term2);

        let log_gamma_shape = emit_log_gamma_approx(builder, shape);
        let neg_log_gamma_shape = builder.ins().fneg(log_gamma_shape);

        let log_rate = emit_log_approx(builder, rate);
        let term4 = builder.ins().fmul(shape, log_rate);

        let log_prob = builder.ins().fadd(term1, neg_term2);
        let log_prob = builder.ins().fadd(log_prob, neg_log_gamma_shape);
        builder.ins().fadd(log_prob, term4)
    }

    /// Compute all partial derivatives for Chi-square distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂df`)
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, df: Value) -> (Value, Value) {
        let half = builder.ins().f64const(0.5);
        let one = builder.ins().f64const(1.0);
        let k_over_2 = builder.ins().fmul(df, half);

        // ∂log_pdf/∂x = (k/2 - 1)/x - 1/2
        let k_over_2_minus_1 = builder.ins().fsub(k_over_2, one);
        let term1 = builder.ins().fdiv(k_over_2_minus_1, x);
        let neg_half = builder.ins().f64const(-0.5);
        let dx = builder.ins().fadd(term1, neg_half);

        // ∂log_pdf/∂df = 0.5*(log(x) - log(4) - ψ(k/2))
        let log_x = emit_log_approx(builder, x);
        let four = builder.ins().f64const(4.0);
        let log_four = emit_log_approx(builder, four);
        let digamma_k_over_2 = emit_digamma_approx(builder, k_over_2);
        let term_a = builder.ins().fsub(log_x, log_four);
        let term_b = builder.ins().fsub(term_a, digamma_k_over_2);
        let d_df = builder.ins().fmul(half, term_b);

        (dx, d_df)
    }
}

impl IRDistribution for ChiSquare {
    type Family = ChiSquareFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 1, "ChiSquare requires [df]");
        Self::log_pdf(builder, x, params[0])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 1, "ChiSquare requires [df]");
        let (dx, d_df) = Self::partials(builder, x, params[0]);
        DistributionPartials {
            dx,
            dparams: vec![d_df],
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
        debug_assert_eq!(params.len(), 1, "ChiSquare requires [df]");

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
