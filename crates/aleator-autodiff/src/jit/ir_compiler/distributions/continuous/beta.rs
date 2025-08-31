//! Beta distribution implementation.
//!
//! All Beta distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::BetaFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_log_gamma_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Beta;

impl Beta {
    /// Compute log probability for Beta distribution.
    /// Log PDF: (α-1)*log(x) + (β-1)*log(1-x) - log(B(α,β))
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, alpha: Value, beta: Value) -> Value {
        let one = builder.ins().f64const(1.0);
        let epsilon = builder.ins().f64const(1e-10);

        // Clamp x to avoid numerical issues at boundaries
        let clamped_x = builder.ins().fmax(x, epsilon);
        let one_minus_epsilon = builder.ins().f64const(1.0 - 1e-10);
        let clamped_x = builder.ins().fmin(clamped_x, one_minus_epsilon);

        // (α-1)*log(x)
        let alpha_minus_1 = builder.ins().fsub(alpha, one);
        let log_x = emit_log_approx(builder, clamped_x);
        let term1 = builder.ins().fmul(alpha_minus_1, log_x);

        // (β-1)*log(1-x)
        let beta_minus_1 = builder.ins().fsub(beta, one);
        let one_minus_x = builder.ins().fsub(one, clamped_x);
        let log_one_minus = emit_log_approx(builder, one_minus_x);
        let term2 = builder.ins().fmul(beta_minus_1, log_one_minus);

        // -log(B(α,β)) where B(α,β) = Γ(α)Γ(β)/Γ(α+β)
        // log(B(α,β)) = log(Γ(α)) + log(Γ(β)) - log(Γ(α+β))
        let log_gamma_alpha = emit_log_gamma_approx(builder, alpha);
        let log_gamma_beta = emit_log_gamma_approx(builder, beta);
        let alpha_plus_beta = builder.ins().fadd(alpha, beta);
        let log_gamma_sum = emit_log_gamma_approx(builder, alpha_plus_beta);
        let log_beta = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
        let log_beta = builder.ins().fsub(log_beta, log_gamma_sum);
        let neg_log_beta = builder.ins().fneg(log_beta);

        let log_prob = builder.ins().fadd(term1, term2);
        builder.ins().fadd(log_prob, neg_log_beta)
    }

    /// Compute all partial derivatives for Beta distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂alpha`, ∂`log_pdf/∂beta`)
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, alpha: Value, beta: Value) -> (Value, Value, Value) {
        let one = builder.ins().f64const(1.0);
        let epsilon = builder.ins().f64const(1e-10);

        // Clamp x for stable gradient computation
        let clamped_x = builder.ins().fmax(x, epsilon);
        let one_minus_epsilon = builder.ins().f64const(1.0 - 1e-10);
        let clamped_x = builder.ins().fmin(clamped_x, one_minus_epsilon);

        // ∂log_pdf/∂x = (alpha - 1)/x - (beta - 1)/(1 - x)
        let alpha_minus_1 = builder.ins().fsub(alpha, one);
        let beta_minus_1 = builder.ins().fsub(beta, one);
        let one_minus_x = builder.ins().fsub(one, clamped_x);
        let term1 = builder.ins().fdiv(alpha_minus_1, clamped_x);
        let term2 = builder.ins().fdiv(beta_minus_1, one_minus_x);
        let partial_x = builder.ins().fsub(term1, term2);

        // ∂log_pdf/∂alpha = log(x) - ψ(alpha) + ψ(alpha + beta)
        let log_x = emit_log_approx(builder, clamped_x);
        let digamma_alpha = emit_digamma_approx(builder, alpha);
        let alpha_plus_beta = builder.ins().fadd(alpha, beta);
        let digamma_sum = emit_digamma_approx(builder, alpha_plus_beta);
        let partial_alpha = builder.ins().fsub(log_x, digamma_alpha);
        let partial_alpha = builder.ins().fadd(partial_alpha, digamma_sum);

        // ∂log_pdf/∂beta = log(1-x) - ψ(beta) + ψ(alpha + beta)
        let log_one_minus = emit_log_approx(builder, one_minus_x);
        let digamma_beta = emit_digamma_approx(builder, beta);
        let partial_beta = builder.ins().fsub(log_one_minus, digamma_beta);
        let partial_beta = builder.ins().fadd(partial_beta, digamma_sum);

        (partial_x, partial_alpha, partial_beta)
    }
}

impl IRDistribution for Beta {
    type Family = BetaFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "Beta requires [alpha, beta]");
        let alpha = params[0];
        let beta = params[1];
        Self::log_pdf(builder, x, alpha, beta)
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "Beta requires [alpha, beta]");
        let alpha = params[0];
        let beta = params[1];

        let (dx, dalpha, dbeta) = Self::partials(builder, x, alpha, beta);

        DistributionPartials {
            dx,
            dparams: vec![dalpha, dbeta],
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
        debug_assert_eq!(params.len(), 2, "Beta requires [alpha, beta]");

        let partials = Self::compute_partials(builder, x, params);

        // Accumulate gradient for x if it's a parameter
        if let Some(id) = x_id {
            let scaled_grad = emit_chain_rule_product(builder, grad, partials.dx);
            accumulate_gradient(node_grads, id, scaled_grad, builder);
        }

        // Accumulate gradients for distribution parameters
        for (param_id, param_grad) in param_ids.iter().zip(&partials.dparams) {
            let scaled_grad = emit_chain_rule_product(builder, grad, *param_grad);
            accumulate_gradient(node_grads, *param_id, scaled_grad, builder);
        }
    }
}
