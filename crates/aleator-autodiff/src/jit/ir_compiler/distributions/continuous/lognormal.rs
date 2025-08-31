//! Lognormal distribution implementation.
//!
//! All Lognormal distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::LognormalFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Lognormal;

impl Lognormal {
    /// Compute log probability for Lognormal distribution.
    /// If X ~ Lognormal(μ, σ), then log(X) ~ Normal(μ, σ)
    /// Log PDF: -log(x) - log(σ) - 0.5*log(2π) - 0.5*((log(x) - μ)/σ)²
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, mu: Value, sigma: Value) -> Value {
        // -log(x) - log(σ) - 0.5*log(2π) - 0.5*((log(x) - μ)/σ)²
        let log_x = emit_log_approx(builder, x);
        let neg_log_x = builder.ins().fneg(log_x);

        let log_sigma = emit_log_approx(builder, sigma);
        let neg_log_sigma = builder.ins().fneg(log_sigma);

        let two_pi = builder.ins().f64const(2.0 * std::f64::consts::PI);
        let log_2pi = emit_log_approx(builder, two_pi);
        let neg_half = builder.ins().f64const(-0.5);
        let term3 = builder.ins().fmul(neg_half, log_2pi);

        let diff = builder.ins().fsub(log_x, mu);
        let normalized = builder.ins().fdiv(diff, sigma);
        let normalized_sq = builder.ins().fmul(normalized, normalized);
        let term4 = builder.ins().fmul(neg_half, normalized_sq);

        let log_prob = builder.ins().fadd(neg_log_x, neg_log_sigma);
        let log_prob = builder.ins().fadd(log_prob, term3);
        builder.ins().fadd(log_prob, term4)
    }

    /// Compute all partial derivatives for Lognormal distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂mu`, ∂`log_pdf/∂sigma`)
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, mu: Value, sigma: Value) -> (Value, Value, Value) {
        let one = builder.ins().f64const(1.0);

        // ∂log_pdf/∂x = -1/x - (log(x) - μ) / (x * σ²)
        let inv_x = builder.ins().fdiv(one, x);
        let neg_inv_x = builder.ins().fneg(inv_x);

        let log_x = emit_log_approx(builder, x);
        let diff = builder.ins().fsub(log_x, mu);
        let sigma_sq = builder.ins().fmul(sigma, sigma);
        let x_sigma_sq = builder.ins().fmul(x, sigma_sq);
        let term2 = builder.ins().fdiv(diff, x_sigma_sq);
        let neg_term2 = builder.ins().fneg(term2);

        let partial_x = builder.ins().fadd(neg_inv_x, neg_term2);

        // ∂log_pdf/∂mu = (log(x) - μ) / σ²
        let partial_mu = builder.ins().fdiv(diff, sigma_sq);

        // ∂log_pdf/∂sigma = ((log(x) - μ)² / σ³) - 1/σ
        let diff_sq = builder.ins().fmul(diff, diff);
        let sigma_cubed = builder.ins().fmul(sigma_sq, sigma);
        let term1 = builder.ins().fdiv(diff_sq, sigma_cubed);
        let inv_sigma = builder.ins().fdiv(one, sigma);
        let partial_sigma = builder.ins().fsub(term1, inv_sigma);

        (partial_x, partial_mu, partial_sigma)
    }
}

impl IRDistribution for Lognormal {
    type Family = LognormalFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "Lognormal requires [mu, sigma]");
        let mu = params[0];
        let sigma = params[1];
        Self::log_pdf(builder, x, mu, sigma)
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "Lognormal requires [mu, sigma]");
        let mu = params[0];
        let sigma = params[1];

        let (dx, dmu, dsigma) = Self::partials(builder, x, mu, sigma);

        DistributionPartials {
            dx,
            dparams: vec![dmu, dsigma],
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
        debug_assert_eq!(params.len(), 2, "Lognormal requires [mu, sigma]");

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
