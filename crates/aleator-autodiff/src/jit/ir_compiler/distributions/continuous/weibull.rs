//! Weibull distribution implementation.
//!
//! All Weibull distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::WeibullFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::math::emit_exp_approx;
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Weibull;

impl Weibull {
    /// Compute log probability for Weibull distribution.
    /// Log PDF: log(k/λ) + (k-1)*log(x/λ) - (x/λ)^k
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, shape: Value, scale: Value) -> Value {
        let k_over_lambda = builder.ins().fdiv(shape, scale);
        let log_k_over_lambda = emit_log_approx(builder, k_over_lambda);

        let x_over_lambda = builder.ins().fdiv(x, scale);
        let log_x_over_lambda = emit_log_approx(builder, x_over_lambda);
        let one = builder.ins().f64const(1.0);
        let k_minus_1 = builder.ins().fsub(shape, one);
        let term2 = builder.ins().fmul(k_minus_1, log_x_over_lambda);

        // (x/λ)^k using x^y = exp(y * log(x))
        let k_times_log = builder.ins().fmul(shape, log_x_over_lambda);
        let x_over_lambda_pow_k = emit_exp_approx(builder, k_times_log);
        let neg_term3 = builder.ins().fneg(x_over_lambda_pow_k);

        let log_prob = builder.ins().fadd(log_k_over_lambda, term2);
        builder.ins().fadd(log_prob, neg_term3)
    }

    /// Compute all partial derivatives for Weibull distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂shape`, ∂`log_pdf/∂scale`)
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, shape: Value, scale: Value) -> (Value, Value, Value) {
        let x_over_lambda = builder.ins().fdiv(x, scale);
        let log_x_over_lambda = emit_log_approx(builder, x_over_lambda);
        let one = builder.ins().f64const(1.0);

        // ∂log_pdf/∂x = (k-1)/x - k*(x/λ)^(k-1)/λ
        let k_minus_1 = builder.ins().fsub(shape, one);
        let term1 = builder.ins().fdiv(k_minus_1, x);

        let k_minus_1_times_log = builder.ins().fmul(k_minus_1, log_x_over_lambda);
        let x_over_lambda_pow_k_minus_1 = emit_exp_approx(builder, k_minus_1_times_log);
        let k_times_pow = builder.ins().fmul(shape, x_over_lambda_pow_k_minus_1);
        let term2 = builder.ins().fdiv(k_times_pow, scale);
        let neg_term2 = builder.ins().fneg(term2);
        let dx = builder.ins().fadd(term1, neg_term2);

        // ∂log_pdf/∂k = 1/k + log(x/λ) - (x/λ)^k * log(x/λ)
        let one_over_k = builder.ins().fdiv(one, shape);
        let k_times_log = builder.ins().fmul(shape, log_x_over_lambda);
        let x_over_lambda_pow_k = emit_exp_approx(builder, k_times_log);
        let pow_times_log = builder.ins().fmul(x_over_lambda_pow_k, log_x_over_lambda);
        let dshape = builder.ins().fadd(one_over_k, log_x_over_lambda);
        let dshape = builder.ins().fsub(dshape, pow_times_log);

        // ∂log_pdf/∂λ = -k/λ * (1 - (k-1)*x/(k*λ) + (x/λ)^k)
        let neg_k = builder.ins().fneg(shape);
        let neg_k_over_lambda = builder.ins().fdiv(neg_k, scale);
        let k_minus_1_times_x = builder.ins().fmul(k_minus_1, x);
        let k_times_lambda = builder.ins().fmul(shape, scale);
        let middle_term = builder.ins().fdiv(k_minus_1_times_x, k_times_lambda);
        let bracket = builder.ins().fsub(one, middle_term);
        let bracket = builder.ins().fadd(bracket, x_over_lambda_pow_k);
        let dscale = builder.ins().fmul(neg_k_over_lambda, bracket);

        (dx, dshape, dscale)
    }
}

impl IRDistribution for Weibull {
    type Family = WeibullFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "Weibull requires [shape, scale]");
        Self::log_pdf(builder, x, params[0], params[1])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "Weibull requires [shape, scale]");
        let (dx, dshape, dscale) = Self::partials(builder, x, params[0], params[1]);
        DistributionPartials {
            dx,
            dparams: vec![dshape, dscale],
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
        debug_assert_eq!(params.len(), 2, "Weibull requires [shape, scale]");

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
