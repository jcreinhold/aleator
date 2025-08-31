//! Negative Binomial distribution implementation.
//!
//! All Negative Binomial distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::NegativeBinomialFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_log_gamma_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct NegativeBinomial;

impl NegativeBinomial {
    /// Compute log probability for Negative Binomial distribution.
    /// Log PMF: log(C(k+r-1, k)) + r*log(p) + k*log(1-p)
    /// where C(n,k) is the binomial coefficient
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, r: Value, p: Value) -> Value {
        let one = builder.ins().f64const(1.0);

        // Compute log binomial coefficient C(k+r-1, k)
        // = log(Γ(k+r)) - log(Γ(k+1)) - log(Γ(r))
        let k_plus_r = builder.ins().fadd(x, r);
        let k_plus_1 = builder.ins().fadd(x, one);

        let log_gamma_k_plus_r = emit_log_gamma_approx(builder, k_plus_r);
        let log_gamma_k_plus_1 = emit_log_gamma_approx(builder, k_plus_1);
        let log_gamma_r = emit_log_gamma_approx(builder, r);

        let log_binom_coeff = builder.ins().fsub(log_gamma_k_plus_r, log_gamma_k_plus_1);
        let log_binom_coeff = builder.ins().fsub(log_binom_coeff, log_gamma_r);

        // r*log(p) + k*log(1-p)
        let log_p = emit_log_approx(builder, p);
        let one_minus_p = builder.ins().fsub(one, p);
        let log_one_minus_p = emit_log_approx(builder, one_minus_p);

        let r_log_p = builder.ins().fmul(r, log_p);
        let k_log_one_minus_p = builder.ins().fmul(x, log_one_minus_p);

        let log_prob = builder.ins().fadd(log_binom_coeff, r_log_p);
        builder.ins().fadd(log_prob, k_log_one_minus_p)
    }

    /// Compute all partial derivatives for Negative Binomial distribution.
    ///
    /// Returns (∂`log_pmf/∂x`, ∂`log_pmf/∂r`, ∂`log_pmf/∂p`)
    /// Note: For discrete distributions, ∂`log_pmf/∂x` is 0 since x is discrete
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, r: Value, p: Value) -> (Value, Value, Value) {
        let zero = builder.ins().f64const(0.0);
        let one = builder.ins().f64const(1.0);

        // ∂log_pmf/∂x = 0 for discrete distributions
        let dx = zero;

        // ∂log_pmf/∂r = ψ(r+k) - ψ(r) + log(p)
        let r_plus_k = builder.ins().fadd(r, x);
        let digamma_r_plus_k = emit_digamma_approx(builder, r_plus_k);
        let digamma_r = emit_digamma_approx(builder, r);
        let log_p = emit_log_approx(builder, p);
        let dr = builder.ins().fsub(digamma_r_plus_k, digamma_r);
        let dr = builder.ins().fadd(dr, log_p);

        // ∂log_pmf/∂p = r/p - k/(1-p)
        let one_minus_p = builder.ins().fsub(one, p);
        let r_over_p = builder.ins().fdiv(r, p);
        let k_over_one_minus_p = builder.ins().fdiv(x, one_minus_p);
        let dp = builder.ins().fsub(r_over_p, k_over_one_minus_p);

        (dx, dr, dp)
    }
}

impl IRDistribution for NegativeBinomial {
    type Family = NegativeBinomialFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "NegativeBinomial requires [r, p]");
        Self::log_pdf(builder, x, params[0], params[1])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "NegativeBinomial requires [r, p]");
        let (dx, dr, dp) = Self::partials(builder, x, params[0], params[1]);
        DistributionPartials {
            dx,
            dparams: vec![dr, dp],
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
        debug_assert_eq!(params.len(), 2, "NegativeBinomial requires [r, p]");

        let partials = Self::compute_partials(builder, x, params);

        // Accumulate gradient for x if needed (though it's 0 for discrete)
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
