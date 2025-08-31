//! Binomial distribution implementation.
//!
//! All Binomial distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::BinomialFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_log_gamma_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Binomial;

impl Binomial {
    /// Compute log probability for Binomial distribution.
    /// Log PMF: log(C(n,k)) + k*log(p) + (n-k)*log(1-p)
    /// where C(n,k) = n!/(k!(n-k)!) = `exp(log_gamma(n+1)` - `log_gamma(k+1)` - log_gamma(n-k+1))
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, n: Value, p: Value) -> Value {
        let one = builder.ins().f64const(1.0);

        // Compute log binomial coefficient using log gamma
        let n_plus_1 = builder.ins().fadd(n, one);
        let k_plus_1 = builder.ins().fadd(x, one);
        let n_minus_k = builder.ins().fsub(n, x);
        let n_minus_k_plus_1 = builder.ins().fadd(n_minus_k, one);

        let log_gamma_n_plus_1 = emit_log_gamma_approx(builder, n_plus_1);
        let log_gamma_k_plus_1 = emit_log_gamma_approx(builder, k_plus_1);
        let log_gamma_n_minus_k_plus_1 = emit_log_gamma_approx(builder, n_minus_k_plus_1);

        let log_binom_coeff = builder.ins().fsub(log_gamma_n_plus_1, log_gamma_k_plus_1);
        let log_binom_coeff = builder.ins().fsub(log_binom_coeff, log_gamma_n_minus_k_plus_1);

        // k*log(p) + (n-k)*log(1-p)
        let log_p = emit_log_approx(builder, p);
        let one_minus_p = builder.ins().fsub(one, p);
        let log_one_minus_p = emit_log_approx(builder, one_minus_p);

        let k_log_p = builder.ins().fmul(x, log_p);
        let n_minus_k_log_one_minus_p = builder.ins().fmul(n_minus_k, log_one_minus_p);

        let log_prob = builder.ins().fadd(log_binom_coeff, k_log_p);
        builder.ins().fadd(log_prob, n_minus_k_log_one_minus_p)
    }

    /// Compute all partial derivatives for Binomial distribution.
    ///
    /// Returns (∂`log_pmf/∂x`, ∂`log_pmf/∂n`, ∂`log_pmf/∂p`)
    /// Note: For discrete distributions, ∂`log_pmf/∂x` is 0 since x is discrete
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, n: Value, p: Value) -> (Value, Value, Value) {
        let zero = builder.ins().f64const(0.0);
        let one = builder.ins().f64const(1.0);

        // ∂log_pmf/∂x = 0 for discrete distributions
        let dx = zero;

        // ∂log_pmf/∂n (simplified using digamma approximation)
        let n_plus_1 = builder.ins().fadd(n, one);
        let n_minus_k_plus_1 = builder.ins().fsub(n_plus_1, x);
        let digamma_n_plus_1 = emit_digamma_approx(builder, n_plus_1);
        let digamma_n_minus_k_plus_1 = emit_digamma_approx(builder, n_minus_k_plus_1);
        let one_minus_p = builder.ins().fsub(one, p);
        let log_one_minus_p = emit_log_approx(builder, one_minus_p);
        let dn = builder.ins().fsub(digamma_n_plus_1, digamma_n_minus_k_plus_1);
        let dn = builder.ins().fadd(dn, log_one_minus_p);

        // ∂log_pmf/∂p = k/p - (n-k)/(1-p)
        let k_over_p = builder.ins().fdiv(x, p);
        let n_minus_k = builder.ins().fsub(n, x);
        let n_minus_k_over_one_minus_p = builder.ins().fdiv(n_minus_k, one_minus_p);
        let dp = builder.ins().fsub(k_over_p, n_minus_k_over_one_minus_p);

        (dx, dn, dp)
    }
}

impl IRDistribution for Binomial {
    type Family = BinomialFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "Binomial requires [n, p]");
        Self::log_pdf(builder, x, params[0], params[1])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "Binomial requires [n, p]");
        let (dx, dn, dp) = Self::partials(builder, x, params[0], params[1]);
        DistributionPartials {
            dx,
            dparams: vec![dn, dp],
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
        debug_assert_eq!(params.len(), 2, "Binomial requires [n, p]");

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
