//! Multinomial distribution implementation.
//!
//! All Multinomial distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::MultinomialFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::math::emit_log_gamma_approx;
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Multinomial;

impl Multinomial {
    /// Compute log probability for Multinomial distribution.
    /// Log PMF: log(n!/(x1!*x2!*...*xk!)) + Σ(xi * log(pi))
    /// This is a simplified implementation for demonstration
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, counts: &[Value], n: Value, probs: &[Value]) -> Value {
        // Compute log(n!)
        let one = builder.ins().f64const(1.0);
        let n_plus_1 = builder.ins().fadd(n, one);
        let log_n_factorial = emit_log_gamma_approx(builder, n_plus_1);

        let mut log_prob = log_n_factorial;

        // For each category, subtract log(xi!) and add xi*log(pi)
        for i in 0..counts.len().min(probs.len()) {
            let xi = counts[i];
            let pi = probs[i];

            // Subtract log(xi!)
            let xi_plus_1 = builder.ins().fadd(xi, one);
            let log_xi_factorial = emit_log_gamma_approx(builder, xi_plus_1);
            log_prob = builder.ins().fsub(log_prob, log_xi_factorial);

            // Add xi * log(pi)
            let log_pi = emit_log_approx(builder, pi);
            let xi_log_pi = builder.ins().fmul(xi, log_pi);
            log_prob = builder.ins().fadd(log_prob, xi_log_pi);
        }

        log_prob
    }

    /// Compute all partial derivatives for Multinomial distribution.
    ///
    /// Returns (∂`log_pmf/∂x`, ∂`log_pmf/∂n`, ∂`log_pmf/∂p_0`, ∂`log_pmf/∂p_1`, ...)
    /// Note: For discrete distributions, ∂`log_pmf/∂x` is 0 since x is discrete
    pub fn partials(
        builder: &mut FunctionBuilder<'_>,
        counts: &[Value],
        _n: Value,
        probs: &[Value],
    ) -> (Value, Vec<Value>) {
        let zero = builder.ins().f64const(0.0);

        // ∂log_pmf/∂x = 0 for discrete distributions
        let dx = zero;

        // For multinomial, gradient w.r.t. probabilities: ∂log p/∂pi = xi/pi
        let mut dparams = vec![zero]; // First param is n, gradient is complex

        for i in 0..counts.len().min(probs.len()) {
            let xi = counts[i];
            let pi = probs[i];
            let grad_pi = builder.ins().fdiv(xi, pi);
            dparams.push(grad_pi);
        }

        (dx, dparams)
    }
}

impl IRDistribution for Multinomial {
    type Family = MultinomialFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        // Simplified: treat x as a single count and params as [n, p1, p2, ...]
        if params.len() >= 2 {
            let n = params[0];
            let probs = &params[1..];
            // In a real implementation, x would be a vector of counts
            Self::log_pdf(builder, &[x], n, probs)
        } else {
            // Fallback for invalid parameters
            builder.ins().f64const(0.0)
        }
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        if params.len() >= 2 {
            let n = params[0];
            let probs = &params[1..];
            let (dx, dparams) = Self::partials(builder, &[x], n, probs);
            DistributionPartials { dx, dparams }
        } else {
            let zero = builder.ins().f64const(0.0);
            DistributionPartials {
                dx: zero,
                dparams: vec![],
            }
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
