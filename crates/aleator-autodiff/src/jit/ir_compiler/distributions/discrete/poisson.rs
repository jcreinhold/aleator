//! Poisson distribution implementation.
//!
//! All Poisson distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::PoissonFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::math::emit_log_gamma_approx;
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Poisson;

impl Poisson {
    /// Compute log probability for Poisson distribution.
    /// Log PMF: k*log(λ) - λ - log(k!)
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, lambda: Value) -> Value {
        // k*log(λ) - λ - log(k!)
        let log_lambda = emit_log_approx(builder, lambda);
        let k_log_lambda = builder.ins().fmul(x, log_lambda);

        let neg_lambda = builder.ins().fneg(lambda);

        // log(k!) = log(Γ(k+1))
        let one = builder.ins().f64const(1.0);
        let k_plus_1 = builder.ins().fadd(x, one);
        let log_factorial = emit_log_gamma_approx(builder, k_plus_1);
        let neg_log_factorial = builder.ins().fneg(log_factorial);

        let log_prob = builder.ins().fadd(k_log_lambda, neg_lambda);
        builder.ins().fadd(log_prob, neg_log_factorial)
    }

    /// Compute all partial derivatives for Poisson distribution.
    ///
    /// Returns (∂`log_pmf/∂x`, ∂`log_pmf/∂lambda`)
    /// Note: For discrete distributions, ∂`log_pmf/∂x` is 0 since x is discrete
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, lambda: Value) -> (Value, Value) {
        let zero = builder.ins().f64const(0.0);
        let one = builder.ins().f64const(1.0);

        // ∂log_pmf/∂x = 0 for discrete distributions
        let dx = zero;

        // ∂log_pmf/∂lambda = k/lambda - 1
        let k_over_lambda = builder.ins().fdiv(x, lambda);
        let d_lambda = builder.ins().fsub(k_over_lambda, one);

        (dx, d_lambda)
    }
}

impl IRDistribution for Poisson {
    type Family = PoissonFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 1, "Poisson requires [lambda]");
        Self::log_pdf(builder, x, params[0])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 1, "Poisson requires [lambda]");
        let (dx, d_lambda) = Self::partials(builder, x, params[0]);
        DistributionPartials {
            dx,
            dparams: vec![d_lambda],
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
        debug_assert_eq!(params.len(), 1, "Poisson requires [lambda]");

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
