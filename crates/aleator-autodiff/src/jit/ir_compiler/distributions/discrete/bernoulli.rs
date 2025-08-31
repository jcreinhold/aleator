//! Bernoulli distribution implementation.
//!
//! All Bernoulli distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::BernoulliFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Bernoulli;

impl Bernoulli {
    /// Compute log probability for Bernoulli distribution.
    /// Log PMF: x*log(p) + (1-x)*log(1-p)
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, p: Value) -> Value {
        let one = builder.ins().f64const(1.0);
        let one_minus_p = builder.ins().fsub(one, p);

        // log p(x | p) = x * log(p) + (1 - x) * log(1 - p)
        let log_p = emit_log_approx(builder, p);
        let log_one_minus_p = emit_log_approx(builder, one_minus_p);

        let x_log_p = builder.ins().fmul(x, log_p);
        let one_minus_x = builder.ins().fsub(one, x);
        let one_minus_x_log_one_minus_p = builder.ins().fmul(one_minus_x, log_one_minus_p);

        builder.ins().fadd(x_log_p, one_minus_x_log_one_minus_p)
    }

    /// Compute all partial derivatives for Bernoulli distribution.
    ///
    /// Returns (∂`log_pmf/∂x`, ∂`log_pmf/∂p`)
    /// Note: For discrete distributions, ∂`log_pmf/∂x` is 0 since x is discrete
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, p: Value) -> (Value, Value) {
        let one = builder.ins().f64const(1.0);
        let zero = builder.ins().f64const(0.0);

        // ∂log_pmf/∂x = 0 for discrete distributions
        let dx = zero;

        // ∂log_pmf/∂p = x/p - (1-x)/(1-p)
        let one_minus_x = builder.ins().fsub(one, x);
        let one_minus_p = builder.ins().fsub(one, p);
        let x_over_p = builder.ins().fdiv(x, p);
        let one_minus_x_over_one_minus_p = builder.ins().fdiv(one_minus_x, one_minus_p);
        let d_p = builder.ins().fsub(x_over_p, one_minus_x_over_one_minus_p);

        (dx, d_p)
    }
}

impl IRDistribution for Bernoulli {
    type Family = BernoulliFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 1, "Bernoulli requires [p]");
        Self::log_pdf(builder, x, params[0])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 1, "Bernoulli requires [p]");
        let (dx, d_p) = Self::partials(builder, x, params[0]);
        DistributionPartials { dx, dparams: vec![d_p] }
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
        debug_assert_eq!(params.len(), 1, "Bernoulli requires [p]");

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
