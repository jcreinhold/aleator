//! Geometric distribution implementation.
//!
//! All Geometric distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::GeometricFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Geometric;

impl Geometric {
    /// Compute log probability for Geometric distribution.
    /// Log PMF: log(p) + (k-1)*log(1-p) for k = 1, 2, 3, ...
    /// Note: This is the version where k is the number of trials until success
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, p: Value) -> Value {
        let one = builder.ins().f64const(1.0);
        let one_minus_p = builder.ins().fsub(one, p);

        // log p(k | p) = log(p) + (k-1)*log(1-p)
        let log_p = emit_log_approx(builder, p);
        let log_one_minus_p = emit_log_approx(builder, one_minus_p);

        let k_minus_1 = builder.ins().fsub(x, one);
        let term2 = builder.ins().fmul(k_minus_1, log_one_minus_p);

        builder.ins().fadd(log_p, term2)
    }

    /// Compute all partial derivatives for Geometric distribution.
    ///
    /// Returns (∂`log_pmf/∂x`, ∂`log_pmf/∂p`)
    /// Note: For discrete distributions, ∂`log_pmf/∂x` is 0 since x is discrete
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, p: Value) -> (Value, Value) {
        let zero = builder.ins().f64const(0.0);
        let one = builder.ins().f64const(1.0);
        let one_minus_p = builder.ins().fsub(one, p);

        // ∂log_pmf/∂x = 0 for discrete distributions
        let dx = zero;

        // ∂log_pmf/∂p = 1/p - (k-1)/(1-p)
        let one_over_p = builder.ins().fdiv(one, p);
        let k_minus_1 = builder.ins().fsub(x, one);
        let k_minus_1_over_one_minus_p = builder.ins().fdiv(k_minus_1, one_minus_p);
        let d_p = builder.ins().fsub(one_over_p, k_minus_1_over_one_minus_p);

        (dx, d_p)
    }
}

impl IRDistribution for Geometric {
    type Family = GeometricFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 1, "Geometric requires [p]");
        Self::log_pdf(builder, x, params[0])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 1, "Geometric requires [p]");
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
        debug_assert_eq!(params.len(), 1, "Geometric requires [p]");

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
