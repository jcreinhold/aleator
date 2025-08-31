//! Discrete Uniform distribution implementation.
//!
//! All Discrete Uniform distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::DiscreteUniformFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct DiscreteUniform;

impl DiscreteUniform {
    /// Compute log probability for Discrete Uniform distribution.
    /// Log PMF: -log(b - a + 1) for x ∈ {a, a+1, ..., b}
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, _x: Value, low: Value, high: Value) -> Value {
        // For discrete uniform, all values in range have equal probability
        let one = builder.ins().f64const(1.0);
        let range = builder.ins().fsub(high, low);
        let range_plus_one = builder.ins().fadd(range, one);
        let log_range = emit_log_approx(builder, range_plus_one);
        builder.ins().fneg(log_range)
    }

    /// Compute all partial derivatives for Discrete Uniform distribution.
    ///
    /// Returns (∂`log_pmf/∂x`, ∂`log_pmf/∂low`, ∂`log_pmf/∂high`)
    /// Note: For discrete distributions, ∂`log_pmf/∂x` is 0 since x is discrete
    pub fn partials(builder: &mut FunctionBuilder<'_>, _x: Value, low: Value, high: Value) -> (Value, Value, Value) {
        let zero = builder.ins().f64const(0.0);
        let one = builder.ins().f64const(1.0);

        // ∂log_pmf/∂x = 0 for discrete distributions
        let dx = zero;

        // For discrete uniform, the log-pmf is -log(high - low + 1)
        // ∂log_pmf/∂low = 1/(high - low + 1)
        // ∂log_pmf/∂high = -1/(high - low + 1)
        let range = builder.ins().fsub(high, low);
        let range_plus_1 = builder.ins().fadd(range, one);
        let one_over_range = builder.ins().fdiv(one, range_plus_1);
        let dlow = one_over_range;
        let dhigh = builder.ins().fneg(one_over_range);

        (dx, dlow, dhigh)
    }
}

impl IRDistribution for DiscreteUniform {
    type Family = DiscreteUniformFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "DiscreteUniform requires [low, high]");
        Self::log_pdf(builder, x, params[0], params[1])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "DiscreteUniform requires [low, high]");
        let (dx, dlow, dhigh) = Self::partials(builder, x, params[0], params[1]);
        DistributionPartials {
            dx,
            dparams: vec![dlow, dhigh],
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
        debug_assert_eq!(params.len(), 2, "DiscreteUniform requires [low, high]");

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
