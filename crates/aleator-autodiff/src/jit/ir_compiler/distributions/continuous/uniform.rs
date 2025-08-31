//! Uniform distribution implementation.
//!
//! All Uniform distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::UniformFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Uniform;

impl Uniform {
    /// Compute log probability for Uniform distribution.
    /// Log PDF: -log(b - a) for x in [a, b], -∞ otherwise
    pub fn log_pdf(
        builder: &mut FunctionBuilder<'_>,
        _x: Value, // Value is unused for uniform (constant density)
        low: Value,
        high: Value,
    ) -> Value {
        // -log(high - low)
        let range = builder.ins().fsub(high, low);
        let log_range = emit_log_approx(builder, range);
        builder.ins().fneg(log_range)
    }

    /// Compute all partial derivatives for Uniform distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂low`, ∂`log_pdf/∂high`)
    pub fn partials(builder: &mut FunctionBuilder<'_>, _x: Value, low: Value, high: Value) -> (Value, Value, Value) {
        // ∂log_pdf/∂x = 0 (constant density within bounds)
        let dx = builder.ins().f64const(0.0);

        // ∂log_pdf/∂low = 1/(high - low)
        // ∂log_pdf/∂high = -1/(high - low)
        let range = builder.ins().fsub(high, low);
        let one = builder.ins().f64const(1.0);
        let one_over_range = builder.ins().fdiv(one, range);
        let d_low = one_over_range;
        let d_high = builder.ins().fneg(one_over_range);

        (dx, d_low, d_high)
    }
}

impl IRDistribution for Uniform {
    type Family = UniformFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "Uniform requires [low, high]");
        Self::log_pdf(builder, x, params[0], params[1])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "Uniform requires [low, high]");
        let (dx, d_low, d_high) = Self::partials(builder, x, params[0], params[1]);
        DistributionPartials {
            dx,
            dparams: vec![d_low, d_high],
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
        debug_assert_eq!(params.len(), 2, "Uniform requires [low, high]");

        let partials = Self::compute_partials(builder, x, params);

        // Accumulate gradient for x if needed (though it's 0 for uniform)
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
