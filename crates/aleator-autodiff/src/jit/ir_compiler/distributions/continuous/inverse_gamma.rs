//! Inverse Gamma distribution implementation.
//!
//! All Inverse Gamma distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::InverseGammaFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_log_gamma_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct InverseGamma;

impl InverseGamma {
    /// Compute log probability for Inverse Gamma distribution.
    /// Log PDF: α*log(β) - log(Γ(α)) - (α+1)*log(x) - β/x
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, shape: Value, scale: Value) -> Value {
        // α*log(β) - log(Γ(α)) - (α+1)*log(x) - β/x
        let log_scale = emit_log_approx(builder, scale);
        let shape_log_scale = builder.ins().fmul(shape, log_scale);

        let log_gamma_shape = emit_log_gamma_approx(builder, shape);
        let neg_log_gamma = builder.ins().fneg(log_gamma_shape);

        let one = builder.ins().f64const(1.0);
        let shape_plus_1 = builder.ins().fadd(shape, one);
        let log_x = emit_log_approx(builder, x);
        let neg_shape_plus_1 = builder.ins().fneg(shape_plus_1);
        let term3 = builder.ins().fmul(neg_shape_plus_1, log_x);

        let scale_over_x = builder.ins().fdiv(scale, x);
        let neg_scale_over_x = builder.ins().fneg(scale_over_x);

        let log_prob = builder.ins().fadd(shape_log_scale, neg_log_gamma);
        let log_prob = builder.ins().fadd(log_prob, term3);
        builder.ins().fadd(log_prob, neg_scale_over_x)
    }

    /// Compute all partial derivatives for Inverse Gamma distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂shape`, ∂`log_pdf/∂scale`)
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, shape: Value, scale: Value) -> (Value, Value, Value) {
        let one = builder.ins().f64const(1.0);
        let shape_plus_1 = builder.ins().fadd(shape, one);

        // ∂log_pdf/∂x = -(shape+1)/x + scale/x²
        let neg_shape_plus_1 = builder.ins().fneg(shape_plus_1);
        let term1 = builder.ins().fdiv(neg_shape_plus_1, x);
        let x_sq = builder.ins().fmul(x, x);
        let term2 = builder.ins().fdiv(scale, x_sq);
        let dx = builder.ins().fadd(term1, term2);

        // ∂log_pdf/∂shape = log(scale) - ψ(shape) - log(x)
        let log_scale = emit_log_approx(builder, scale);
        let digamma_shape = emit_digamma_approx(builder, shape);
        let log_x = emit_log_approx(builder, x);
        let d_shape = builder.ins().fsub(log_scale, digamma_shape);
        let d_shape = builder.ins().fsub(d_shape, log_x);

        // ∂log_pdf/∂scale = shape/scale - 1/x
        let shape_over_scale = builder.ins().fdiv(shape, scale);
        let one_over_x = builder.ins().fdiv(one, x);
        let d_scale = builder.ins().fsub(shape_over_scale, one_over_x);

        (dx, d_shape, d_scale)
    }
}

impl IRDistribution for InverseGamma {
    type Family = InverseGammaFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "InverseGamma requires [shape, scale]");
        Self::log_pdf(builder, x, params[0], params[1])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "InverseGamma requires [shape, scale]");
        let (dx, d_shape, d_scale) = Self::partials(builder, x, params[0], params[1]);
        DistributionPartials {
            dx,
            dparams: vec![d_shape, d_scale],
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
        debug_assert_eq!(params.len(), 2, "InverseGamma requires [shape, scale]");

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
