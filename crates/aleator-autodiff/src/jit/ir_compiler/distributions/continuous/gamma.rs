//! Gamma distribution implementation.
//!
//! All Gamma distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::GammaFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_log_gamma_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Gamma;

impl Gamma {
    /// Compute log probability for Gamma distribution.
    /// Log PDF: (α-1)*log(x) - β*x + α*log(β) - log(Γ(α))
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, shape: Value, rate: Value) -> Value {
        // (α-1)*log(x) - β*x + α*log(β) - log(Γ(α))
        let one = builder.ins().f64const(1.0);
        let shape_minus_1 = builder.ins().fsub(shape, one);

        let log_x = emit_log_approx(builder, x);
        let term1 = builder.ins().fmul(shape_minus_1, log_x);

        let term2 = builder.ins().fmul(rate, x);
        let neg_term2 = builder.ins().fneg(term2);

        let log_rate = emit_log_approx(builder, rate);
        let term3 = builder.ins().fmul(shape, log_rate);

        let log_gamma_shape = emit_log_gamma_approx(builder, shape);
        let neg_log_gamma = builder.ins().fneg(log_gamma_shape);

        let log_prob = builder.ins().fadd(term1, neg_term2);
        let log_prob = builder.ins().fadd(log_prob, term3);
        builder.ins().fadd(log_prob, neg_log_gamma)
    }

    /// Compute all partial derivatives for Gamma distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂shape`, ∂`log_pdf/∂rate`)
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, shape: Value, rate: Value) -> (Value, Value, Value) {
        let one = builder.ins().f64const(1.0);
        let shape_minus_1 = builder.ins().fsub(shape, one);

        // ∂log_pdf/∂x = (shape - 1)/x - rate
        let dx_term1 = builder.ins().fdiv(shape_minus_1, x);
        let dx = builder.ins().fsub(dx_term1, rate);

        // ∂log_pdf/∂shape = log(rate) - ψ(shape) + log(x)
        let log_rate = emit_log_approx(builder, rate);
        let digamma_shape = emit_digamma_approx(builder, shape);
        let log_x = emit_log_approx(builder, x);
        let d_shape = builder.ins().fsub(log_rate, digamma_shape);
        let d_shape = builder.ins().fadd(d_shape, log_x);

        // ∂log_pdf/∂rate = shape/rate - x
        let shape_over_rate = builder.ins().fdiv(shape, rate);
        let d_rate = builder.ins().fsub(shape_over_rate, x);

        (dx, d_shape, d_rate)
    }
}

impl IRDistribution for Gamma {
    type Family = GammaFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "Gamma requires [shape, rate]");
        Self::log_pdf(builder, x, params[0], params[1])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "Gamma requires [shape, rate]");
        let (dx, d_shape, d_rate) = Self::partials(builder, x, params[0], params[1]);
        DistributionPartials {
            dx,
            dparams: vec![d_shape, d_rate],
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
        debug_assert_eq!(params.len(), 2, "Gamma requires [shape, rate]");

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
