//! Normal (Gaussian) distribution implementation.
//!
//! # Why This Design
//!
//! We keep all Normal distribution operations in one file to ensure
//! complete implementation and maintain locality of related code.
//! This prevents the partial implementations that occurred with
//! the previous horizontal architecture.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::NormalFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Normal;

impl Normal {
    /// Compute log probability for Normal distribution.
    /// Log PDF: -0.5*log(2π) - log(σ) - 0.5*((x-μ)/σ)²
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, mean: Value, std: Value) -> Value {
        // -0.5 * log(2π) - log(σ) - 0.5 * ((x - μ) / σ)²
        let two_pi = builder.ins().f64const(2.0 * std::f64::consts::PI);
        let log_2pi = emit_log_approx(builder, two_pi);
        let neg_half = builder.ins().f64const(-0.5);

        let term1 = builder.ins().fmul(neg_half, log_2pi);

        let log_std = emit_log_approx(builder, std);
        let neg_log_std = builder.ins().fneg(log_std);

        let diff = builder.ins().fsub(x, mean);
        let normalized = builder.ins().fdiv(diff, std);
        let normalized_sq = builder.ins().fmul(normalized, normalized);
        let term3 = builder.ins().fmul(neg_half, normalized_sq);

        let log_prob = builder.ins().fadd(term1, neg_log_std);
        builder.ins().fadd(log_prob, term3)
    }

    /// Compute all partial derivatives for Normal distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂mean`, ∂`log_pdf/∂std`)
    pub fn partials(builder: &mut FunctionBuilder<'_>, x: Value, mean: Value, std: Value) -> (Value, Value, Value) {
        let diff = builder.ins().fsub(x, mean);
        let std_sq = builder.ins().fmul(std, std);

        // ∂log_pdf/∂x = -(x - μ) / σ²
        let dx = builder.ins().fdiv(diff, std_sq);
        let dx = builder.ins().fneg(dx);

        // ∂log_pdf/∂mean = (x - μ) / σ²
        let d_mean = builder.ins().fdiv(diff, std_sq);

        // ∂log_pdf/∂std = ((x - μ)² / σ³) - 1/σ
        let diff_sq = builder.ins().fmul(diff, diff);
        let std_cubed = builder.ins().fmul(std_sq, std);
        let term1 = builder.ins().fdiv(diff_sq, std_cubed);
        let one = builder.ins().f64const(1.0);
        let term2 = builder.ins().fdiv(one, std);
        let d_std = builder.ins().fsub(term1, term2);

        (dx, d_mean, d_std)
    }
}

impl IRDistribution for Normal {
    /// Normal distribution in JIT layer uses the same `NormalFamily` as API layer.
    /// This ensures type-safe correspondence between layers.
    type Family = NormalFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "Normal requires [mean, std]");
        Self::log_pdf(builder, x, params[0], params[1])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "Normal requires [mean, std]");
        let (dx, d_mean, d_std) = Self::partials(builder, x, params[0], params[1]);
        DistributionPartials {
            dx,
            dparams: vec![d_mean, d_std],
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
        debug_assert_eq!(params.len(), 2, "Normal requires [mean, std]");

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
