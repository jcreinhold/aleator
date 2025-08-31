//! Laplace distribution implementation.
//!
//! All Laplace distribution operations in one file for complete implementation
//! and prevention of partial implementations.

use cranelift::prelude::*;
use fxhash::FxHashMap;

use crate::infrastructure::distributions::LaplaceFamily;
use crate::infrastructure::ir::ExprId;
use crate::jit::ir_compiler::distributions::{DistributionPartials, IRDistribution, emit_log_approx};
use crate::jit::ir_compiler::reverse_mode::accumulate::{accumulate_gradient, emit_chain_rule_product};

pub struct Laplace;

impl Laplace {
    /// Compute log probability for Laplace distribution.
    /// Log PDF: -log(2b) - |x - μ| / b
    pub fn log_pdf(builder: &mut FunctionBuilder<'_>, x: Value, location: Value, scale: Value) -> Value {
        // -log(2b) - |x - μ| / b
        let two = builder.ins().f64const(2.0);
        let two_b = builder.ins().fmul(two, scale);
        let log_2b = emit_log_approx(builder, two_b);
        let neg_log_2b = builder.ins().fneg(log_2b);

        let diff = builder.ins().fsub(x, location);
        let abs_diff = builder.ins().fabs(diff);
        let abs_diff_over_b = builder.ins().fdiv(abs_diff, scale);
        let neg_abs_diff_over_b = builder.ins().fneg(abs_diff_over_b);

        builder.ins().fadd(neg_log_2b, neg_abs_diff_over_b)
    }

    /// Compute all partial derivatives for Laplace distribution.
    ///
    /// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂location`, ∂`log_pdf/∂scale`)
    pub fn partials(
        builder: &mut FunctionBuilder<'_>,
        x: Value,
        location: Value,
        scale: Value,
    ) -> (Value, Value, Value) {
        let diff = builder.ins().fsub(x, location);

        // Sign of (x - μ)
        let zero = builder.ins().f64const(0.0);
        let is_positive = builder.ins().fcmp(FloatCC::GreaterThan, diff, zero);
        let one = builder.ins().f64const(1.0);
        let neg_one = builder.ins().f64const(-1.0);
        let sign = builder.ins().select(is_positive, one, neg_one);

        // ∂log_pdf/∂x = -sign(x - μ) / b
        let neg_sign = builder.ins().fneg(sign);
        let dx = builder.ins().fdiv(neg_sign, scale);

        // ∂log_pdf/∂location = sign(x - μ) / b
        let d_location = builder.ins().fdiv(sign, scale);

        // ∂log_pdf/∂scale = (|x - μ| / b²) - 1/b
        let abs_diff = builder.ins().fabs(diff);
        let scale_sq = builder.ins().fmul(scale, scale);
        let term1 = builder.ins().fdiv(abs_diff, scale_sq);
        let term2 = builder.ins().fdiv(one, scale);
        let d_scale = builder.ins().fsub(term1, term2);

        (dx, d_location, d_scale)
    }
}

impl IRDistribution for Laplace {
    type Family = LaplaceFamily;

    fn emit_log_prob(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> Value {
        debug_assert_eq!(params.len(), 2, "Laplace requires [location, scale]");
        Self::log_pdf(builder, x, params[0], params[1])
    }

    fn compute_partials(builder: &mut FunctionBuilder<'_>, x: Value, params: &[Value]) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "Laplace requires [location, scale]");
        let (dx, d_location, d_scale) = Self::partials(builder, x, params[0], params[1]);
        DistributionPartials {
            dx,
            dparams: vec![d_location, d_scale],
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
        debug_assert_eq!(params.len(), 2, "Laplace requires [location, scale]");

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
