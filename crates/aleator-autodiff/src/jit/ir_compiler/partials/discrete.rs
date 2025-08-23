//! Partial derivatives for discrete probability distributions.
//!
//! Each function returns the partial derivatives of the log-pmf with respect
//! to the distribution parameters.

use cranelift::prelude::*;

use crate::jit::ir_compiler::math::{emit_digamma_approx, emit_log_approx};

/// Compute partial derivatives for Bernoulli distribution observation log-pmf.
///
/// Returns ∂log_pmf/∂p
pub fn bernoulli_observation_partials(builder: &mut FunctionBuilder, observed: bool, p: Value) -> Value {
    let one = builder.ins().f64const(1.0);
    let one_minus_p = builder.ins().fsub(one, p);

    if observed {
        // ∂log_pmf/∂p when x=1: 1/p
        builder.ins().fdiv(one, p)
    } else {
        // ∂log_pmf/∂p when x=0: -1/(1-p)
        let neg_one = builder.ins().f64const(-1.0);
        builder.ins().fdiv(neg_one, one_minus_p)
    }
}

/// Compute partial derivatives for Categorical distribution observation log-pmf.
///
/// Returns gradients w.r.t. each probability in the distribution
pub fn categorical_observation_partials(builder: &mut FunctionBuilder, observed: usize, probs: &[Value]) -> Vec<Value> {
    let mut partials = Vec::with_capacity(probs.len());
    let zero = builder.ins().f64const(0.0);
    let one = builder.ins().f64const(1.0);

    for (i, &prob) in probs.iter().enumerate() {
        if i == observed {
            // ∂log_pmf/∂p_i = 1/p_i for the observed category
            partials.push(builder.ins().fdiv(one, prob));
        } else {
            // ∂log_pmf/∂p_i = 0 for other categories
            partials.push(zero);
        }
    }

    partials
}

/// Compute partial derivatives for Binomial distribution observation log-pmf.
///
/// Returns (∂log_pmf/∂n, ∂log_pmf/∂p)
pub fn binomial_observation_partials(
    builder: &mut FunctionBuilder,
    observed: usize,
    n: Value,
    p: Value,
) -> (Value, Value) {
    let k = builder.ins().f64const(observed as f64);
    let one = builder.ins().f64const(1.0);
    let one_minus_p = builder.ins().fsub(one, p);
    let n_minus_k = builder.ins().fsub(n, k);

    // ∂log_pmf/∂n = ψ(n+1) - ψ(n-k+1)
    let n_plus_1 = builder.ins().fadd(n, one);
    let n_minus_k_plus_1 = builder.ins().fadd(n_minus_k, one);
    let digamma_n = emit_digamma_approx(builder, n_plus_1);
    let digamma_n_minus_k = emit_digamma_approx(builder, n_minus_k_plus_1);
    let partial_n = builder.ins().fsub(digamma_n, digamma_n_minus_k);

    // ∂log_pmf/∂p = k/p - (n-k)/(1-p)
    let k_over_p = builder.ins().fdiv(k, p);
    let n_minus_k_over_one_minus_p = builder.ins().fdiv(n_minus_k, one_minus_p);
    let partial_p = builder.ins().fsub(k_over_p, n_minus_k_over_one_minus_p);

    (partial_n, partial_p)
}

/// Compute partial derivatives for Geometric distribution observation log-pmf.
///
/// Returns ∂log_pmf/∂p
pub fn geometric_observation_partials(builder: &mut FunctionBuilder, observed: usize, p: Value) -> Value {
    let k = builder.ins().f64const(observed as f64);
    let one = builder.ins().f64const(1.0);
    let one_minus_p = builder.ins().fsub(one, p);

    // ∂log_pmf/∂p = 1/p - k/(1-p)
    let one_over_p = builder.ins().fdiv(one, p);
    let k_over_one_minus_p = builder.ins().fdiv(k, one_minus_p);
    builder.ins().fsub(one_over_p, k_over_one_minus_p)
}

/// Compute partial derivatives for Discrete Uniform distribution observation log-pmf.
///
/// Returns (∂log_pmf/∂low, ∂log_pmf/∂high)
pub fn discrete_uniform_observation_partials(
    builder: &mut FunctionBuilder,
    _: isize,
    low: Value,
    high: Value,
) -> (Value, Value) {
    // For discrete uniform, the log-pmf is -log(high - low + 1)
    // ∂log_pmf/∂low = 1/(high - low + 1)
    // ∂log_pmf/∂high = -1/(high - low + 1)
    let one = builder.ins().f64const(1.0);
    let range = builder.ins().fsub(high, low);
    let range_plus_1 = builder.ins().fadd(range, one);
    let one_over_range = builder.ins().fdiv(one, range_plus_1);

    let partial_low = one_over_range;
    let partial_high = builder.ins().fneg(one_over_range);

    (partial_low, partial_high)
}

/// Compute partial derivatives for Negative Binomial distribution observation log-pmf.
///
/// Returns (∂log_pmf/∂r, ∂log_pmf/∂p)
pub fn negative_binomial_observation_partials(
    builder: &mut FunctionBuilder,
    observed: usize,
    r: Value,
    p: Value,
) -> (Value, Value) {
    let k = builder.ins().f64const(observed as f64);
    let one = builder.ins().f64const(1.0);
    let one_minus_p = builder.ins().fsub(one, p);

    // ∂log_pmf/∂r = ψ(r+k) - ψ(r) + log(p)
    let r_plus_k = builder.ins().fadd(r, k);
    let digamma_r_plus_k = emit_digamma_approx(builder, r_plus_k);
    let digamma_r = emit_digamma_approx(builder, r);
    let log_p = emit_log_approx(builder, p);
    let partial_r = builder.ins().fsub(digamma_r_plus_k, digamma_r);
    let partial_r = builder.ins().fadd(partial_r, log_p);

    // ∂log_pmf/∂p = r/p - k/(1-p)
    let r_over_p = builder.ins().fdiv(r, p);
    let k_over_one_minus_p = builder.ins().fdiv(k, one_minus_p);
    let partial_p = builder.ins().fsub(r_over_p, k_over_one_minus_p);

    (partial_r, partial_p)
}
