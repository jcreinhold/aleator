//! Forward pass emission for automatic differentiation.
//!
//! This module handles the emission of Cranelift IR for the forward pass
//! of automatic differentiation, computing values and log probabilities
//! for all operations in the computation graph.

use cranelift::prelude::*;
use cranelift_codegen::ir::FuncRef;
use fxhash::FxHashMap;
use tracing::trace;

/// Compute sum and sum of squares for sufficient statistics.
fn compute_sufficient_stats(
    builder: &mut FunctionBuilder,
    indices: &[NodeId],
    values: &FxHashMap<NodeId, Value>,
) -> (Value, Value) {
    let mut sum_x = builder.ins().f64const(0.0);
    let mut sum_x2 = builder.ins().f64const(0.0);

    for &idx in indices {
        let x = values[&idx];
        sum_x = builder.ins().fadd(sum_x, x);
        let x2 = builder.ins().fmul(x, x);
        sum_x2 = builder.ins().fadd(sum_x2, x2);
    }

    (sum_x, sum_x2)
}

/// Compute sum of values.
fn compute_sum(builder: &mut FunctionBuilder, indices: &[NodeId], values: &FxHashMap<NodeId, Value>) -> Value {
    let mut sum = builder.ins().f64const(0.0);

    for &idx in indices {
        let x = values[&idx];
        sum = builder.ins().fadd(sum, x);
    }

    sum
}

/// Compute sum and sum of logarithms for Gamma sufficient statistics.
fn compute_gamma_sufficient_stats(
    builder: &mut FunctionBuilder,
    indices: &[NodeId],
    values: &FxHashMap<NodeId, Value>,
) -> (Value, Value) {
    let mut sum_x = builder.ins().f64const(0.0);
    let mut sum_log_x = builder.ins().f64const(0.0);

    for &idx in indices {
        let x = values[&idx];
        sum_x = builder.ins().fadd(sum_x, x);
        let log_x = emit_log_approx(builder, x);
        sum_log_x = builder.ins().fadd(sum_log_x, log_x);
    }

    (sum_x, sum_log_x)
}

use crate::infrastructure::ir::{Graph, NodeId, OpType};
use crate::jit::ir_compiler::distributions::continuous::{
    Beta, Cauchy, ChiSquare, Exponential, FDistribution, Gamma, HalfCauchy, InverseGamma, Laplace, Logistic, Lognormal,
    Normal, StudentT, Uniform, Weibull,
};
use crate::jit::ir_compiler::distributions::discrete::{
    Bernoulli, Binomial, Categorical, DiscreteUniform, Geometric, Multinomial, NegativeBinomial, Poisson,
};
use crate::jit::ir_compiler::distributions::{IRDistribution, ParameterInfo};
use crate::jit::ir_compiler::math::{
    emit_cos_approx, emit_digamma_approx, emit_exp_approx, emit_log_approx, emit_log_gamma_approx, emit_sigmoid_approx,
    emit_sin_approx,
};

/// Emit IR for an operation node.
///
/// This function generates the appropriate Cranelift IR instructions for
/// each operation type, including unary, binary, and distribution operations.
///
/// # Why This Design
///
/// We chose to keep all operation emissions in a single large match statement
/// rather than splitting into multiple functions because:
/// 1. Operations share common patterns and helper logic
/// 2. The compiler can optimize the entire match as a jump table
/// 3. It's easier to ensure consistency across all operations
#[allow(clippy::too_many_lines)]
pub fn emit_operation(
    _graph: &Graph,
    builder: &mut FunctionBuilder,
    op: &OpType,
    inputs: &[NodeId],
    node_values: &FxHashMap<NodeId, Value>,
    _constrained_values: &FxHashMap<NodeId, Value>,
    _param_info: &ParameterInfo,
    log_prob: &mut Value,
    check_domains: bool,
    error_record_func: Option<FuncRef>,
) -> Value {
    trace!("emit_operation called for {:?} with inputs {:?}", op, inputs);

    // Get input values
    let input_vals: Vec<Value> = inputs
        .iter()
        .map(|&id| {
            node_values.get(&id).copied().unwrap_or_else(|| {
                panic!(
                    "Processing op {:?}: Input node {:?} must be computed before use. Available nodes: {:?}",
                    op,
                    id,
                    node_values.keys().collect::<Vec<_>>()
                )
            })
        })
        .collect();

    match op {
        // Unary operations
        OpType::Neg => builder.ins().fneg(input_vals[0]),
        OpType::Exp => emit_exp_approx(builder, input_vals[0]),
        OpType::Log => {
            eprintln!("[DEBUG] Processing Log operation in forward pass");
            // Check domain and use result if domain checking is enabled
            if let Some(checked) = crate::jit::ir_compiler::domain_checks::emit_domain_check(
                builder,
                op,
                &input_vals,
                check_domains,
                error_record_func,
            ) {
                checked
            } else {
                emit_log_approx(builder, input_vals[0])
            }
        }
        OpType::Sqrt => {
            // Check domain and use result if domain checking is enabled
            if let Some(checked) = crate::jit::ir_compiler::domain_checks::emit_domain_check(
                builder,
                op,
                &input_vals,
                check_domains,
                error_record_func,
            ) {
                checked
            } else {
                builder.ins().sqrt(input_vals[0])
            }
        }
        OpType::Inv => {
            let one = builder.ins().f64const(1.0);
            builder.ins().fdiv(one, input_vals[0])
        }
        OpType::Sin => emit_sin_approx(builder, input_vals[0]),
        OpType::Cos => emit_cos_approx(builder, input_vals[0]),
        OpType::LogGamma => emit_log_gamma_approx(builder, input_vals[0]),
        OpType::Abs => {
            // Absolute value: max(x, -x)
            let neg_x = builder.ins().fneg(input_vals[0]);
            builder.ins().fmax(input_vals[0], neg_x)
        }
        OpType::Exp2 => {
            // 2^x = exp(x * ln(2))
            let ln2 = builder.ins().f64const(2.0_f64.ln());
            let x_ln2 = builder.ins().fmul(input_vals[0], ln2);
            emit_exp_approx(builder, x_ln2)
        }
        OpType::ExpM1 => {
            // exp(x) - 1 - for now, just use exp(x) - 1
            let exp_x = emit_exp_approx(builder, input_vals[0]);
            let one = builder.ins().f64const(1.0);
            builder.ins().fsub(exp_x, one)
        }
        OpType::Log2 => {
            // Check domain and use result if domain checking is enabled
            if let Some(checked) = crate::jit::ir_compiler::domain_checks::emit_domain_check(
                builder,
                op,
                &input_vals,
                check_domains,
                error_record_func,
            ) {
                checked
            } else {
                // log₂(x) = log(x) / log(2)
                let log_x = emit_log_approx(builder, input_vals[0]);
                let log2 = builder.ins().f64const(2.0_f64.ln());
                builder.ins().fdiv(log_x, log2)
            }
        }
        OpType::Log10 => {
            // Check domain and use result if domain checking is enabled
            if let Some(checked) = crate::jit::ir_compiler::domain_checks::emit_domain_check(
                builder,
                op,
                &input_vals,
                check_domains,
                error_record_func,
            ) {
                checked
            } else {
                // log₁₀(x) = log(x) / log(10)
                let log_x = emit_log_approx(builder, input_vals[0]);
                let log10 = builder.ins().f64const(10.0_f64.ln());
                builder.ins().fdiv(log_x, log10)
            }
        }
        OpType::Ln1p => {
            // Check domain and use result if domain checking is enabled
            if let Some(checked) = crate::jit::ir_compiler::domain_checks::emit_domain_check(
                builder,
                op,
                &input_vals,
                check_domains,
                error_record_func,
            ) {
                checked
            } else {
                // ln(1 + x) - for now, use log(1 + x)
                let one = builder.ins().f64const(1.0);
                let one_plus_x = builder.ins().fadd(one, input_vals[0]);
                emit_log_approx(builder, one_plus_x)
            }
        }
        OpType::Cbrt => {
            // x^(1/3) = sign(x) * |x|^(1/3)
            // For now, use pow(abs(x), 1/3) * sign(x)
            let neg_x = builder.ins().fneg(input_vals[0]);
            let abs_x = builder.ins().fmax(input_vals[0], neg_x);
            let third = builder.ins().f64const(1.0 / 3.0);
            // Use exp(log(x) * y) for x^y
            let log_abs = emit_log_approx(builder, abs_x);
            let log_pow = builder.ins().fmul(log_abs, third);
            let pow_result = emit_exp_approx(builder, log_pow);
            // Restore sign
            let zero = builder.ins().f64const(0.0);
            let is_neg = builder.ins().fcmp(FloatCC::LessThan, input_vals[0], zero);
            let neg_result = builder.ins().fneg(pow_result);
            builder.ins().select(is_neg, neg_result, pow_result)
        }
        OpType::Signum => {
            // sign(x) = x > 0 ? 1 : (x < 0 ? -1 : 0)
            let zero = builder.ins().f64const(0.0);
            let one = builder.ins().f64const(1.0);
            let neg_one = builder.ins().f64const(-1.0);
            let is_pos = builder.ins().fcmp(FloatCC::GreaterThan, input_vals[0], zero);
            let is_neg = builder.ins().fcmp(FloatCC::LessThan, input_vals[0], zero);
            let pos_result = builder.ins().select(is_pos, one, zero);
            builder.ins().select(is_neg, neg_one, pos_result)
        }
        OpType::Sigmoid => emit_sigmoid_approx(builder, input_vals[0]),
        OpType::Tan => {
            // tan(x) = sin(x) / cos(x)
            let sin_x = emit_sin_approx(builder, input_vals[0]);
            let cos_x = emit_cos_approx(builder, input_vals[0]);
            builder.ins().fdiv(sin_x, cos_x)
        }
        OpType::Tanh => {
            // tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
            let two = builder.ins().f64const(2.0);
            let two_x = builder.ins().fmul(two, input_vals[0]);
            let exp_2x = emit_exp_approx(builder, two_x);
            let one = builder.ins().f64const(1.0);
            let exp_2x_minus_1 = builder.ins().fsub(exp_2x, one);
            let exp_2x_plus_1 = builder.ins().fadd(exp_2x, one);
            builder.ins().fdiv(exp_2x_minus_1, exp_2x_plus_1)
        }
        OpType::Digamma => emit_digamma_approx(builder, input_vals[0]),

        // Binary operations
        OpType::Add => builder.ins().fadd(input_vals[0], input_vals[1]),
        OpType::Sub => builder.ins().fsub(input_vals[0], input_vals[1]),
        OpType::Mul => builder.ins().fmul(input_vals[0], input_vals[1]),
        OpType::Div => {
            // Check domain and use result if domain checking is enabled
            if let Some(checked) = crate::jit::ir_compiler::domain_checks::emit_domain_check(
                builder,
                op,
                &input_vals,
                check_domains,
                error_record_func,
            ) {
                checked
            } else {
                builder.ins().fdiv(input_vals[0], input_vals[1])
            }
        }
        OpType::Pow => {
            // x^y = exp(y * log(x))
            let log_x = emit_log_approx(builder, input_vals[0]);
            let y_log_x = builder.ins().fmul(input_vals[1], log_x);
            emit_exp_approx(builder, y_log_x)
        }
        OpType::Max => builder.ins().fmax(input_vals[0], input_vals[1]),
        OpType::Min => builder.ins().fmin(input_vals[0], input_vals[1]),
        OpType::Atan2 => {
            // For now, approximate atan2 using a simple formula
            // This is not accurate but serves as a placeholder
            // TODO: Implement proper atan2 approximation
            builder.ins().fdiv(input_vals[0], input_vals[1])
        }
        OpType::Copysign => {
            // copysign(x, y) returns x with the sign of y
            let abs_x = {
                let neg_x = builder.ins().fneg(input_vals[0]);
                builder.ins().fmax(input_vals[0], neg_x)
            };
            let zero = builder.ins().f64const(0.0);
            let is_y_neg = builder.ins().fcmp(FloatCC::LessThan, input_vals[1], zero);
            let neg_abs_x = builder.ins().fneg(abs_x);
            builder.ins().select(is_y_neg, neg_abs_x, abs_x)
        }

        // Ternary operations
        OpType::MulAdd => {
            // x * y + z
            let xy = builder.ins().fmul(input_vals[0], input_vals[1]);
            builder.ins().fadd(xy, input_vals[2])
        }

        // Factor is just adding to log probability
        OpType::Factor => {
            let factor_value = input_vals[0];
            *log_prob = builder.ins().fadd(*log_prob, factor_value);
            factor_value
        }

        // Missing operations not yet implemented
        OpType::Sinh | OpType::Cosh | OpType::Floor | OpType::Ceil | OpType::Round | OpType::Trunc | OpType::Fract => {
            // For now, return the input unchanged as a placeholder
            // TODO: Implement these operations
            input_vals[0]
        }

        // Distribution log PDFs that contribute to total log probability
        // The x value is now input_vals[0], parameters are input_vals[1..]
        // Continuous distribution log PDFs
        OpType::BetaLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Beta::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::CauchyLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Cauchy::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::ChiSquareLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = ChiSquare::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::ExponentialLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Exponential::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::FDistributionLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = FDistribution::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::GammaLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Gamma::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::HalfCauchyLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = HalfCauchy::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::InverseGammaLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = InverseGamma::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::LaplaceLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Laplace::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::LogisticLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Logistic::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::LognormalLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Lognormal::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::NormalLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Normal::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::StudentTLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = StudentT::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::UniformLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Uniform::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::WeibullLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Weibull::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }

        // Discrete distribution log PMFs
        OpType::BernoulliLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = Bernoulli::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        OpType::BinomialLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = Binomial::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        OpType::CategoricalLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = Categorical::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        OpType::DiscreteUniformLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = DiscreteUniform::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        OpType::GeometricLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = Geometric::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        OpType::MultinomialLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = Multinomial::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        OpType::NegativeBinomialLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = NegativeBinomial::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        OpType::PoissonLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = Poisson::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }

        // Batch operations using sufficient statistics for O(1) computation
        OpType::NormalBatchLogPdf => {
            // inputs: [x1, x2, ..., xn, mean, std]
            // Batch log PDF = -n/2 * log(2π) - n * log(σ) - 1/(2σ²) * Σ(xi - μ)²
            //               = -n/2 * log(2π) - n * log(σ) - 1/(2σ²) * (Σxi² - 2μΣxi + nμ²)

            if inputs.len() < 3 {
                // Need at least one data point plus mean and std
                builder.ins().f64const(f64::NEG_INFINITY)
            } else {
                let n = (inputs.len() - 2) as f64;
                let data_end = inputs.len() - 2;
                let mean_val = node_values[&inputs[data_end]];
                let std_val = node_values[&inputs[data_end + 1]];

                // Compute sufficient statistics
                let (sum_x, sum_x2) = compute_sufficient_stats(builder, &inputs[0..data_end], node_values);

                // Compute batch log PDF
                let log_2pi = builder.ins().f64const(1.837877066409345); // log(2π)
                let neg_half_n = builder.ins().f64const(-n / 2.0);
                let term1 = builder.ins().fmul(neg_half_n, log_2pi);

                let log_std = emit_log_approx(builder, std_val);
                let neg_n = builder.ins().f64const(-n);
                let term2 = builder.ins().fmul(neg_n, log_std);

                // Variance term using sufficient statistics
                let variance = builder.ins().fmul(std_val, std_val);
                let two_const = builder.ins().f64const(2.0);
                let two_variance = builder.ins().fmul(variance, two_const);

                let mean_sum_x = builder.ins().fmul(mean_val, sum_x);
                let two = builder.ins().f64const(2.0);
                let two_mean_sum_x = builder.ins().fmul(mean_sum_x, two);

                let mean_squared = builder.ins().fmul(mean_val, mean_val);
                let n_val = builder.ins().f64const(n);
                let n_mean_squared = builder.ins().fmul(n_val, mean_squared);

                let variance_term = builder.ins().fsub(sum_x2, two_mean_sum_x);
                let variance_term = builder.ins().fadd(variance_term, n_mean_squared);
                let variance_term = builder.ins().fdiv(variance_term, two_variance);
                let neg_variance_term = builder.ins().fneg(variance_term);

                // Final result
                let result = builder.ins().fadd(term1, term2);
                let result = builder.ins().fadd(result, neg_variance_term);

                // Add to total log prob
                *log_prob = builder.ins().fadd(*log_prob, result);
                result
            }
        }

        OpType::ExponentialBatchLogPdf => {
            // inputs: [x1, x2, ..., xn, rate]
            // Batch log PDF = n * log(λ) - λ * Σxi

            if inputs.len() < 2 {
                builder.ins().f64const(f64::NEG_INFINITY)
            } else {
                let n = (inputs.len() - 1) as f64;
                let data_end = inputs.len() - 1;
                let rate_val = node_values[&inputs[data_end]];

                // Compute sum of data points
                let sum_x = compute_sum(builder, &inputs[0..data_end], node_values);

                // Compute batch log PDF
                let n_val = builder.ins().f64const(n);
                let log_rate = emit_log_approx(builder, rate_val);
                let term1 = builder.ins().fmul(n_val, log_rate);

                let rate_sum_x = builder.ins().fmul(rate_val, sum_x);
                let neg_rate_sum_x = builder.ins().fneg(rate_sum_x);

                let result = builder.ins().fadd(term1, neg_rate_sum_x);

                // Add to total log prob
                *log_prob = builder.ins().fadd(*log_prob, result);
                result
            }
        }

        OpType::GammaBatchLogPdf => {
            // inputs: [x1, x2, ..., xn, shape, rate]
            // Batch log PDF = n*(α*log(β) - log(Γ(α))) + (α-1)*Σlog(xi) - β*Σxi

            if inputs.len() < 3 {
                builder.ins().f64const(f64::NEG_INFINITY)
            } else {
                let n = (inputs.len() - 2) as f64;
                let data_end = inputs.len() - 2;
                let shape_val = node_values[&inputs[data_end]];
                let rate_val = node_values[&inputs[data_end + 1]];

                // Compute sufficient statistics: Σxi and Σlog(xi)
                let (sum_x, sum_log_x) = compute_gamma_sufficient_stats(builder, &inputs[0..data_end], node_values);

                // Compute batch log PDF
                let n_val = builder.ins().f64const(n);
                let log_rate = emit_log_approx(builder, rate_val);
                let shape_log_rate = builder.ins().fmul(shape_val, log_rate);
                let log_gamma_shape = emit_log_gamma_approx(builder, shape_val);
                let normalizer = builder.ins().fsub(shape_log_rate, log_gamma_shape);
                let n_normalizer = builder.ins().fmul(n_val, normalizer);

                let one = builder.ins().f64const(1.0);
                let shape_minus_1 = builder.ins().fsub(shape_val, one);
                let term2 = builder.ins().fmul(shape_minus_1, sum_log_x);

                let rate_sum_x = builder.ins().fmul(rate_val, sum_x);
                let neg_rate_sum_x = builder.ins().fneg(rate_sum_x);

                let result = builder.ins().fadd(n_normalizer, term2);
                let result = builder.ins().fadd(result, neg_rate_sum_x);

                // Add to total log prob
                *log_prob = builder.ins().fadd(*log_prob, result);
                result
            }
        }

        OpType::BetaBatchLogPdf => {
            // inputs: [x1, x2, ..., xn, alpha, beta]
            // Batch log PDF = n*(log(B(α,β))) + (α-1)*Σlog(xi) + (β-1)*Σlog(1-xi)
            // where B(α,β) = Γ(α)Γ(β)/Γ(α+β)
            
            if inputs.len() < 3 {
                builder.ins().f64const(f64::NEG_INFINITY)
            } else {
                let n = (inputs.len() - 2) as f64;
                let data_end = inputs.len() - 2;
                let alpha_val = node_values[&inputs[data_end]];
                let beta_val = node_values[&inputs[data_end + 1]];
                
                // Compute sufficient statistics: Σlog(xi) and Σlog(1-xi)
                let mut sum_log_x = builder.ins().f64const(0.0);
                let mut sum_log_1mx = builder.ins().f64const(0.0);
                
                for &idx in &inputs[0..data_end] {
                    let x = node_values[&idx];
                    let log_x = emit_log_approx(builder, x);
                    sum_log_x = builder.ins().fadd(sum_log_x, log_x);
                    
                    let one = builder.ins().f64const(1.0);
                    let one_minus_x = builder.ins().fsub(one, x);
                    let log_1mx = emit_log_approx(builder, one_minus_x);
                    sum_log_1mx = builder.ins().fadd(sum_log_1mx, log_1mx);
                }
                
                // Compute log beta function: log(B(α,β)) = log(Γ(α)) + log(Γ(β)) - log(Γ(α+β))
                let log_gamma_alpha = emit_log_gamma_approx(builder, alpha_val);
                let log_gamma_beta = emit_log_gamma_approx(builder, beta_val);
                let alpha_plus_beta = builder.ins().fadd(alpha_val, beta_val);
                let log_gamma_alpha_plus_beta = emit_log_gamma_approx(builder, alpha_plus_beta);
                
                let log_beta = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
                let log_beta = builder.ins().fsub(log_beta, log_gamma_alpha_plus_beta);
                
                // Compute batch log PDF
                let n_val = builder.ins().f64const(n);
                let neg_n_log_beta = builder.ins().fmul(n_val, log_beta);
                let neg_n_log_beta = builder.ins().fneg(neg_n_log_beta);
                
                let one = builder.ins().f64const(1.0);
                let alpha_minus_1 = builder.ins().fsub(alpha_val, one);
                let term2 = builder.ins().fmul(alpha_minus_1, sum_log_x);
                
                let beta_minus_1 = builder.ins().fsub(beta_val, one);
                let term3 = builder.ins().fmul(beta_minus_1, sum_log_1mx);
                
                let result = builder.ins().fadd(neg_n_log_beta, term2);
                let result = builder.ins().fadd(result, term3);
                
                // Add to total log prob
                *log_prob = builder.ins().fadd(*log_prob, result);
                result
            }
        }
        
        OpType::UniformBatchLogPdf => {
            // inputs: [x1, x2, ..., xn, min, max]
            // Batch log PDF = -n * log(max - min) if all xi in [min, max], else -∞
            
            if inputs.len() < 3 {
                builder.ins().f64const(f64::NEG_INFINITY)
            } else {
                let n = (inputs.len() - 2) as f64;
                let data_end = inputs.len() - 2;
                let min_val = node_values[&inputs[data_end]];
                let max_val = node_values[&inputs[data_end + 1]];
                
                // For uniform, we just need to check all values are in bounds
                // In the simplified version, we assume they are and compute the log PDF
                let range = builder.ins().fsub(max_val, min_val);
                let log_range = emit_log_approx(builder, range);
                let n_val = builder.ins().f64const(n);
                let neg_n_log_range = builder.ins().fmul(n_val, log_range);
                let result = builder.ins().fneg(neg_n_log_range);
                
                // Add to total log prob
                *log_prob = builder.ins().fadd(*log_prob, result);
                result
            }
        }
    }
}
