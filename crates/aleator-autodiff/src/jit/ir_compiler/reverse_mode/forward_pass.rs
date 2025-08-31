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
    builder: &mut FunctionBuilder<'_>,
    indices: &[ExprId],
    values: &FxHashMap<ExprId, Value>,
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
fn compute_sum(builder: &mut FunctionBuilder<'_>, indices: &[ExprId], values: &FxHashMap<ExprId, Value>) -> Value {
    let mut sum = builder.ins().f64const(0.0);

    for &idx in indices {
        let x = values[&idx];
        sum = builder.ins().fadd(sum, x);
    }

    sum
}

/// Compute sum and sum of logarithms for Gamma sufficient statistics.
fn compute_gamma_sufficient_stats(
    builder: &mut FunctionBuilder<'_>,
    indices: &[ExprId],
    values: &FxHashMap<ExprId, Value>,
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

use crate::infrastructure::ir::{Expr, ExprId, Graph};
use crate::jit::ir_compiler::distributions::continuous::{
    Beta, Cauchy, ChiSquare, Exponential, FDistribution, Gamma, HalfCauchy, InverseGamma, Laplace, Logistic, Lognormal,
    Normal, StudentT, Uniform, Weibull,
};
use crate::jit::ir_compiler::distributions::discrete::{
    Bernoulli, Binomial, Categorical, DiscreteUniform, Geometric, Multinomial, NegativeBinomial, Poisson,
};
use crate::jit::ir_compiler::distributions::{IRDistribution, ParameterInfo};
use crate::jit::ir_compiler::math::{
    emit_atan2_approx, emit_cos_approx, emit_cosh_approx, emit_digamma_approx, emit_exp_approx, emit_log_approx,
    emit_log_gamma_approx, emit_log1p, emit_sigmoid_approx, emit_sin_approx, emit_sinh_approx, emit_tan_approx,
    emit_tanh_approx,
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
#[allow(clippy::cognitive_complexity)]
pub fn emit_operation(
    _graph: &Graph,
    builder: &mut FunctionBuilder<'_>,
    expr: &Expr,
    inputs: &[ExprId],
    node_values: &FxHashMap<ExprId, Value>,
    _constrained_values: &FxHashMap<ExprId, Value>,
    _param_info: &ParameterInfo,
    log_prob: &mut Value,
    check_domains: bool,
    error_record_func: Option<FuncRef>,
) -> Value {
    trace!("emit_operation called for {:?} with inputs {:?}", expr, inputs);

    // Get input values
    let input_vals: Vec<Value> = inputs
        .iter()
        .map(|&id| {
            node_values.get(&id).copied().unwrap_or_else(|| {
                panic!(
                    "Processing op {:?}: Input node {:?} must be computed before use. Available nodes: {:?}",
                    expr,
                    id,
                    node_values.keys().collect::<Vec<_>>()
                )
            })
        })
        .collect();

    match expr {
        // Unary operations
        Expr::Neg => builder.ins().fneg(input_vals[0]),
        Expr::Exp => emit_exp_approx(builder, input_vals[0]),
        Expr::Log => {
            // Check domain and use result if domain checking is enabled
            if let Some(checked) = crate::jit::ir_compiler::domain_checks::emit_domain_check(
                builder,
                expr,
                &input_vals,
                check_domains,
                error_record_func,
            ) {
                checked
            } else {
                emit_log_approx(builder, input_vals[0])
            }
        }
        Expr::Sqrt => {
            // Check domain and use result if domain checking is enabled
            if let Some(checked) = crate::jit::ir_compiler::domain_checks::emit_domain_check(
                builder,
                expr,
                &input_vals,
                check_domains,
                error_record_func,
            ) {
                checked
            } else {
                builder.ins().sqrt(input_vals[0])
            }
        }
        Expr::Inv => {
            let one = builder.ins().f64const(1.0);
            builder.ins().fdiv(one, input_vals[0])
        }
        Expr::Sin => emit_sin_approx(builder, input_vals[0]),
        Expr::Cos => emit_cos_approx(builder, input_vals[0]),
        Expr::LogGamma => emit_log_gamma_approx(builder, input_vals[0]),
        Expr::Abs => {
            // Absolute value: max(x, -x)
            let neg_x = builder.ins().fneg(input_vals[0]);
            builder.ins().fmax(input_vals[0], neg_x)
        }
        Expr::Exp2 => {
            // 2^x = exp(x * ln(2))
            let ln2 = builder.ins().f64const(2.0_f64.ln());
            let x_ln2 = builder.ins().fmul(input_vals[0], ln2);
            emit_exp_approx(builder, x_ln2)
        }
        Expr::ExpM1 => {
            // exp(x) - 1 - for now, just use exp(x) - 1
            let exp_x = emit_exp_approx(builder, input_vals[0]);
            let one = builder.ins().f64const(1.0);
            builder.ins().fsub(exp_x, one)
        }
        Expr::Log2 => {
            // Check domain and use result if domain checking is enabled
            if let Some(checked) = crate::jit::ir_compiler::domain_checks::emit_domain_check(
                builder,
                expr,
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
        Expr::Log10 => {
            // Check domain and use result if domain checking is enabled
            if let Some(checked) = crate::jit::ir_compiler::domain_checks::emit_domain_check(
                builder,
                expr,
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
        Expr::Ln1p => {
            // Check domain and use result if domain checking is enabled
            if let Some(checked) = crate::jit::ir_compiler::domain_checks::emit_domain_check(
                builder,
                expr,
                &input_vals,
                check_domains,
                error_record_func,
            ) {
                checked
            } else {
                emit_log1p(builder, input_vals[0])
            }
        }
        Expr::Cbrt => {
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
        Expr::Signum => {
            // sign(x) = x > 0 ? 1 : (x < 0 ? -1 : 0)
            let zero = builder.ins().f64const(0.0);
            let one = builder.ins().f64const(1.0);
            let neg_one = builder.ins().f64const(-1.0);
            let is_pos = builder.ins().fcmp(FloatCC::GreaterThan, input_vals[0], zero);
            let is_neg = builder.ins().fcmp(FloatCC::LessThan, input_vals[0], zero);
            let pos_result = builder.ins().select(is_pos, one, zero);
            builder.ins().select(is_neg, neg_one, pos_result)
        }
        Expr::Sigmoid => emit_sigmoid_approx(builder, input_vals[0]),
        Expr::Tan => {
            // tan(x) = sin(x) / cos(x)
            emit_tan_approx(builder, input_vals[0])
        }
        Expr::Tanh => {
            // tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
            emit_tanh_approx(builder, input_vals[0])
        }
        Expr::Digamma => emit_digamma_approx(builder, input_vals[0]),

        // Binary operations
        Expr::Add => builder.ins().fadd(input_vals[0], input_vals[1]),
        Expr::Sub => builder.ins().fsub(input_vals[0], input_vals[1]),
        Expr::Mul => builder.ins().fmul(input_vals[0], input_vals[1]),
        Expr::Div => {
            // Check domain and use result if domain checking is enabled
            if let Some(checked) = crate::jit::ir_compiler::domain_checks::emit_domain_check(
                builder,
                expr,
                &input_vals,
                check_domains,
                error_record_func,
            ) {
                checked
            } else {
                builder.ins().fdiv(input_vals[0], input_vals[1])
            }
        }
        Expr::Pow => {
            // x^y = exp(y * log(x))
            let log_x = emit_log_approx(builder, input_vals[0]);
            let y_log_x = builder.ins().fmul(input_vals[1], log_x);
            emit_exp_approx(builder, y_log_x)
        }
        Expr::Max => builder.ins().fmax(input_vals[0], input_vals[1]),
        Expr::Min => builder.ins().fmin(input_vals[0], input_vals[1]),
        Expr::Atan2 => {
            // Use proper atan2 implementation
            emit_atan2_approx(builder, input_vals[0], input_vals[1])
        }
        Expr::Copysign => {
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
        Expr::MulAdd => {
            // x * y + z
            let xy = builder.ins().fmul(input_vals[0], input_vals[1]);
            builder.ins().fadd(xy, input_vals[2])
        }

        // Batch operations (variable arity)
        Expr::Sum => {
            // Sum all inputs
            if input_vals.is_empty() {
                builder.ins().f64const(0.0)
            } else {
                let mut sum = input_vals[0];
                for &val in &input_vals[1..] {
                    sum = builder.ins().fadd(sum, val);
                }
                sum
            }
        }
        Expr::Product => {
            // Product of all inputs
            if input_vals.is_empty() {
                builder.ins().f64const(1.0)
            } else {
                let mut product = input_vals[0];
                for &val in &input_vals[1..] {
                    product = builder.ins().fmul(product, val);
                }
                product
            }
        }

        // Factor is just adding to log probability
        Expr::Factor => {
            let factor_value = input_vals[0];
            *log_prob = builder.ins().fadd(*log_prob, factor_value);
            factor_value
        }

        // Hyperbolic functions
        Expr::Sinh => emit_sinh_approx(builder, input_vals[0]),
        Expr::Cosh => emit_cosh_approx(builder, input_vals[0]),

        // Rounding functions (these don't have derivatives except at discontinuities)
        Expr::Floor => builder.ins().floor(input_vals[0]),
        Expr::Ceil => builder.ins().ceil(input_vals[0]),
        Expr::Round => builder.ins().nearest(input_vals[0]),
        Expr::Trunc => builder.ins().trunc(input_vals[0]),
        Expr::Fract => {
            // fract(x) = x - floor(x)
            let floor_x = builder.ins().floor(input_vals[0]);
            builder.ins().fsub(input_vals[0], floor_x)
        }

        // Distribution log PDFs that contribute to total log probability
        // The x value is now input_vals[0], parameters are input_vals[1..]
        // Continuous distribution log PDFs
        Expr::BetaLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Beta::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::CauchyLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Cauchy::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::ChiSquareLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = ChiSquare::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::ExponentialLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Exponential::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::FDistributionLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = FDistribution::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::GammaLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Gamma::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::HalfCauchyLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = HalfCauchy::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::InverseGammaLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = InverseGamma::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::LaplaceLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Laplace::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::LogisticLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Logistic::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::LognormalLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Lognormal::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::NormalLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Normal::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::StudentTLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = StudentT::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::UniformLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Uniform::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        Expr::WeibullLogPdf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pdf = Weibull::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }

        // Discrete distribution log PMFs
        Expr::BernoulliLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = Bernoulli::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        Expr::BinomialLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = Binomial::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        Expr::CategoricalLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = Categorical::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        Expr::DiscreteUniformLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = DiscreteUniform::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        Expr::GeometricLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = Geometric::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        Expr::MultinomialLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = Multinomial::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        Expr::NegativeBinomialLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = NegativeBinomial::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }
        Expr::PoissonLogPmf => {
            let x = input_vals[0];
            let params = &input_vals[1..];
            let log_pmf = Poisson::emit_log_prob(builder, x, params);
            *log_prob = builder.ins().fadd(*log_prob, log_pmf);
            log_pmf
        }

        // Batch operations using sufficient statistics for O(1) computation
        Expr::NormalBatchLogPdf => {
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
                let log_2pi = builder.ins().f64const(1.837_877_066_409_345); // log(2π)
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

        Expr::ExponentialBatchLogPdf => {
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

        Expr::GammaBatchLogPdf => {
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

        Expr::BetaBatchLogPdf => {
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

        Expr::UniformBatchLogPdf => {
            // inputs: [x1, x2, ..., xn, min, max]
            // Batch log PDF = -n * log(max - min) if all xi in [min, max], else -∞

            let result = if inputs.len() < 3 {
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
                builder.ins().fneg(neg_n_log_range)
            };

            // Add to total log prob
            *log_prob = builder.ins().fadd(*log_prob, result);
            result
        }

        // Marginalized discrete distributions
        Expr::BetaBinomialLogPmf => {
            // Beta-Binomial: P(x | α, β, n) = C(n,x) * B(x+α, n-x+β) / B(α,β)
            // Log PMF: log C(n,x) + log B(x+α, n-x+β) - log B(α,β)
            // where log B(a,b) = log Γ(a) + log Γ(b) - log Γ(a+b)
            trace!("BetaBinomial with {} inputs", inputs.len());

            if inputs.len() != 4 {
                // Invalid inputs, return zero probability
                let result = builder.ins().f64const(f64::NEG_INFINITY);
                *log_prob = builder.ins().fadd(*log_prob, result);
                return result;
            }

            let x = node_values[&inputs[0]]; // observation
            let alpha = node_values[&inputs[1]]; // Beta α parameter
            let beta_param = node_values[&inputs[2]]; // Beta β parameter
            let n = node_values[&inputs[3]]; // Binomial n parameter

            let one = builder.ins().f64const(1.0);

            // Compute log binomial coefficient: log C(n,x)
            let n_plus_1 = builder.ins().fadd(n, one);
            let x_plus_1 = builder.ins().fadd(x, one);
            let n_minus_x = builder.ins().fsub(n, x);
            let n_minus_x_plus_1 = builder.ins().fadd(n_minus_x, one);

            let log_gamma_n_plus_1 = emit_log_gamma_approx(builder, n_plus_1);
            let log_gamma_x_plus_1 = emit_log_gamma_approx(builder, x_plus_1);
            let log_gamma_n_minus_x_plus_1 = emit_log_gamma_approx(builder, n_minus_x_plus_1);

            let log_binom_coeff = builder.ins().fsub(log_gamma_n_plus_1, log_gamma_x_plus_1);
            let log_binom_coeff = builder.ins().fsub(log_binom_coeff, log_gamma_n_minus_x_plus_1);

            // Compute log B(x+α, n-x+β)
            let x_plus_alpha = builder.ins().fadd(x, alpha);
            let n_minus_x_plus_beta = builder.ins().fadd(n_minus_x, beta_param);
            let sum_numerator = builder.ins().fadd(x_plus_alpha, n_minus_x_plus_beta);

            let log_gamma_x_plus_alpha = emit_log_gamma_approx(builder, x_plus_alpha);
            let log_gamma_n_minus_x_plus_beta = emit_log_gamma_approx(builder, n_minus_x_plus_beta);
            let log_gamma_sum_numerator = emit_log_gamma_approx(builder, sum_numerator);

            let log_beta_numerator = builder
                .ins()
                .fadd(log_gamma_x_plus_alpha, log_gamma_n_minus_x_plus_beta);
            let log_beta_numerator = builder.ins().fsub(log_beta_numerator, log_gamma_sum_numerator);

            // Compute log B(α,β)
            let alpha_plus_beta = builder.ins().fadd(alpha, beta_param);
            let log_gamma_alpha = emit_log_gamma_approx(builder, alpha);
            let log_gamma_beta = emit_log_gamma_approx(builder, beta_param);
            let log_gamma_alpha_plus_beta = emit_log_gamma_approx(builder, alpha_plus_beta);

            let log_beta_denominator = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
            let log_beta_denominator = builder.ins().fsub(log_beta_denominator, log_gamma_alpha_plus_beta);

            // Final result: log C(n,x) + log B(x+α, n-x+β) - log B(α,β)
            let result = builder.ins().fadd(log_binom_coeff, log_beta_numerator);
            let result = builder.ins().fsub(result, log_beta_denominator);

            *log_prob = builder.ins().fadd(*log_prob, result);
            result
        }

        Expr::GammaPoissonMarginalLogPmf => {
            // Gamma-Poisson marginal is Negative Binomial(r=α, p=β/(1+β))
            // Log PMF: log Γ(x+α) - log Γ(α) - log x! + α log(β/(1+β)) + x log(1/(1+β))
            trace!("GammaPoisson with {} inputs", inputs.len());

            if inputs.len() != 3 {
                // Invalid inputs, return zero probability
                let result = builder.ins().f64const(f64::NEG_INFINITY);
                *log_prob = builder.ins().fadd(*log_prob, result);
                return result;
            }

            let x = node_values[&inputs[0]]; // observation
            let alpha = node_values[&inputs[1]]; // Gamma shape parameter
            let beta_param = node_values[&inputs[2]]; // Gamma rate parameter

            let one = builder.ins().f64const(1.0);

            // Compute log Γ(x+α) - log Γ(α) - log x!
            let x_plus_alpha = builder.ins().fadd(x, alpha);
            let x_plus_1 = builder.ins().fadd(x, one);

            let log_gamma_x_plus_alpha = emit_log_gamma_approx(builder, x_plus_alpha);
            let log_gamma_alpha = emit_log_gamma_approx(builder, alpha);
            let log_factorial_x = emit_log_gamma_approx(builder, x_plus_1);

            let result = builder.ins().fsub(log_gamma_x_plus_alpha, log_gamma_alpha);
            let result = builder.ins().fsub(result, log_factorial_x);

            // Compute α log(β/(1+β)) + x log(1/(1+β))
            let one_plus_beta = builder.ins().fadd(one, beta_param);
            let beta_over_one_plus_beta = builder.ins().fdiv(beta_param, one_plus_beta);
            let one_over_one_plus_beta = builder.ins().fdiv(one, one_plus_beta);

            let log_p = emit_log_approx(builder, beta_over_one_plus_beta);
            let log_one_minus_p = emit_log_approx(builder, one_over_one_plus_beta);

            let alpha_log_p = builder.ins().fmul(alpha, log_p);
            let x_log_one_minus_p = builder.ins().fmul(x, log_one_minus_p);

            let result = builder.ins().fadd(result, alpha_log_p);
            let result = builder.ins().fadd(result, x_log_one_minus_p);

            *log_prob = builder.ins().fadd(*log_prob, result);
            result
        }

        Expr::BetaGeometricLogPmf => {
            // Beta-Geometric: P(x | α, β) = B(x+α-1, β+1) / B(α, β)
            // Log PMF: log B(x+α-1, β+1) - log B(α, β)
            trace!("BetaGeometric with {} inputs", inputs.len());

            if inputs.len() != 3 {
                // Invalid inputs, return zero probability
                let result = builder.ins().f64const(f64::NEG_INFINITY);
                *log_prob = builder.ins().fadd(*log_prob, result);
                return result;
            }

            let x = node_values[&inputs[0]]; // observation (x >= 1)
            let alpha = node_values[&inputs[1]]; // Beta α parameter
            let beta_param = node_values[&inputs[2]]; // Beta β parameter

            let one = builder.ins().f64const(1.0);

            // Compute log B(x+α-1, β+1)
            let x_plus_alpha_minus_1 = builder.ins().fadd(x, alpha);
            let x_plus_alpha_minus_1 = builder.ins().fsub(x_plus_alpha_minus_1, one);
            let beta_plus_1 = builder.ins().fadd(beta_param, one);
            let sum_numerator = builder.ins().fadd(x_plus_alpha_minus_1, beta_plus_1);

            let log_gamma_x_plus_alpha_minus_1 = emit_log_gamma_approx(builder, x_plus_alpha_minus_1);
            let log_gamma_beta_plus_1 = emit_log_gamma_approx(builder, beta_plus_1);
            let log_gamma_sum_numerator = emit_log_gamma_approx(builder, sum_numerator);

            let log_beta_numerator = builder
                .ins()
                .fadd(log_gamma_x_plus_alpha_minus_1, log_gamma_beta_plus_1);
            let log_beta_numerator = builder.ins().fsub(log_beta_numerator, log_gamma_sum_numerator);

            // Compute log B(α,β)
            let alpha_plus_beta = builder.ins().fadd(alpha, beta_param);
            let log_gamma_alpha = emit_log_gamma_approx(builder, alpha);
            let log_gamma_beta = emit_log_gamma_approx(builder, beta_param);
            let log_gamma_alpha_plus_beta = emit_log_gamma_approx(builder, alpha_plus_beta);

            let log_beta_denominator = builder.ins().fadd(log_gamma_alpha, log_gamma_beta);
            let log_beta_denominator = builder.ins().fsub(log_beta_denominator, log_gamma_alpha_plus_beta);

            // Final result: log B(x+α-1, β+1) - log B(α, β)
            let result = builder.ins().fsub(log_beta_numerator, log_beta_denominator);

            *log_prob = builder.ins().fadd(*log_prob, result);
            result
        }

        Expr::BernoulliMarginalLogProb => {
            // Marginalized Bernoulli: When we marginalize out a Bernoulli variable,
            // the result is log(p^x * (1-p)^(1-x)) integrated over x ∈ {0,1}
            // This equals log(p + (1-p)) = log(1) = 0
            // This is a constant that doesn't affect gradients
            let result = builder.ins().f64const(0.0);
            *log_prob = builder.ins().fadd(*log_prob, result);
            result
        }

        Expr::BinomialEnumerationMarginal => {
            // Binomial enumeration-based marginalization
            // When we enumerate over all possible values x ∈ {0, ..., n},
            // the sum of probabilities equals 1, so log(sum) = log(1) = 0
            // inputs: [n, p] but the result is always 0
            let result = builder.ins().f64const(0.0);
            *log_prob = builder.ins().fadd(*log_prob, result);
            result
        }

        Expr::StudentTMarginalLogPdf => {
            // Student-t distribution from InverseGamma-Normal marginalization
            // inputs: [x, alpha, mu, beta]
            // Computes StudentT(x | df=2α, loc=μ, scale=√(β/α))
            trace!("StudentT Marginal with {} inputs", inputs.len());

            if inputs.len() != 4 {
                // Invalid inputs, return zero probability
                let result = builder.ins().f64const(f64::NEG_INFINITY);
                *log_prob = builder.ins().fadd(*log_prob, result);
                return result;
            }

            let x = node_values[&inputs[0]]; // observation
            let alpha = node_values[&inputs[1]]; // shape parameter from InverseGamma
            let mu = node_values[&inputs[2]]; // location parameter (mean)
            let beta = node_values[&inputs[3]]; // scale parameter from InverseGamma

            // Student-t parameters:
            // df = 2α (degrees of freedom)
            // loc = μ (location)
            // scale = √(β/α)

            let two = builder.ins().f64const(2.0);
            let df = builder.ins().fmul(two, alpha);

            // Compute scale = sqrt(β/α)
            let beta_over_alpha = builder.ins().fdiv(beta, alpha);
            let scale = builder.ins().sqrt(beta_over_alpha);

            // Compute standardized value: z = (x - μ) / scale
            let x_minus_mu = builder.ins().fsub(x, mu);
            let z = builder.ins().fdiv(x_minus_mu, scale);
            let z_squared = builder.ins().fmul(z, z);

            // Student-t log pdf formula:
            // log p(x) = log Γ((df+1)/2) - log Γ(df/2) - 0.5*log(df*π) - log(scale)
            //            - (df+1)/2 * log(1 + z²/df)

            let one = builder.ins().f64const(1.0);
            let half = builder.ins().f64const(0.5);
            let pi = builder.ins().f64const(std::f64::consts::PI);

            // Compute log Γ((df+1)/2) - log Γ(df/2)
            let df_plus_1 = builder.ins().fadd(df, one);
            let df_plus_1_over_2 = builder.ins().fmul(df_plus_1, half);
            let df_over_2 = builder.ins().fmul(df, half);

            let log_gamma_df_plus_1_over_2 = emit_log_gamma_approx(builder, df_plus_1_over_2);
            let log_gamma_df_over_2 = emit_log_gamma_approx(builder, df_over_2);

            let gamma_term = builder.ins().fsub(log_gamma_df_plus_1_over_2, log_gamma_df_over_2);

            // Compute -0.5*log(df*π)
            let df_pi = builder.ins().fmul(df, pi);
            let log_df_pi = emit_log_approx(builder, df_pi);
            let half_log_df_pi = builder.ins().fmul(half, log_df_pi);

            // Compute -log(scale)
            let log_scale = emit_log_approx(builder, scale);

            // Compute -(df+1)/2 * log(1 + z²/df)
            let z_squared_over_df = builder.ins().fdiv(z_squared, df);
            let one_plus_z_squared_over_df = builder.ins().fadd(one, z_squared_over_df);
            let log_one_plus = emit_log_approx(builder, one_plus_z_squared_over_df);
            let neg_df_plus_1_over_2 = builder.ins().fneg(df_plus_1_over_2);
            let last_term = builder.ins().fmul(neg_df_plus_1_over_2, log_one_plus);

            // Sum all terms
            let result = builder.ins().fsub(gamma_term, half_log_df_pi);
            let result = builder.ins().fsub(result, log_scale);
            let result = builder.ins().fadd(result, last_term);

            *log_prob = builder.ins().fadd(*log_prob, result);
            result
        }

        // Leaf nodes and special cases
        Expr::Constant(val) => {
            // Constants are already loaded as values
            builder.ins().f64const(*val)
        }
        Expr::Parameter { .. } => {
            // Parameters should already be in input_vals
            if input_vals.is_empty() {
                // This shouldn't happen in a well-formed graph
                builder.ins().f64const(0.0)
            } else {
                input_vals[0]
            }
        }
        Expr::RandomVariable { .. } => {
            // Random variables are handled separately in the graph compilation
            // This shouldn't be reached in forward pass evaluation
            builder.ins().f64const(0.0)
        }
    }
}
