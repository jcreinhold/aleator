//! Forward pass emission for automatic differentiation.
//!
//! This module handles the emission of Cranelift IR for the forward pass
//! of automatic differentiation, computing values and log probabilities
//! for all operations in the computation graph.

use cranelift::prelude::*;
use fxhash::FxHashMap;
use tracing::trace;

use crate::infrastructure::ir::{Graph, NodeId, OpType};
use crate::jit::ir_compiler::log_prob_values::{self as distributions, ParameterInfo};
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
    constrained_values: &FxHashMap<NodeId, Value>,
    param_info: &ParameterInfo,
    log_prob: &mut Value,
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
        OpType::Log => emit_log_approx(builder, input_vals[0]),
        OpType::Sqrt => builder.ins().sqrt(input_vals[0]),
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
            // log₂(x) = log(x) / log(2)
            let log_x = emit_log_approx(builder, input_vals[0]);
            let log2 = builder.ins().f64const(2.0_f64.ln());
            builder.ins().fdiv(log_x, log2)
        }
        OpType::Log10 => {
            // log₁₀(x) = log(x) / log(10)
            let log_x = emit_log_approx(builder, input_vals[0]);
            let log10 = builder.ins().f64const(10.0_f64.ln());
            builder.ins().fdiv(log_x, log10)
        }
        OpType::Ln1p => {
            // ln(1 + x) - for now, use log(1 + x)
            let one = builder.ins().f64const(1.0);
            let one_plus_x = builder.ins().fadd(one, input_vals[0]);
            emit_log_approx(builder, one_plus_x)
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
        OpType::Div => builder.ins().fdiv(input_vals[0], input_vals[1]),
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

        // Distribution log PDFs that contribute to total log probability
        // The observed value is stored in the OpType, parameters come from inputs
        OpType::NormalObservationLogPdf { observed } => {
            trace!(
                "Emit normal log-pdf with observed={}, mean=input_vals[0], std=input_vals[1]",
                observed
            );
            let log_pdf = distributions::emit_normal_observation(
                builder,
                inputs,
                node_values,
                constrained_values,
                param_info,
                *observed,
            );
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::GammaObservationLogPdf { observed } => {
            trace!(
                "Emit gamma log-pdf with observed={}, shape=input_vals[0], rate=input_vals[1]",
                observed
            );
            let log_pdf = distributions::emit_gamma_observation(
                builder,
                inputs,
                node_values,
                constrained_values,
                param_info,
                *observed,
            );
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::BetaObservationLogPdf { observed } => {
            trace!(
                "Emit beta log-pdf with observed={}, alpha=input_vals[0], beta=input_vals[1]",
                observed
            );
            let log_pdf = distributions::emit_beta_observation(
                builder,
                inputs,
                node_values,
                constrained_values,
                param_info,
                *observed,
            );
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::BernoulliObservationLogPmf { observed } => {
            let log_pdf = distributions::emit_bernoulli_observation(
                builder,
                inputs,
                node_values,
                constrained_values,
                param_info,
                *observed,
            );
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::UniformObservationLogPdf { observed } => {
            trace!(
                "Emit uniform log-pdf with observed={}, low=input_vals[0], high=input_vals[1]",
                observed
            );
            let observed_val = builder.ins().f64const(*observed);
            let low = input_vals[0];
            let high = input_vals[1];
            // TODO: This should be emit_uniform_observation_log_prob once implemented
            let range = builder.ins().fsub(high, low);
            let log_range = crate::jit::ir_compiler::math::emit_log_approx(builder, range);
            let log_pdf = builder.ins().fneg(log_range);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }

        // Sample distributions need special handling - they use transformed values
        OpType::NormalSampleLogPdf => {
            // For priors, we need the CONSTRAINED value if the parameter has a transform
            let value = get_value_for_node(inputs[0], param_info, constrained_values, &input_vals);
            let mean_val = input_vals[1];
            let std_val = input_vals[2];
            let log_pdf = distributions::emit_normal_sample_log_prob(builder, value, mean_val, std_val);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::GammaSampleLogPdf => {
            let value = get_value_for_node(inputs[0], param_info, constrained_values, &input_vals);
            let shape_val = input_vals[1];
            let rate_val = input_vals[2];
            let log_pdf = distributions::emit_gamma_sample_log_prob(builder, value, shape_val, rate_val);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::BetaSampleLogPdf => {
            let value = get_value_for_node(inputs[0], param_info, constrained_values, &input_vals);
            let alpha_val = input_vals[1];
            let beta_val = input_vals[2];
            let log_pdf = distributions::emit_beta_sample_log_prob(builder, value, alpha_val, beta_val);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
        }
        OpType::UniformSampleLogPdf => {
            let value = get_value_for_node(inputs[0], param_info, constrained_values, &input_vals);
            let low_val = input_vals[1];
            let high_val = input_vals[2];
            let log_pdf = distributions::emit_uniform_sample_log_prob(builder, value, low_val, high_val);
            *log_prob = builder.ins().fadd(*log_prob, log_pdf);
            log_pdf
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

        // New distribution types - TODO: Implement proper handling
        OpType::ExponentialObservationLogPdf { .. }
        | OpType::LognormalObservationLogPdf { .. }
        | OpType::LaplaceObservationLogPdf { .. }
        | OpType::CauchyObservationLogPdf { .. }
        | OpType::StudentTObservationLogPdf { .. }
        | OpType::InverseGammaObservationLogPdf { .. }
        | OpType::HalfCauchyObservationLogPdf { .. }
        | OpType::ChiSquareObservationLogPdf { .. }
        | OpType::LogisticObservationLogPdf { .. }
        | OpType::WeibullObservationLogPdf { .. }
        | OpType::FDistributionObservationLogPdf { .. }
        | OpType::CategoricalObservationLogPmf { .. }
        | OpType::BinomialObservationLogPmf { .. }
        | OpType::GeometricObservationLogPmf { .. }
        | OpType::DiscreteUniformObservationLogPmf { .. }
        | OpType::NegativeBinomialObservationLogPmf { .. }
        | OpType::ExponentialSampleLogPdf
        | OpType::LognormalSampleLogPdf
        | OpType::LaplaceSampleLogPdf
        | OpType::CauchySampleLogPdf
        | OpType::StudentTSampleLogPdf
        | OpType::InverseGammaSampleLogPdf
        | OpType::HalfCauchySampleLogPdf
        | OpType::ChiSquareSampleLogPdf
        | OpType::LogisticSampleLogPdf
        | OpType::WeibullSampleLogPdf
        | OpType::FDistributionSampleLogPdf => {
            // Placeholder: these should call the corresponding distribution functions
            // TODO: Implement proper distribution handling using the functions from distributions module
            let zero = builder.ins().f64const(0.0);
            *log_prob = builder.ins().fadd(*log_prob, zero);
            zero
        }
    }
}

/// Get the appropriate value for a node based on whether it's a parameter with constraints.
///
/// For parameters with constraints, we use the constrained value when computing
/// prior log probabilities. For all other nodes, we use the regular computed value.
fn get_value_for_node(
    node_id: NodeId,
    param_info: &ParameterInfo,
    constrained_values: &FxHashMap<NodeId, Value>,
    input_vals: &[Value],
) -> Value {
    // Check if this is a parameter with a constraint
    if param_info.param_indices.contains_key(&node_id) {
        // Use constrained value for parameters
        *constrained_values.get(&node_id).unwrap_or(&input_vals[0])
    } else {
        // Use regular value for non-parameters
        input_vals[0]
    }
}
