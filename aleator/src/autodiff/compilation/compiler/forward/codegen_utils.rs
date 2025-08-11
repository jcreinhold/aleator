//! Common code generation utilities for forward pass compilation.
//!
//! This module provides shared utilities, constants, and helper functions
//! used across different instruction compilation modules.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use cranelift_codegen::ir::{InstBuilder, Value};
use cranelift_frontend::FunctionBuilder;
use cranelift_jit::JITModule;
use cranelift_module::Module;

/// Mathematical constants used in code generation.
///
/// These constants are preserved for future optimizations where we may need
/// precise mathematical values for numerical stability (e.g., log(2π) in normal PDF).
#[allow(dead_code)]
pub struct MathConstants;

impl MathConstants {
    /// Natural logarithm of 2π: ln(2π) ≈ 1.8378770664093453
    #[allow(dead_code)]
    pub const LOG_2PI: f64 = 1.837_877_066_409_345_3;

    /// Maximum safe argument for `exp()` to prevent overflow
    #[allow(dead_code)]
    pub const MAX_EXP_ARG: f64 = 709.0;

    /// Minimum safe argument for `exp()` to prevent underflow
    #[allow(dead_code)]
    pub const MIN_EXP_ARG: f64 = -745.0;

    /// Small epsilon for numerical stability
    #[allow(dead_code)]
    pub const EPSILON: f64 = 1e-8;
}

/// Code generation helper functions.
///
/// These helpers are preserved for future JIT optimizations where we may need
/// safe function calls, constant creation, and special function approximations.
#[allow(dead_code)]
pub struct CodegenHelpers;

impl CodegenHelpers {
    /// Creates common mathematical constants as Cranelift values.
    #[allow(dead_code)]
    pub fn create_common_constants(builder: &mut FunctionBuilder) -> CommonConstants {
        CommonConstants {
            zero: builder.ins().f64const(0.0),
            one: builder.ins().f64const(1.0),
            neg_one: builder.ins().f64const(-1.0),
            half: builder.ins().f64const(0.5),
            neg_half: builder.ins().f64const(-0.5),
            two: builder.ins().f64const(2.0),
            twelve: builder.ins().f64const(12.0),
            log_2pi: builder.ins().f64const(MathConstants::LOG_2PI),
            epsilon: builder.ins().f64const(MathConstants::EPSILON),
            pos_inf: builder.ins().f64const(f64::INFINITY),
            neg_inf: builder.ins().f64const(f64::NEG_INFINITY),
            nan: builder.ins().f64const(f64::NAN),
        }
    }

    /// Safely calls the log function if available, returns fallback value otherwise.
    #[allow(dead_code)]
    pub fn safe_log_call(
        builder: &mut FunctionBuilder,
        module: &mut JITModule,
        log_func: Option<cranelift_module::FuncId>,
        operand: Value,
        fallback_msg: &str,
        fallback_value: f64,
    ) -> Value {
        if let Some(log_func_id) = log_func {
            let log_ref = module.declare_func_in_func(log_func_id, builder.func);
            let call_inst = builder.ins().call(log_ref, &[operand]);
            builder.inst_results(call_inst)[0]
        } else {
            tracing::error!("{} - using {} fallback", fallback_msg, fallback_value);
            builder.ins().f64const(fallback_value)
        }
    }

    /// Safely calls the exp function if available, returns fallback value otherwise.
    #[allow(dead_code)]
    pub fn safe_exp_call(
        builder: &mut FunctionBuilder,
        module: &mut JITModule,
        exp_func: Option<cranelift_module::FuncId>,
        operand: Value,
        fallback_msg: &str,
        fallback_value: f64,
    ) -> Value {
        if let Some(exp_func_id) = exp_func {
            let exp_ref = module.declare_func_in_func(exp_func_id, builder.func);
            let call_inst = builder.ins().call(exp_ref, &[operand]);
            builder.inst_results(call_inst)[0]
        } else {
            tracing::error!("{} - using {} fallback", fallback_msg, fallback_value);
            builder.ins().f64const(fallback_value)
        }
    }

    /// Computes Stirling's approximation for log(Gamma(alpha)) with correction term.
    /// log(Gamma(alpha)) ≈ (alpha - 0.5) * log(alpha) - alpha + 0.5 * log(2π) + 1/(12*alpha)
    #[allow(dead_code)]
    pub fn stirling_log_gamma_approximation(
        builder: &mut FunctionBuilder,
        module: &mut JITModule,
        log_func: Option<cranelift_module::FuncId>,
        alpha: Value,
        constants: &CommonConstants,
    ) -> Value {
        // (alpha - 0.5) * log(alpha)
        let alpha_minus_half = builder.ins().fsub(alpha, constants.half);
        let log_alpha = Self::safe_log_call(
            builder,
            module,
            log_func,
            alpha,
            "Log function not available for Stirling's approximation",
            0.0,
        );
        let term1 = builder.ins().fmul(alpha_minus_half, log_alpha);

        // -alpha
        let term2 = builder.ins().fneg(alpha);

        // 0.5 * log(2π)
        let half_log_2pi = builder.ins().fmul(constants.half, constants.log_2pi);

        // 1/(12*alpha) correction term
        let twelve_alpha = builder.ins().fmul(constants.twelve, alpha);
        let correction = builder.ins().fdiv(constants.one, twelve_alpha);

        // Sum all terms
        let partial1 = builder.ins().fadd(term1, term2);
        let partial2 = builder.ins().fadd(partial1, half_log_2pi);
        builder.ins().fadd(partial2, correction)
    }
}

/// Pre-computed common constants for efficient access.
///
/// Storing pre-computed Cranelift values avoids redundant constant creation
/// in hot paths. Preserved for future optimization passes.
#[allow(dead_code)]
pub struct CommonConstants {
    pub zero: Value,
    pub one: Value,
    pub neg_one: Value,
    pub half: Value,
    pub neg_half: Value,
    pub two: Value,
    pub twelve: Value,
    pub log_2pi: Value,
    pub epsilon: Value,
    pub pos_inf: Value,
    pub neg_inf: Value,
    pub nan: Value,
}

/// Safe bounds checking utilities.
///
/// These utilities provide numerical stability checks for mathematical operations.
/// Preserved for future use when we need defensive programming against edge cases.
#[allow(dead_code)]
pub struct BoundsChecking;

impl BoundsChecking {
    /// Checks if a value is within safe bounds for exponential function.
    #[allow(dead_code)]
    pub fn check_exp_bounds(builder: &mut FunctionBuilder, value: Value) -> (Value, Value) {
        let max_arg = builder.ins().f64const(MathConstants::MAX_EXP_ARG);
        let min_arg = builder.ins().f64const(MathConstants::MIN_EXP_ARG);

        let is_too_large = builder
            .ins()
            .fcmp(cranelift_codegen::ir::condcodes::FloatCC::GreaterThan, value, max_arg);
        let is_too_small = builder
            .ins()
            .fcmp(cranelift_codegen::ir::condcodes::FloatCC::LessThan, value, min_arg);

        (is_too_large, is_too_small)
    }

    /// Checks if a value is positive (for logarithm safety).
    #[allow(dead_code)]
    pub fn check_log_bounds(
        builder: &mut FunctionBuilder,
        value: Value,
        constants: &CommonConstants,
    ) -> (Value, Value) {
        let is_positive = builder.ins().fcmp(
            cranelift_codegen::ir::condcodes::FloatCC::GreaterThan,
            value,
            constants.zero,
        );
        let is_zero = builder
            .ins()
            .fcmp(cranelift_codegen::ir::condcodes::FloatCC::Equal, value, constants.zero);

        (is_positive, is_zero)
    }

    /// Clamps a value to avoid numerical issues in [epsilon, 1-epsilon].
    #[allow(dead_code)]
    pub fn clamp_to_unit_interval(builder: &mut FunctionBuilder, value: Value, constants: &CommonConstants) -> Value {
        let one_minus_eps = builder.ins().fsub(constants.one, constants.epsilon);
        let x_low = builder.ins().fmax(value, constants.epsilon);
        builder.ins().fmin(x_low, one_minus_eps)
    }
}
