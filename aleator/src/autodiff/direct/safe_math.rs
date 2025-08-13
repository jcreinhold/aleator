//! Safe mathematical operations with bounds checking and overflow protection.
//!
//! This module provides wrapper functions around mathematical operations
//! that include safety checks to prevent NaN, infinity, and overflow issues
//! that could corrupt gradient computations.

use cranelift::prelude::*;
use cranelift_frontend::FunctionBuilder;
use cranelift_module::Module;

use super::math::{emit_exp_libm, emit_log_libm, emit_sqrt_libm};

/// Emit safe logarithm with domain checking.
///
/// Ensures input is positive and finite before computing log.
/// Returns NaN for invalid inputs to preserve error propagation.
pub fn emit_safe_log<M: Module>(builder: &mut FunctionBuilder, module: &mut M, x: Value) -> Value {
    let epsilon = builder.ins().f64const(1e-15); // Minimum positive value

    // Check if x > epsilon (avoid log(0) which is -infinity)
    let is_positive = builder.ins().fcmp(FloatCC::GreaterThan, x, epsilon);

    // Check if x is finite
    let is_finite = emit_is_finite(builder, x);

    // Both conditions must be true
    let is_valid = builder.ins().band(is_positive, is_finite);

    // Compute log for valid inputs
    let log_result = emit_log_libm(builder, module, x);

    // Return NaN for invalid inputs
    let nan = builder.ins().f64const(f64::NAN);
    builder.ins().select(is_valid, log_result, nan)
}

/// Emit safe exponential with overflow checking.
///
/// Clamps input to prevent overflow/underflow and checks for finite input.
pub fn emit_safe_exp<M: Module>(builder: &mut FunctionBuilder, module: &mut M, x: Value) -> Value {
    // Clamp to prevent overflow: exp(700) ≈ 10^304, exp(-700) ≈ 10^-304
    let max_exp = builder.ins().f64const(700.0);
    let min_exp = builder.ins().f64const(-700.0);

    let is_finite = emit_is_finite(builder, x);

    // Clamp input to safe range
    let x_clamped = builder.ins().fmax(x, min_exp);
    let x_clamped = builder.ins().fmin(x_clamped, max_exp);

    let exp_result = emit_exp_libm(builder, module, x_clamped);

    // Return NaN for non-finite inputs
    let nan = builder.ins().f64const(f64::NAN);
    builder.ins().select(is_finite, exp_result, nan)
}

/// Emit safe square root with domain checking.
///
/// Ensures input is non-negative before computing sqrt.
pub fn emit_safe_sqrt<M: Module>(builder: &mut FunctionBuilder, module: &mut M, x: Value) -> Value {
    let zero = builder.ins().f64const(0.0);

    // Check if x >= 0
    let is_non_negative = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, x, zero);

    // Check if x is finite
    let is_finite = emit_is_finite(builder, x);

    let is_valid = builder.ins().band(is_non_negative, is_finite);

    let sqrt_result = emit_sqrt_libm(builder, module, x);

    // Return NaN for invalid inputs
    let nan = builder.ins().f64const(f64::NAN);
    builder.ins().select(is_valid, sqrt_result, nan)
}

/// Emit safe division with zero checking.
///
/// Checks for division by zero and non-finite operands.
pub fn emit_safe_div(builder: &mut FunctionBuilder, numerator: Value, denominator: Value) -> Value {
    let epsilon = builder.ins().f64const(1e-15);

    // Check if denominator is sufficiently far from zero
    let abs_denom = builder.ins().fabs(denominator);
    let is_nonzero = builder.ins().fcmp(FloatCC::GreaterThan, abs_denom, epsilon);

    // Check if both operands are finite
    let num_finite = emit_is_finite(builder, numerator);
    let denom_finite = emit_is_finite(builder, denominator);
    let both_finite = builder.ins().band(num_finite, denom_finite);

    let is_valid = builder.ins().band(is_nonzero, both_finite);

    let div_result = builder.ins().fdiv(numerator, denominator);

    // Return NaN for invalid operations
    let nan = builder.ins().f64const(f64::NAN);
    builder.ins().select(is_valid, div_result, nan)
}

/// Emit safe multiplication with overflow checking.
///
/// Checks for potential overflow in multiplication.
pub fn emit_safe_mul(builder: &mut FunctionBuilder, a: Value, b: Value) -> Value {
    // Check if both operands are finite
    let a_finite = emit_is_finite(builder, a);
    let b_finite = emit_is_finite(builder, b);
    let both_finite = builder.ins().band(a_finite, b_finite);

    // For very large numbers, check if multiplication would overflow
    let max_safe = builder.ins().f64const(1e150); // sqrt(f64::MAX) ≈ 1.3e154
    let abs_a = builder.ins().fabs(a);
    let abs_b = builder.ins().fabs(b);

    let a_safe = builder.ins().fcmp(FloatCC::LessThan, abs_a, max_safe);
    let b_safe = builder.ins().fcmp(FloatCC::LessThan, abs_b, max_safe);
    let no_overflow = builder.ins().band(a_safe, b_safe);

    let is_valid = builder.ins().band(both_finite, no_overflow);

    let mul_result = builder.ins().fmul(a, b);

    // Return NaN for invalid operations
    let nan = builder.ins().f64const(f64::NAN);
    builder.ins().select(is_valid, mul_result, nan)
}

/// Emit safe addition with overflow checking.
///
/// Checks for potential overflow in addition.
pub fn emit_safe_add(builder: &mut FunctionBuilder, a: Value, b: Value) -> Value {
    // Check if both operands are finite
    let a_finite = emit_is_finite(builder, a);
    let b_finite = emit_is_finite(builder, b);
    let both_finite = builder.ins().band(a_finite, b_finite);

    let add_result = builder.ins().fadd(a, b);

    // Check if result is finite (catches overflow)
    let result_finite = emit_is_finite(builder, add_result);

    let is_valid = builder.ins().band(both_finite, result_finite);

    // Return NaN for invalid operations
    let nan = builder.ins().f64const(f64::NAN);
    builder.ins().select(is_valid, add_result, nan)
}

/// Emit safe subtraction with overflow checking.
///
/// Checks for potential overflow in subtraction.
pub fn emit_safe_sub(builder: &mut FunctionBuilder, a: Value, b: Value) -> Value {
    // Check if both operands are finite
    let a_finite = emit_is_finite(builder, a);
    let b_finite = emit_is_finite(builder, b);
    let both_finite = builder.ins().band(a_finite, b_finite);

    let sub_result = builder.ins().fsub(a, b);

    // Check if result is finite (catches overflow)
    let result_finite = emit_is_finite(builder, sub_result);

    let is_valid = builder.ins().band(both_finite, result_finite);

    // Return NaN for invalid operations
    let nan = builder.ins().f64const(f64::NAN);
    builder.ins().select(is_valid, sub_result, nan)
}

/// Emit finite check for a floating-point value.
///
/// Returns true if the value is finite (not NaN, not infinity).
fn emit_is_finite(builder: &mut FunctionBuilder, x: Value) -> Value {
    // Check for NaN: x != x (NaN is the only value not equal to itself)
    let not_nan = builder.ins().fcmp(FloatCC::Equal, x, x);

    // Check for infinity by comparing with large finite values
    let pos_inf = builder.ins().f64const(f64::INFINITY);
    let neg_inf = builder.ins().f64const(f64::NEG_INFINITY);

    let not_pos_inf = builder.ins().fcmp(FloatCC::NotEqual, x, pos_inf);
    let not_neg_inf = builder.ins().fcmp(FloatCC::NotEqual, x, neg_inf);

    let not_infinite = builder.ins().band(not_pos_inf, not_neg_inf);

    builder.ins().band(not_nan, not_infinite)
}

/// Emit safe sigmoid with input clamping.
///
/// Clamps input to prevent overflow in exp computation.
pub fn emit_safe_sigmoid<M: Module>(builder: &mut FunctionBuilder, module: &mut M, x: Value) -> Value {
    // Clamp input to prevent overflow in exp(-x)
    let max_val = builder.ins().f64const(700.0);
    let min_val = builder.ins().f64const(-700.0);

    let is_finite = emit_is_finite(builder, x);

    let x_clamped = builder.ins().fmax(x, min_val);
    let x_clamped = builder.ins().fmin(x_clamped, max_val);

    let neg_x = builder.ins().fneg(x_clamped);
    let exp_neg_x = emit_safe_exp(builder, module, neg_x);
    let one = builder.ins().f64const(1.0);
    let one_plus_exp = builder.ins().fadd(one, exp_neg_x);
    let sigmoid_result = builder.ins().fdiv(one, one_plus_exp);

    // Return NaN for non-finite inputs
    let nan = builder.ins().f64const(f64::NAN);
    builder.ins().select(is_finite, sigmoid_result, nan)
}

/// Emit safe logit with domain checking.
///
/// Ensures input is in (0, 1) before computing logit.
pub fn emit_safe_logit<M: Module>(builder: &mut FunctionBuilder, module: &mut M, p: Value) -> Value {
    let one = builder.ins().f64const(1.0);
    let epsilon = builder.ins().f64const(1e-15);

    // Check if p is in (epsilon, 1-epsilon)
    let p_min = builder.ins().fcmp(FloatCC::GreaterThan, p, epsilon);
    let one_minus_epsilon = builder.ins().fsub(one, epsilon);
    let p_max = builder.ins().fcmp(FloatCC::LessThan, p, one_minus_epsilon);
    let in_domain = builder.ins().band(p_min, p_max);

    let is_finite = emit_is_finite(builder, p);
    let is_valid = builder.ins().band(in_domain, is_finite);

    // Compute logit for valid inputs
    let one_minus_p = builder.ins().fsub(one, p);
    let ratio = emit_safe_div(builder, p, one_minus_p);
    let logit_result = emit_safe_log(builder, module, ratio);

    // Return NaN for invalid inputs
    let nan = builder.ins().f64const(f64::NAN);
    builder.ins().select(is_valid, logit_result, nan)
}

/// Emit safe softplus with overflow protection.
///
/// Uses numerically stable implementation: softplus(x) = max(0, x) + log(1 + exp(-|x|))
pub fn emit_safe_softplus<M: Module>(builder: &mut FunctionBuilder, module: &mut M, x: Value) -> Value {
    let zero = builder.ins().f64const(0.0);
    let one = builder.ins().f64const(1.0);

    let is_finite = emit_is_finite(builder, x);

    // Use numerically stable implementation
    let abs_x = builder.ins().fabs(x);
    let neg_abs_x = builder.ins().fneg(abs_x);
    let exp_neg_abs_x = emit_safe_exp(builder, module, neg_abs_x);
    let one_plus_exp = builder.ins().fadd(one, exp_neg_abs_x);
    let log_term = emit_safe_log(builder, module, one_plus_exp);

    let max_zero_x = builder.ins().fmax(zero, x);
    let softplus_result = builder.ins().fadd(max_zero_x, log_term);

    // Return NaN for non-finite inputs
    let nan = builder.ins().f64const(f64::NAN);
    builder.ins().select(is_finite, softplus_result, nan)
}

/// Configuration for mathematical safety checks.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)] // Configuration struct legitimately needs multiple boolean flags
pub struct SafetyConfig {
    /// Enable domain checking for mathematical functions
    pub check_domains: bool,
    /// Enable overflow/underflow checking
    pub check_overflow: bool,
    /// Enable finite number checking
    pub check_finite: bool,
    /// Use safe implementations by default
    pub use_safe_by_default: bool,
}

impl Default for SafetyConfig {
    fn default() -> Self {
        Self {
            check_domains: true,
            check_overflow: true,
            check_finite: true,
            use_safe_by_default: true,
        }
    }
}

impl SafetyConfig {
    /// Create a configuration with all safety checks disabled (for performance).
    pub fn unsafe_fast() -> Self {
        Self {
            check_domains: false,
            check_overflow: false,
            check_finite: false,
            use_safe_by_default: false,
        }
    }

    /// Create a configuration with minimal safety checks.
    pub fn minimal_safety() -> Self {
        Self {
            check_domains: true,
            check_overflow: false,
            check_finite: false,
            use_safe_by_default: false,
        }
    }
}
