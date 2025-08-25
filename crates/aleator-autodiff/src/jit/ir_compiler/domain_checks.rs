//! Domain checking for mathematical operations.
//!
//! This module provides functions to emit runtime domain checks
//! for mathematical operations when safety checking is enabled.
//!
//! NOTE: Full domain checking with control flow is complex in Cranelift.
//! This is a simplified implementation that records errors but doesn't
//! prevent NaN propagation. A full implementation would require:
//! 1. Proper block argument handling
//! 2. More complex control flow patterns
//! 3. Integration with Cranelift's SSA construction

use cranelift::prelude::*;
use cranelift_codegen::ir::FuncRef;

use crate::infrastructure::ir::OpType;

/// Emit a domain check for a mathematical operation if needed.
///
/// Returns None currently - full implementation pending.
/// When enabled, this will record errors to the debug context.
pub fn emit_domain_check(
    builder: &mut FunctionBuilder,
    op: &OpType,
    inputs: &[Value],
    check_domains: bool,
    error_record_func: Option<FuncRef>,
) -> Option<Value> {
    if !check_domains || error_record_func.is_none() {
        return None;
    }

    let error_func = error_record_func.unwrap();

    // Simplified implementation: Just check and record errors,
    // but don't alter control flow
    match op {
        OpType::Log | OpType::Log2 | OpType::Log10 | OpType::Ln1p => {
            let input = inputs[0];
            let threshold = if matches!(op, OpType::Ln1p) {
                builder.ins().f64const(-1.0)
            } else {
                builder.ins().f64const(0.0)
            };

            // Check if input is valid
            let is_valid = builder.ins().fcmp(FloatCC::GreaterThan, input, threshold);
            // Convert boolean to int - Cranelift uses bmask
            let is_valid_int = builder.ins().bmask(types::I32, is_valid);

            // If invalid (is_valid == 0), record error
            // This is a simplified approach - doesn't prevent NaN propagation
            let zero = builder.ins().iconst(types::I32, 0);
            let _is_invalid = builder.ins().icmp(IntCC::Equal, is_valid_int, zero);

            // Convert boolean to integer for conditional execution
            let error_kind = builder.ins().iconst(types::I32, 0); // LogOfNonPositive
            let op_type_code = builder.ins().iconst(types::I32, op_type_to_code(op));

            // TODO: Proper conditional execution would require control flow
            // For now, we always call but the function can check internally
            builder.ins().call(error_func, &[error_kind, op_type_code, input]);
        }

        OpType::Sqrt => {
            let input = inputs[0];
            let zero = builder.ins().f64const(0.0);
            let is_valid = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, input, zero);
            // Convert boolean to int - Cranelift uses bmask
            let is_valid_int = builder.ins().bmask(types::I32, is_valid);

            let zero_int = builder.ins().iconst(types::I32, 0);
            let _is_invalid = builder.ins().icmp(IntCC::Equal, is_valid_int, zero_int);

            let error_kind = builder.ins().iconst(types::I32, 2); // SqrtOfNegative
            let op_type_code = builder.ins().iconst(types::I32, op_type_to_code(op));

            // TODO: Conditional execution
            builder.ins().call(error_func, &[error_kind, op_type_code, input]);
        }

        OpType::Div => {
            let divisor = inputs[1];
            let zero = builder.ins().f64const(0.0);
            let is_nonzero = builder.ins().fcmp(FloatCC::NotEqual, divisor, zero);
            let is_nonzero_int = builder.ins().bmask(types::I32, is_nonzero);

            let zero_int = builder.ins().iconst(types::I32, 0);
            let _is_zero = builder.ins().icmp(IntCC::Equal, is_nonzero_int, zero_int);

            let error_kind = builder.ins().iconst(types::I32, 1); // DivisionByZero
            let op_type_code = builder.ins().iconst(types::I32, op_type_to_code(op));

            // TODO: Conditional execution
            builder.ins().call(error_func, &[error_kind, op_type_code, divisor]);
        }

        _ => {}
    }

    None // Simplified version doesn't modify the result
}

/// Convert `OpType` to a numeric code for error recording.
fn op_type_to_code(op: &OpType) -> i64 {
    match op {
        OpType::Log => 1,
        OpType::Log2 => 2,
        OpType::Log10 => 3,
        OpType::Ln1p => 4,
        OpType::Sqrt => 5,
        OpType::Div => 6,
        _ => 0,
    }
}

// Removed unused is_finite function

/// External function signature for error recording.
/// This is called from JIT code to record math errors.
/// The function checks internally if the error is valid.
#[cfg(debug_assertions)]
pub extern "C" fn jit_record_math_error(error_kind: i32, op_type: i32, input_value: f64) {
    use crate::infrastructure::debug::{MathErrorKind, record_math_error};

    // Check if we should record based on the value
    let should_record = match error_kind {
        0 => input_value <= 0.0, // LogOfNonPositive
        1 => input_value == 0.0, // DivisionByZero
        2 => input_value < 0.0,  // SqrtOfNegative
        _ => false,
    };

    if !should_record {
        return;
    }

    let kind = match error_kind {
        0 => MathErrorKind::LogOfNonPositive,
        1 => MathErrorKind::DivisionByZero,
        2 => MathErrorKind::SqrtOfNegative,
        3 => MathErrorKind::InvalidBetaParams,
        4 => MathErrorKind::InvalidGammaParams,
        _ => return,
    };

    let operation = match op_type {
        1 => "log",
        2 => "log2",
        3 => "log10",
        4 => "ln1p",
        5 => "sqrt",
        6 => "div",
        _ => "unknown",
    };

    record_math_error(kind, operation, vec![input_value]);
}

#[cfg(not(debug_assertions))]
pub extern "C" fn jit_record_math_error(_error_kind: i32, _op_type: i32, _input_value: f64) {
    // No-op in release builds
}
