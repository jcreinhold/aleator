//! Domain checking for mathematical operations.
//!
//! This module provides functions to emit runtime domain checks
//! for mathematical operations when safety checking is enabled.
//!
//! The implementation supports two modes:
//! - Record-only: Records errors and lets NaN/infinity propagate (default)
//! - Safe-value: Records errors and returns a safe value instead of NaN
//!
//! This uses Cranelift's control flow primitives to conditionally
//! record errors only when domain violations occur.

use std::f64::consts::{LN_2, LN_10};

use cranelift::prelude::*;
use cranelift_codegen::ir::FuncRef;

use crate::infrastructure::ir::Expr;

/// Emit a domain check for a mathematical operation if needed.
///
/// When domain checking is enabled, this function:
/// 1. Checks if inputs would cause domain violations
/// 2. Records errors when violations occur
/// 3. Returns a safe computation result to prevent NaN/infinity propagation
///
/// # Safe Value Strategy
/// - Log operations: Return -1e10 (large negative but finite)
/// - Sqrt operations: Return 0.0
/// - Division: Return 1.0 (neutral multiplicative value)
///
/// This ensures computations can continue without crashing while still
/// recording that an error occurred.
pub fn emit_domain_check(
    builder: &mut FunctionBuilder<'_>,
    expr: &Expr,
    inputs: &[Value],
    check_domains: bool,
    error_record_func: Option<FuncRef>,
) -> Option<Value> {
    if !check_domains || error_record_func.is_none() {
        return None;
    }

    let error_func = error_record_func.unwrap();

    match expr {
        Expr::Log | Expr::Log2 | Expr::Log10 | Expr::Ln1p => {
            let input = inputs[0];
            let threshold = if matches!(expr, Expr::Ln1p) {
                builder.ins().f64const(-1.0)
            } else {
                builder.ins().f64const(0.0)
            };

            // Check if input is valid
            let is_valid = builder.ins().fcmp(FloatCC::GreaterThan, input, threshold);

            // We'll use a conditional select instead of phi nodes
            // First compute what the result would be if valid
            use crate::jit::ir_compiler::math::emit_log_approx;
            #[allow(clippy::unreachable)] // The wildcard is unreachable because we've already checked the input
            let computed_result = match expr {
                Expr::Log => emit_log_approx(builder, input),
                Expr::Log2 => {
                    // Avoid recomputation by using a safe approximation
                    let safe_input = builder.ins().fmax(input, threshold);
                    let log_x = emit_log_approx(builder, safe_input);
                    let ln_2 = builder.ins().f64const(LN_2);
                    builder.ins().fdiv(log_x, ln_2)
                }
                Expr::Log10 => {
                    let safe_input = builder.ins().fmax(input, threshold);
                    let log_x = emit_log_approx(builder, safe_input);
                    let ln_10 = builder.ins().f64const(LN_10);
                    builder.ins().fdiv(log_x, ln_10)
                }
                Expr::Ln1p => {
                    let one = builder.ins().f64const(1.0);
                    let safe_input = builder.ins().fmax(input, threshold);
                    let x_plus_one = builder.ins().fadd(safe_input, one);
                    emit_log_approx(builder, x_plus_one)
                }
                _ => unreachable!(),
            };

            // Create blocks for conditional error recording
            let error_block = builder.create_block();
            let continue_block = builder.create_block();

            // Branch based on validity
            builder.ins().brif(is_valid, continue_block, &[], error_block, &[]);

            // Error block: record the error
            builder.switch_to_block(error_block);
            builder.seal_block(error_block);

            let error_kind = builder.ins().iconst(types::I32, 0); // LogOfNonPositive
            let op_type_code = builder.ins().iconst(types::I32, expr_to_code(expr));
            builder.ins().call(error_func, &[error_kind, op_type_code, input]);
            builder.ins().jump(continue_block, &[]);

            // Continue block
            builder.switch_to_block(continue_block);
            builder.seal_block(continue_block);

            // Use conditional select to return safe value on error
            let safe_value = builder.ins().f64const(-1e10);
            let result = builder.ins().select(is_valid, computed_result, safe_value);
            return Some(result);
        }

        Expr::Sqrt => {
            let input = inputs[0];
            let zero = builder.ins().f64const(0.0);
            let is_valid = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, input, zero);

            // Compute sqrt of abs(input) to avoid NaN
            let abs_input = builder.ins().fabs(input);
            let computed_result = builder.ins().sqrt(abs_input);

            // Create blocks for conditional error recording
            let error_block = builder.create_block();
            let continue_block = builder.create_block();

            // Branch based on validity
            builder.ins().brif(is_valid, continue_block, &[], error_block, &[]);

            // Error block: record the error
            builder.switch_to_block(error_block);
            builder.seal_block(error_block);

            let error_kind = builder.ins().iconst(types::I32, 2); // SqrtOfNegative
            let op_type_code = builder.ins().iconst(types::I32, expr_to_code(expr));
            builder.ins().call(error_func, &[error_kind, op_type_code, input]);
            builder.ins().jump(continue_block, &[]);

            // Continue block
            builder.switch_to_block(continue_block);
            builder.seal_block(continue_block);

            // Use conditional select to return safe value on error
            let safe_value = builder.ins().f64const(0.0);
            let result = builder.ins().select(is_valid, computed_result, safe_value);
            return Some(result);
        }

        Expr::Div => {
            let numerator = inputs[0];
            let divisor = inputs[1];
            let zero = builder.ins().f64const(0.0);
            let is_nonzero = builder.ins().fcmp(FloatCC::NotEqual, divisor, zero);

            // Compute division with a safe divisor to avoid NaN
            let epsilon = builder.ins().f64const(1e-10);
            let safe_divisor = builder.ins().select(is_nonzero, divisor, epsilon);
            let computed_result = builder.ins().fdiv(numerator, safe_divisor);

            // Create blocks for conditional error recording
            let error_block = builder.create_block();
            let continue_block = builder.create_block();

            // Branch based on validity (note: we check is_nonzero, so branch if valid)
            builder.ins().brif(is_nonzero, continue_block, &[], error_block, &[]);

            // Error block: record the error
            builder.switch_to_block(error_block);
            builder.seal_block(error_block);

            let error_kind = builder.ins().iconst(types::I32, 1); // DivisionByZero
            let op_type_code = builder.ins().iconst(types::I32, expr_to_code(expr));
            builder.ins().call(error_func, &[error_kind, op_type_code, divisor]);
            builder.ins().jump(continue_block, &[]);

            // Continue block
            builder.switch_to_block(continue_block);
            builder.seal_block(continue_block);

            // Use conditional select to return safe value on error
            let safe_value = builder.ins().f64const(1.0);
            let result = builder.ins().select(is_nonzero, computed_result, safe_value);
            return Some(result);
        }

        _ => {}
    }

    None // Domain checks don't modify the computation result
}

/// Convert `OpType` to a numeric code for error recording.
fn expr_to_code(op: &Expr) -> i64 {
    match op {
        Expr::Log => 1,
        Expr::Log2 => 2,
        Expr::Log10 => 3,
        Expr::Ln1p => 4,
        Expr::Sqrt => 5,
        Expr::Div => 6,
        _ => 0,
    }
}

// Removed unused is_finite function

/// External function signature for error recording.
/// This is called from JIT code to record math errors.
///
/// With conditional execution in place, this function is only called
/// when an actual domain violation occurs, so no internal checking is needed.
#[cfg(debug_assertions)]
pub extern "C" fn jit_record_math_error(error_kind: i32, op_type: i32, input_value: f64) {
    use crate::infrastructure::debug::{MathErrorKind, record_math_error};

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

#[cfg(test)]
mod tests {
    use super::*;
    use cranelift_codegen::Context;
    use cranelift_codegen::ir::{AbiParam, ExtFuncData, ExternalName, Signature, UserExternalName};
    use cranelift_codegen::isa::CallConv;

    /// Test helper to create a minimal function builder for testing
    fn create_test_builder() -> (Context, FunctionBuilderContext) {
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(types::F64));
        sig.returns.push(AbiParam::new(types::F64));

        let mut ctx = Context::new();
        ctx.func.signature = sig;

        let func_ctx = FunctionBuilderContext::new();
        (ctx, func_ctx)
    }

    #[test]
    fn test_domain_check_log_creates_conditional_blocks() {
        let (mut ctx, mut func_ctx) = create_test_builder();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);

        // Create a mock error function
        let error_sig = {
            let mut sig = Signature::new(CallConv::SystemV);
            sig.params.push(AbiParam::new(types::I32)); // error_kind
            sig.params.push(AbiParam::new(types::I32)); // op_type
            sig.params.push(AbiParam::new(types::F64)); // input_value
            sig
        };
        let sig_ref = builder.func.dfg.signatures.push(error_sig);
        let user_ref = builder.func.declare_imported_user_function(UserExternalName::default());
        let error_func = builder.func.import_function(ExtFuncData {
            name: ExternalName::user(user_ref),
            signature: sig_ref,
            colocated: false,
        });

        let entry_block = builder.create_block();
        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        let input = builder.ins().f64const(-1.0);

        // Emit domain check for log operation with error function
        let result = emit_domain_check(
            &mut builder,
            &Expr::Log,
            &[input],
            true,             // check_domains enabled
            Some(error_func), // Provide error function
        );

        // Finish the function properly
        let zero = builder.ins().f64const(0.0);
        builder.ins().return_(&[zero]);
        builder.finalize();

        // Should return Some value since domain checking returns safe values
        assert!(result.is_some());

        // Should have created additional blocks for conditional execution
        // Entry block + error block + continue block = 3 blocks minimum
        let final_block_count = ctx.func.layout.blocks().count();
        assert!(
            final_block_count >= 3,
            "Expected at least 3 blocks for conditional execution (entry + error + continue), got {final_block_count}"
        );
    }

    #[test]
    fn test_domain_check_disabled_no_blocks() {
        let (mut ctx, mut func_ctx) = create_test_builder();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);

        let entry_block = builder.create_block();
        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        let input = builder.ins().f64const(-1.0);

        // Emit domain check with checking disabled
        let result = emit_domain_check(
            &mut builder,
            &Expr::Log,
            &[input],
            false, // check_domains disabled
            None,
        );

        assert!(result.is_none());

        // Should only have the entry block
        let block_count = ctx.func.layout.blocks().count();
        assert_eq!(block_count, 1, "Expected only entry block when checks disabled");
    }

    #[test]
    fn test_domain_check_sqrt_negative() {
        let (mut ctx, mut func_ctx) = create_test_builder();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);

        // Create a mock error function
        let error_sig = {
            let mut sig = Signature::new(CallConv::SystemV);
            sig.params.push(AbiParam::new(types::I32));
            sig.params.push(AbiParam::new(types::I32));
            sig.params.push(AbiParam::new(types::F64));
            sig
        };
        let sig_ref = builder.func.dfg.signatures.push(error_sig);
        let user_ref = builder.func.declare_imported_user_function(UserExternalName::default());
        let error_func = builder.func.import_function(ExtFuncData {
            name: ExternalName::user(user_ref),
            signature: sig_ref,
            colocated: false,
        });

        let entry_block = builder.create_block();
        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        let input = builder.ins().f64const(-4.0);

        // Emit domain check for sqrt of negative
        emit_domain_check(&mut builder, &Expr::Sqrt, &[input], true, Some(error_func));

        // Finish the function
        let zero = builder.ins().f64const(0.0);
        builder.ins().return_(&[zero]);
        builder.finalize();

        // Verify blocks were created for conditional execution
        let block_count = ctx.func.layout.blocks().count();
        assert!(block_count >= 3, "Expected conditional blocks for sqrt domain check");
    }

    #[test]
    fn test_domain_check_div_by_zero() {
        let (mut ctx, mut func_ctx) = create_test_builder();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);

        // Create a mock error function
        let error_sig = {
            let mut sig = Signature::new(CallConv::SystemV);
            sig.params.push(AbiParam::new(types::I32));
            sig.params.push(AbiParam::new(types::I32));
            sig.params.push(AbiParam::new(types::F64));
            sig
        };
        let sig_ref = builder.func.dfg.signatures.push(error_sig);
        let user_ref = builder.func.declare_imported_user_function(UserExternalName::default());
        let error_func = builder.func.import_function(ExtFuncData {
            name: ExternalName::user(user_ref),
            signature: sig_ref,
            colocated: false,
        });

        let entry_block = builder.create_block();
        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        let numerator = builder.ins().f64const(1.0);
        let zero = builder.ins().f64const(0.0);

        // Emit domain check for division by zero
        emit_domain_check(&mut builder, &Expr::Div, &[numerator, zero], true, Some(error_func));

        // Finish the function
        let zero = builder.ins().f64const(0.0);
        builder.ins().return_(&[zero]);
        builder.finalize();

        // Verify blocks were created for conditional execution
        let block_count = ctx.func.layout.blocks().count();
        assert!(
            block_count >= 3,
            "Expected conditional blocks for division domain check"
        );
    }

    #[test]
    fn test_domain_check_ln1p_threshold() {
        let (mut ctx, mut func_ctx) = create_test_builder();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);

        // Create a mock error function
        let error_sig = {
            let mut sig = Signature::new(CallConv::SystemV);
            sig.params.push(AbiParam::new(types::I32));
            sig.params.push(AbiParam::new(types::I32));
            sig.params.push(AbiParam::new(types::F64));
            sig
        };
        let sig_ref = builder.func.dfg.signatures.push(error_sig);
        let user_ref = builder.func.declare_imported_user_function(UserExternalName::default());
        let error_func = builder.func.import_function(ExtFuncData {
            name: ExternalName::user(user_ref),
            signature: sig_ref,
            colocated: false,
        });

        let entry_block = builder.create_block();
        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        // ln1p has different threshold (-1.0 instead of 0.0)
        let input = builder.ins().f64const(-1.5);

        emit_domain_check(&mut builder, &Expr::Ln1p, &[input], true, Some(error_func));

        // Finish the function
        let zero = builder.ins().f64const(0.0);
        builder.ins().return_(&[zero]);
        builder.finalize();

        // Verify blocks were created
        let block_count = ctx.func.layout.blocks().count();
        assert!(block_count >= 3, "Expected conditional blocks for ln1p domain check");
    }

    #[test]
    fn test_expr_to_code_mapping() {
        assert_eq!(expr_to_code(&Expr::Log), 1);
        assert_eq!(expr_to_code(&Expr::Log2), 2);
        assert_eq!(expr_to_code(&Expr::Log10), 3);
        assert_eq!(expr_to_code(&Expr::Ln1p), 4);
        assert_eq!(expr_to_code(&Expr::Sqrt), 5);
        assert_eq!(expr_to_code(&Expr::Div), 6);
        assert_eq!(expr_to_code(&Expr::Add), 0); // Unsupported operation
    }

    #[test]
    fn test_no_domain_check_for_safe_operations() {
        let (mut ctx, mut func_ctx) = create_test_builder();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);

        let entry_block = builder.create_block();
        builder.switch_to_block(entry_block);
        builder.seal_block(entry_block);

        let a = builder.ins().f64const(1.0);
        let b = builder.ins().f64const(2.0);

        // Operations like Add don't need domain checks
        emit_domain_check(&mut builder, &Expr::Add, &[a, b], true, None);

        // Should only have entry block (no conditional blocks created)
        let block_count = ctx.func.layout.blocks().count();
        assert_eq!(block_count, 1, "No blocks should be created for safe operations");
    }
}
