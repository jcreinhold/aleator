//! Memory operations for forward pass compilation.
//!
//! This module handles memory-related operations including:
//! - Loading parameters from input arrays
//! - Loading constant values
//! - Memory load operations with proper addressing
//! - Memory store operations (currently traced only)

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unreachable)] // Valid: caller ensures only memory instructions are passed

use cranelift_codegen::ir::{InstBuilder, MemFlags, Value, types as ir_types};
use cranelift_frontend::FunctionBuilder;
use fxhash::FxHashMap;

use crate::autodiff::compilation::ir::{Instruction, TypedReg};

/// Handles memory operation instruction compilation.
pub fn compile_memory_instruction(
    inst: &Instruction,
    builder: &mut FunctionBuilder,
    reg_values: &mut FxHashMap<u32, Value>,
    params_ptr: Value,
    memory_ptr: Value,
) {
    match inst {
        Instruction::LoadParam { dest, param_idx } => {
            let value = compile_load_param(builder, params_ptr, *param_idx);
            reg_values.insert(dest.reg(), value);
        }

        Instruction::LoadConst { dest, value } => {
            let const_val = builder.ins().f64const(*value);
            reg_values.insert(dest.reg(), const_val);
        }

        Instruction::Load { dest, src_ptr } => {
            let value = compile_load_from_memory(builder, reg_values, memory_ptr, src_ptr);
            reg_values.insert(dest.reg(), value);
        }

        Instruction::Store { dest_ptr: _, value: _ } => {
            // We'll store values during execution for gradient computation
            // For now, skip explicit stores
            tracing::trace!("Store instruction not implemented - skipping for now");
        }

        _ => {
            // Should not reach here if called correctly
            unreachable!("Non-memory instruction passed to memory handler");
        }
    }
}

/// Compiles parameter loading from input array.
fn compile_load_param(builder: &mut FunctionBuilder, params_ptr: Value, param_idx: usize) -> Value {
    let float_type = ir_types::F64;
    // Load parameter from params array
    let offset = (param_idx * 8) as i32; // f64 is 8 bytes
    let addr = builder.ins().iadd_imm(params_ptr, i64::from(offset));
    builder.ins().load(float_type, MemFlags::new(), addr, 0)
}

/// Compiles memory load operation with proper addressing.
fn compile_load_from_memory(
    builder: &mut FunctionBuilder,
    reg_values: &FxHashMap<u32, Value>,
    memory_ptr: Value,
    src_ptr: &TypedReg,
) -> Value {
    let float_type = ir_types::F64;
    // Load from memory at specified offset
    // src_ptr is a register containing the offset index
    // Get the register value that contains the offset
    let offset_reg = reg_values[&src_ptr.reg()];
    // Multiply by 8 to get byte offset (f64 is 8 bytes)
    let eight = builder.ins().f64const(8.0);
    let byte_offset = builder.ins().fmul(offset_reg, eight);
    // Convert to integer for address calculation
    let byte_offset_int = builder.ins().fcvt_to_sint(ir_types::I64, byte_offset);
    let addr = builder.ins().iadd(memory_ptr, byte_offset_int);
    builder.ins().load(float_type, MemFlags::new(), addr, 0)
}

/// Checks if an instruction is a memory operation.
pub fn is_memory_instruction(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::LoadParam { .. }
            | Instruction::LoadConst { .. }
            | Instruction::Load { .. }
            | Instruction::Store { .. }
    )
}
