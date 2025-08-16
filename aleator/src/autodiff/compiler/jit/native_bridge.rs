//! Bridge between JIT compiler and native transform functions.
//!
//! This module enables the JIT compiler to call pre-compiled native
//! functions, eliminating IR generation overhead for transforms.
//!
//! Design rationale: We register native Rust functions as external symbols
//! that Cranelift can call directly. This avoids generating 31-43 IR
//! instructions per transform, instead emitting a single call instruction.

use cranelift::prelude::*;
use cranelift_module::{FuncId, Linkage, Module};
use std::collections::HashMap;

use crate::autodiff::compiler::native::NativeTransforms;

/// Function IDs for native transform functions registered in the JIT module.
pub struct NativeFunctionIds {
    /// exp(x) -> f64
    pub exp_fast: FuncId,
    /// sigmoid(x) -> f64
    pub sigmoid_fast: FuncId,
    /// exp(x) -> (value, `log_jacobian`)
    pub exp_with_jacobian: FuncId,
    /// sigmoid(x) -> (value, `log_jacobian`)
    pub sigmoid_with_jacobian: FuncId,
}

/// C-compatible wrapper functions for multi-value returns.
///
/// Cranelift expects C ABI, but our Rust functions return tuples.
/// These wrappers handle the conversion.
mod wrappers {
    use super::NativeTransforms;

    /// Wrapper for `exp_with_jacobian` that writes to output pointers.
    pub extern "C" fn aleator_exp_with_jacobian(x: f64, out_value: *mut f64, out_jacobian: *mut f64) {
        let (value, jacobian) = NativeTransforms::exp_with_jacobian(x);
        unsafe {
            *out_value = value;
            *out_jacobian = jacobian;
        }
    }

    /// Wrapper for `sigmoid_with_jacobian` that writes to output pointers.
    pub extern "C" fn aleator_sigmoid_with_jacobian(x: f64, out_value: *mut f64, out_jacobian: *mut f64) {
        let (value, jacobian) = NativeTransforms::sigmoid_with_jacobian(x);
        unsafe {
            *out_value = value;
            *out_jacobian = jacobian;
        }
    }

    /// Direct export of `exp_fast`.
    pub extern "C" fn aleator_exp_fast(x: f64) -> f64 {
        NativeTransforms::exp_fast(x)
    }

    /// Direct export of `sigmoid_fast`.
    pub extern "C" fn aleator_sigmoid_fast(x: f64) -> f64 {
        NativeTransforms::sigmoid_fast(x)
    }
}

impl NativeFunctionIds {
    /// Declare native transform functions in the JIT module.
    ///
    /// This creates the function signatures that Cranelift needs to emit
    /// call instructions to our native functions.
    pub fn declare_in_module<M: Module>(module: &mut M) -> Self {
        // exp_fast: f64 -> f64
        let mut exp_sig = module.make_signature();
        exp_sig.params.push(AbiParam::new(types::F64));
        exp_sig.returns.push(AbiParam::new(types::F64));
        let exp_fast = module
            .declare_function("aleator_exp_fast", Linkage::Import, &exp_sig)
            .expect("Failed to declare exp_fast");

        // sigmoid_fast: f64 -> f64
        let mut sigmoid_sig = module.make_signature();
        sigmoid_sig.params.push(AbiParam::new(types::F64));
        sigmoid_sig.returns.push(AbiParam::new(types::F64));
        let sigmoid_fast = module
            .declare_function("aleator_sigmoid_fast", Linkage::Import, &sigmoid_sig)
            .expect("Failed to declare sigmoid_fast");

        // exp_with_jacobian: (f64, *mut f64, *mut f64) -> void
        // We use output pointers because Cranelift has limited multi-value return support
        let mut exp_jac_sig = module.make_signature();
        exp_jac_sig.params.push(AbiParam::new(types::F64)); // input
        exp_jac_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // out_value
        exp_jac_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // out_jacobian
        let exp_with_jacobian = module
            .declare_function("aleator_exp_with_jacobian", Linkage::Import, &exp_jac_sig)
            .expect("Failed to declare exp_with_jacobian");

        // sigmoid_with_jacobian: (f64, *mut f64, *mut f64) -> void
        let mut sigmoid_jac_sig = module.make_signature();
        sigmoid_jac_sig.params.push(AbiParam::new(types::F64)); // input
        sigmoid_jac_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // out_value
        sigmoid_jac_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // out_jacobian
        let sigmoid_with_jacobian = module
            .declare_function("aleator_sigmoid_with_jacobian", Linkage::Import, &sigmoid_jac_sig)
            .expect("Failed to declare sigmoid_with_jacobian");

        Self {
            exp_fast,
            sigmoid_fast,
            exp_with_jacobian,
            sigmoid_with_jacobian,
        }
    }
}

/// Registry of native function addresses for the JIT builder.
pub struct NativeFunctionRegistry {
    functions: HashMap<String, *const u8>,
}

impl Default for NativeFunctionRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeFunctionRegistry {
    /// Create a new registry with all native transform functions.
    pub fn new() -> Self {
        let mut functions = HashMap::new();

        // Register wrapper functions
        functions.insert("aleator_exp_fast".to_string(), wrappers::aleator_exp_fast as *const u8);
        functions.insert(
            "aleator_sigmoid_fast".to_string(),
            wrappers::aleator_sigmoid_fast as *const u8,
        );
        functions.insert(
            "aleator_exp_with_jacobian".to_string(),
            wrappers::aleator_exp_with_jacobian as *const u8,
        );
        functions.insert(
            "aleator_sigmoid_with_jacobian".to_string(),
            wrappers::aleator_sigmoid_with_jacobian as *const u8,
        );

        Self { functions }
    }

    /// Register all functions with a JIT builder.
    pub fn register_with_builder(self, builder: &mut cranelift_jit::JITBuilder) {
        for (name, addr) in self.functions {
            builder.symbol(name, addr);
        }
    }
}
