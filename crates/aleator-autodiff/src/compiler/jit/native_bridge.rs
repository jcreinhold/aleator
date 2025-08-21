//! Bridge between JIT compiler and native transform functions.
//!
//! This module enables the JIT compiler to call pre-compiled native
//! functions, eliminating IR generation overhead for transforms.
//!
//! Design rationale: We register native Rust functions as external symbols
//! that Cranelift can call directly. This avoids generating 31-43 IR
//! instructions per transform, instead emitting a single call instruction.

#![allow(clippy::expect_used)]

use cranelift::prelude::*;
use cranelift_module::{FuncId, Linkage, Module};
use fxhash::FxHashMap;

use crate::compiler::native::ScalarTransforms;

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
    /// Batch exp processing
    pub exp_batch: FuncId,
    /// Batch sigmoid processing
    pub sigmoid_batch: FuncId,
    // Basic math functions for forward mode
    /// exp(x) -> f64
    pub exp: FuncId,
    /// log(x) -> f64
    pub log: FuncId,
    /// sin(x) -> f64
    pub sin: FuncId,
    /// cos(x) -> f64
    pub cos: FuncId,
}

/// C-compatible wrapper functions for multi-value returns.
///
/// Cranelift expects C ABI, but our Rust functions return tuples.
/// These wrappers handle the conversion.
mod wrappers {
    use super::ScalarTransforms;
    use crate::compiler::native::BatchTransforms;

    /// Safe wrapper for batch operations that validates input before calling unsafe code.
    ///
    /// This function provides a safe interface around the unsafe batch processing,
    /// performing all necessary validation before delegating to the unsafe implementation.
    fn safe_batch_operation<F>(inputs: *const f64, outputs: *mut f64, count: usize, operation: F)
    where
        F: FnOnce(&[f64], &mut [f64]),
    {
        // Validate inputs before creating slices
        if inputs.is_null() || outputs.is_null() || count == 0 {
            // In a real scenario, we might want to handle this more gracefully
            // For now, we'll let the debug assertions in the unsafe code catch this
            return;
        }

        // SAFETY: We've validated the pointers are non-null and count > 0
        // The caller (Cranelift JIT) guarantees:
        // - Arrays have at least `count` elements
        // - Proper alignment for f64 access
        // - No data races during execution
        unsafe {
            let input_slice = std::slice::from_raw_parts(inputs, count);
            let output_slice = std::slice::from_raw_parts_mut(outputs, count);
            operation(input_slice, output_slice);
        }
    }

    /// Wrapper for `exp_with_jacobian` that writes to output pointers.
    ///
    /// # Safety
    ///
    /// Caller must ensure:
    /// - `out_value` is a valid, non-null pointer aligned for `f64` writes
    /// - `out_jacobian` is a valid, non-null pointer aligned for `f64` writes
    /// - Both pointers remain valid for the duration of this function call
    /// - No other threads are accessing the memory pointed to by these pointers
    pub extern "C" fn aleator_exp_with_jacobian(x: f64, out_value: *mut f64, out_jacobian: *mut f64) {
        let (value, jacobian) = ScalarTransforms::exp_with_jacobian(x);
        // SAFETY: Function contract guarantees pointers are valid and aligned
        // This is enforced by Cranelift's JIT compiler when emitting calls
        unsafe {
            debug_assert!(!out_value.is_null(), "out_value pointer must not be null");
            debug_assert!(!out_jacobian.is_null(), "out_jacobian pointer must not be null");
            debug_assert!(
                out_value as usize % std::mem::align_of::<f64>() == 0,
                "out_value must be aligned for f64"
            );
            debug_assert!(
                out_jacobian as usize % std::mem::align_of::<f64>() == 0,
                "out_jacobian must be aligned for f64"
            );

            *out_value = value;
            *out_jacobian = jacobian;
        }
    }

    /// Wrapper for `sigmoid_with_jacobian` that writes to output pointers.
    ///
    /// # Safety
    ///
    /// Caller must ensure:
    /// - `out_value` is a valid, non-null pointer aligned for `f64` writes
    /// - `out_jacobian` is a valid, non-null pointer aligned for `f64` writes
    /// - Both pointers remain valid for the duration of this function call
    /// - No other threads are accessing the memory pointed to by these pointers
    pub extern "C" fn aleator_sigmoid_with_jacobian(x: f64, out_value: *mut f64, out_jacobian: *mut f64) {
        let (value, jacobian) = ScalarTransforms::sigmoid_with_jacobian(x);
        // SAFETY: Function contract guarantees pointers are valid and aligned
        // This is enforced by Cranelift's JIT compiler when emitting calls
        unsafe {
            debug_assert!(!out_value.is_null(), "out_value pointer must not be null");
            debug_assert!(!out_jacobian.is_null(), "out_jacobian pointer must not be null");
            debug_assert!(
                out_value as usize % std::mem::align_of::<f64>() == 0,
                "out_value must be aligned for f64"
            );
            debug_assert!(
                out_jacobian as usize % std::mem::align_of::<f64>() == 0,
                "out_jacobian must be aligned for f64"
            );

            *out_value = value;
            *out_jacobian = jacobian;
        }
    }

    /// Direct export of `exp_fast`.
    pub extern "C" fn aleator_exp_fast(x: f64) -> f64 {
        x.exp()
    }

    /// Direct export of `sigmoid_fast`.
    pub extern "C" fn aleator_sigmoid_fast(x: f64) -> f64 {
        ScalarTransforms::sigmoid_fast(x)
    }

    /// Batch exp processing wrapper.
    ///
    /// # Safety
    ///
    /// Caller must ensure:
    /// - `inputs` points to a valid array of at least `count` f64 values
    /// - `outputs` points to a valid array with space for at least `count` f64 values
    /// - Both arrays are properly aligned for f64 access
    /// - `count` accurately reflects the size of both arrays
    /// - No other threads are accessing the arrays during this call
    pub extern "C" fn aleator_exp_batch(inputs: *const f64, outputs: *mut f64, count: usize) {
        safe_batch_operation(inputs, outputs, count, |input_slice, output_slice| {
            BatchTransforms::exp_batch(input_slice, output_slice);
        });
    }

    /// Batch sigmoid processing wrapper.
    ///
    /// # Safety
    ///
    /// Caller must ensure:
    /// - `inputs` points to a valid array of at least `count` f64 values
    /// - `outputs` points to a valid array with space for at least `count` f64 values
    /// - Both arrays are properly aligned for f64 access
    /// - `count` accurately reflects the size of both arrays
    /// - No other threads are accessing the arrays during this call
    pub extern "C" fn aleator_sigmoid_batch(inputs: *const f64, outputs: *mut f64, count: usize) {
        safe_batch_operation(inputs, outputs, count, |input_slice, output_slice| {
            BatchTransforms::sigmoid_batch(input_slice, output_slice);
        });
    }

    // Basic math functions for forward mode
    pub extern "C" fn aleator_exp(x: f64) -> f64 {
        x.exp()
    }

    pub extern "C" fn aleator_log(x: f64) -> f64 {
        x.ln()
    }

    pub extern "C" fn aleator_sin(x: f64) -> f64 {
        x.sin()
    }

    pub extern "C" fn aleator_cos(x: f64) -> f64 {
        x.cos()
    }
}

impl NativeFunctionIds {
    /// Declare native transform functions in the JIT module.
    ///
    /// This creates the function signatures that Cranelift needs to emit
    /// call instructions to our native functions.
    ///
    /// # Panics
    /// Panics if function declaration fails (which indicates a Cranelift internal error).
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

        // exp_batch: (*const f64, *mut f64, usize) -> void
        let mut exp_batch_sig = module.make_signature();
        exp_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // inputs
        exp_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // outputs
        exp_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // count (usize)
        let exp_batch = module
            .declare_function("aleator_exp_batch", Linkage::Import, &exp_batch_sig)
            .expect("Failed to declare exp_batch");

        // sigmoid_batch: (*const f64, *mut f64, usize) -> void
        let mut sigmoid_batch_sig = module.make_signature();
        sigmoid_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // inputs
        sigmoid_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // outputs
        sigmoid_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // count (usize)
        let sigmoid_batch = module
            .declare_function("aleator_sigmoid_batch", Linkage::Import, &sigmoid_batch_sig)
            .expect("Failed to declare sigmoid_batch");

        // Basic math functions: f64 -> f64
        let mut math_sig = module.make_signature();
        math_sig.params.push(AbiParam::new(types::F64));
        math_sig.returns.push(AbiParam::new(types::F64));

        let exp = module
            .declare_function("aleator_exp", Linkage::Import, &math_sig)
            .expect("Failed to declare exp");

        let log = module
            .declare_function("aleator_log", Linkage::Import, &math_sig)
            .expect("Failed to declare log");

        let sin = module
            .declare_function("aleator_sin", Linkage::Import, &math_sig)
            .expect("Failed to declare sin");

        let cos = module
            .declare_function("aleator_cos", Linkage::Import, &math_sig)
            .expect("Failed to declare cos");

        Self {
            exp_fast,
            sigmoid_fast,
            exp_with_jacobian,
            sigmoid_with_jacobian,
            exp_batch,
            sigmoid_batch,
            exp,
            log,
            sin,
            cos,
        }
    }
}

/// Registry of native function addresses for the JIT builder.
pub struct NativeFunctionRegistry {
    functions: FxHashMap<String, *const u8>,
}

impl Default for NativeFunctionRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeFunctionRegistry {
    /// Create a new registry with all native transform functions.
    pub fn new() -> Self {
        let mut functions = FxHashMap::default();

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
        functions.insert(
            "aleator_exp_batch".to_string(),
            wrappers::aleator_exp_batch as *const u8,
        );
        functions.insert(
            "aleator_sigmoid_batch".to_string(),
            wrappers::aleator_sigmoid_batch as *const u8,
        );

        // Register basic math functions
        functions.insert("aleator_exp".to_string(), wrappers::aleator_exp as *const u8);
        functions.insert("aleator_log".to_string(), wrappers::aleator_log as *const u8);
        functions.insert("aleator_sin".to_string(), wrappers::aleator_sin as *const u8);
        functions.insert("aleator_cos".to_string(), wrappers::aleator_cos as *const u8);

        Self { functions }
    }

    /// Register all functions with a JIT builder.
    pub fn register_with_builder(self, builder: &mut cranelift_jit::JITBuilder) {
        for (name, addr) in self.functions {
            builder.symbol(name, addr);
        }
    }
}
