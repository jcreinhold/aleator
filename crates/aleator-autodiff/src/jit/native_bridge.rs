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

/// Function IDs for native transform functions registered in the JIT module.
#[allow(dead_code)] // Reserved for future SIMD optimizations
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
    /// Batch exp with jacobian processing
    pub exp_with_jacobian_batch: FuncId,
    /// Batch sigmoid with jacobian processing
    pub sigmoid_with_jacobian_batch: FuncId,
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
    use crate::infrastructure::math::transforms;
    use crate::jit::safety_helpers::safe_pointer_operation;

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
        let (value, jacobian) = transforms::exp_with_jacobian(x);
        // SAFETY: Function contract guarantees pointers are valid and aligned
        // This is enforced by Cranelift's JIT compiler when emitting calls
        unsafe {
            debug_assert!(!out_value.is_null(), "out_value pointer must not be null");
            debug_assert!(!out_jacobian.is_null(), "out_jacobian pointer must not be null");
            debug_assert!(
                (out_value as usize).is_multiple_of(std::mem::align_of::<f64>()),
                "out_value must be aligned for f64"
            );
            debug_assert!(
                (out_jacobian as usize).is_multiple_of(std::mem::align_of::<f64>()),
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
        let (value, jacobian) = transforms::sigmoid_with_jacobian(x);
        // SAFETY: Function contract guarantees pointers are valid and aligned
        // This is enforced by Cranelift's JIT compiler when emitting calls
        unsafe {
            debug_assert!(!out_value.is_null(), "out_value pointer must not be null");
            debug_assert!(!out_jacobian.is_null(), "out_jacobian pointer must not be null");
            debug_assert!(
                (out_value as usize).is_multiple_of(std::mem::align_of::<f64>()),
                "out_value must be aligned for f64"
            );
            debug_assert!(
                (out_jacobian as usize).is_multiple_of(std::mem::align_of::<f64>()),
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
        transforms::sigmoid_fast(x)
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
        // Use safety helper to validate pointers and create safe slices
        // SAFETY: Caller guarantees:
        // - inputs and outputs are valid, aligned pointers to arrays of `count` f64 values
        // - The arrays don't overlap and no concurrent access occurs
        // - safe_pointer_operation validates alignment and null checks before access
        let result = unsafe {
            safe_pointer_operation(inputs, outputs, count, |input_slice, output_slice| {
                #[cfg(feature = "simd")]
                {
                    aleator_simd::transforms::exp_batch(input_slice, output_slice);
                }
                #[cfg(not(feature = "simd"))]
                {
                    // Fallback to scalar implementation
                    transforms::exp_batch_scalar(input_slice, output_slice);
                }
            })
        };

        // Log any safety violations in debug builds
        if let Err(_err) = result {
            debug_assert!(false, "aleator_exp_batch safety violation detected");
        }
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
        // Use safety helper to validate pointers and create safe slices
        // SAFETY: Caller guarantees:
        // - inputs and outputs are valid, aligned pointers to arrays of `count` f64 values
        // - The arrays don't overlap and no concurrent access occurs
        // - safe_pointer_operation validates alignment and null checks before access
        let result = unsafe {
            safe_pointer_operation(inputs, outputs, count, |input_slice, output_slice| {
                #[cfg(feature = "simd")]
                {
                    aleator_simd::transforms::sigmoid_batch(input_slice, output_slice);
                }
                #[cfg(not(feature = "simd"))]
                {
                    // Fallback to scalar implementation
                    transforms::sigmoid_batch_scalar(input_slice, output_slice);
                }
            })
        };

        // Log any safety violations in debug builds
        if let Err(_err) = result {
            debug_assert!(false, "aleator_sigmoid_batch safety violation detected");
        }
    }

    /// Batch exponential transformation with jacobian computation.
    ///
    /// Computes exp(x) for each input and stores both the transformed value
    /// and the log-jacobian in separate output arrays.
    ///
    /// # Safety
    /// Caller must ensure:
    /// - `inputs`, `values`, and `jacobians` are valid for `count` elements
    /// - `count` accurately reflects the size of all arrays
    /// - No other threads are accessing the arrays during this call
    pub extern "C" fn aleator_exp_with_jacobian_batch(
        inputs: *const f64,
        values: *mut f64,
        jacobians: *mut f64,
        count: usize,
    ) {
        // Use safety helper to validate pointers and create safe slices
        // SAFETY: Caller guarantees:
        // 1. Pointers are valid for count elements
        // 2. Memory regions don't overlap
        // 3. No concurrent access during this call
        let result = unsafe {
            safe_pointer_operation(inputs, values, count, |input_slice, value_slice| {
                // SAFETY: Same guarantees as above apply to jacobians pointer
                let jacobian_slice = std::slice::from_raw_parts_mut(jacobians, count);

                // Use the optimized batch transform from infrastructure
                crate::infrastructure::math::transforms::exp_with_jacobian_batch(
                    input_slice,
                    value_slice,
                    jacobian_slice,
                );
            })
        };

        // Log any safety violations in debug builds
        if let Err(_err) = result {
            debug_assert!(false, "aleator_exp_with_jacobian_batch safety violation detected");
        }
    }

    /// Batch sigmoid transformation with jacobian computation.
    ///
    /// Computes sigmoid(x) for each input and stores both the transformed value
    /// and the log-jacobian in separate output arrays.
    ///
    /// # Safety
    /// Caller must ensure:
    /// - `inputs`, `values`, and `jacobians` are valid for `count` elements
    /// - `count` accurately reflects the size of all arrays
    /// - No other threads are accessing the arrays during this call
    pub extern "C" fn aleator_sigmoid_with_jacobian_batch(
        inputs: *const f64,
        values: *mut f64,
        jacobians: *mut f64,
        count: usize,
    ) {
        // Use safety helper to validate pointers and create safe slices
        // SAFETY: Caller guarantees:
        // 1. Pointers are valid for count elements
        // 2. Memory regions don't overlap
        // 3. No concurrent access during this call
        let result = unsafe {
            safe_pointer_operation(inputs, values, count, |input_slice, value_slice| {
                // SAFETY: Same guarantees as above apply to jacobians pointer
                let jacobian_slice = std::slice::from_raw_parts_mut(jacobians, count);

                // Use the optimized batch transform from infrastructure
                crate::infrastructure::math::transforms::sigmoid_with_jacobian_batch(
                    input_slice,
                    value_slice,
                    jacobian_slice,
                );
            })
        };

        // Log any safety violations in debug builds
        if let Err(_err) = result {
            debug_assert!(false, "aleator_sigmoid_with_jacobian_batch safety violation detected");
        }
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

        // exp_with_jacobian_batch: (*const f64, *mut f64, *mut f64, usize) -> void
        let mut exp_with_jacobian_batch_sig = module.make_signature();
        exp_with_jacobian_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // inputs
        exp_with_jacobian_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // values
        exp_with_jacobian_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // jacobians
        exp_with_jacobian_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // count (usize)
        let exp_with_jacobian_batch = module
            .declare_function(
                "aleator_exp_with_jacobian_batch",
                Linkage::Import,
                &exp_with_jacobian_batch_sig,
            )
            .expect("Failed to declare exp_with_jacobian_batch");

        // sigmoid_with_jacobian_batch: (*const f64, *mut f64, *mut f64, usize) -> void
        let mut sigmoid_with_jacobian_batch_sig = module.make_signature();
        sigmoid_with_jacobian_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // inputs
        sigmoid_with_jacobian_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // values
        sigmoid_with_jacobian_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // jacobians
        sigmoid_with_jacobian_batch_sig
            .params
            .push(AbiParam::new(module.target_config().pointer_type())); // count (usize)
        let sigmoid_with_jacobian_batch = module
            .declare_function(
                "aleator_sigmoid_with_jacobian_batch",
                Linkage::Import,
                &sigmoid_with_jacobian_batch_sig,
            )
            .expect("Failed to declare sigmoid_with_jacobian_batch");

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
            exp_with_jacobian_batch,
            sigmoid_with_jacobian_batch,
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
        functions.insert(
            "aleator_exp_with_jacobian_batch".to_string(),
            wrappers::aleator_exp_with_jacobian_batch as *const u8,
        );
        functions.insert(
            "aleator_sigmoid_with_jacobian_batch".to_string(),
            wrappers::aleator_sigmoid_with_jacobian_batch as *const u8,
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
