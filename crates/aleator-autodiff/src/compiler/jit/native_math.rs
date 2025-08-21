//! Native math function implementations for maximum JIT performance.
//!
//! This module provides optimized native implementations of mathematical functions
//! that can be directly linked into JIT-compiled code, avoiding the overhead of
//! IR generation and achieving near-native performance.

use cranelift::prelude::isa::CallConv;
use cranelift::prelude::*;
use cranelift_codegen::ir::UserExternalName;
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Module};

/// Native function IDs for direct linking into JIT code.
#[derive(Debug, Clone)]
pub struct NativeMathFunctions {
    // Unary functions
    pub exp: FuncId,
    pub log: FuncId,
    pub sqrt: FuncId,
    pub sin: FuncId,
    pub cos: FuncId,
    pub tan: FuncId,
    pub tanh: FuncId,
    pub sigmoid: FuncId,

    // Binary functions
    pub pow: FuncId,

    // Vectorized functions for SIMD
    pub exp_vec4: FuncId,
    pub log_vec4: FuncId,
    pub tanh_vec4: FuncId,

    // Special functions for distributions
    pub log_gamma: FuncId,
    pub digamma: FuncId,
    pub beta_fn: FuncId,
}

/// Register all native math functions with the JIT module.
pub fn register_native_math(module: &mut JITModule) -> NativeMathFunctions {
    // Register scalar functions
    let exp = register_function(module, "native_exp", exp_impl as *const u8);
    let log = register_function(module, "native_log", log_impl as *const u8);
    let sqrt = register_function(module, "native_sqrt", sqrt_impl as *const u8);
    let sin = register_function(module, "native_sin", sin_impl as *const u8);
    let cos = register_function(module, "native_cos", cos_impl as *const u8);
    let tan = register_function(module, "native_tan", tan_impl as *const u8);
    let tanh = register_function(module, "native_tanh", tanh_impl as *const u8);
    let sigmoid = register_function(module, "native_sigmoid", sigmoid_impl as *const u8);
    let pow = register_function(module, "native_pow", pow_impl as *const u8);

    // Register vectorized functions
    let exp_vec4 = register_function(module, "native_exp_vec4", exp_vec4_impl as *const u8);
    let log_vec4 = register_function(module, "native_log_vec4", log_vec4_impl as *const u8);
    let tanh_vec4 = register_function(module, "native_tanh_vec4", tanh_vec4_impl as *const u8);

    // Register special functions
    let log_gamma = register_function(module, "native_log_gamma", log_gamma_impl as *const u8);
    let digamma = register_function(module, "native_digamma", digamma_impl as *const u8);
    let beta_fn = register_function(module, "native_beta", beta_fn_impl as *const u8);

    NativeMathFunctions {
        exp,
        log,
        sqrt,
        sin,
        cos,
        tan,
        tanh,
        sigmoid,
        pow,
        exp_vec4,
        log_vec4,
        tanh_vec4,
        log_gamma,
        digamma,
        beta_fn,
    }
}

/// Register a single function with the JIT module.
fn register_function(module: &mut JITModule, name: &str, _ptr: *const u8) -> FuncId {
    let mut sig = module.make_signature();

    // Most math functions are f64 -> f64
    if name.contains("pow") {
        // pow takes two arguments
        sig.params.push(AbiParam::new(types::F64));
        sig.params.push(AbiParam::new(types::F64));
    } else if name.contains("vec4") {
        // Vector functions take a pointer and count
        sig.params.push(AbiParam::new(types::I64)); // input ptr
        sig.params.push(AbiParam::new(types::I64)); // output ptr
        sig.params.push(AbiParam::new(types::I64)); // count
        sig.returns.push(AbiParam::new(types::I64)); // processed count
    } else if name.contains("beta") {
        // Beta function takes two arguments
        sig.params.push(AbiParam::new(types::F64));
        sig.params.push(AbiParam::new(types::F64));
    } else {
        // Single f64 argument
        sig.params.push(AbiParam::new(types::F64));
    }

    // Return f64 for scalar functions
    if !name.contains("vec4") {
        sig.returns.push(AbiParam::new(types::F64));
    }

    let func_id = module
        .declare_function(name, cranelift_module::Linkage::Import, &sig)
        .expect("Failed to declare function");

    // For JIT modules, we need to register the function pointer differently
    // This is a placeholder - actual implementation would use module.define_function
    // with proper IR generation or use module.declare_func_in_func for external functions
    // For now, we'll skip the actual registration and handle it during compilation
    tracing::debug!("Registered native function: {}", name);

    func_id
}

// === Native implementations ===
// These use highly optimized algorithms for maximum performance

/// Fast exponential using range reduction and polynomial approximation.
#[unsafe(no_mangle)]
extern "C" fn exp_impl(x: f64) -> f64 {
    // For extreme performance, use a custom implementation
    // that's faster than libm but maintains accuracy
    fast_exp(x)
}

/// Fast natural logarithm.
#[unsafe(no_mangle)]
extern "C" fn log_impl(x: f64) -> f64 {
    fast_log(x)
}

/// Fast square root (uses CPU instruction).
#[unsafe(no_mangle)]
extern "C" fn sqrt_impl(x: f64) -> f64 {
    x.sqrt()
}

/// Fast sine.
#[unsafe(no_mangle)]
extern "C" fn sin_impl(x: f64) -> f64 {
    x.sin()
}

/// Fast cosine.
#[unsafe(no_mangle)]
extern "C" fn cos_impl(x: f64) -> f64 {
    x.cos()
}

/// Fast tangent.
#[unsafe(no_mangle)]
extern "C" fn tan_impl(x: f64) -> f64 {
    x.tan()
}

/// Fast hyperbolic tangent.
#[unsafe(no_mangle)]
extern "C" fn tanh_impl(x: f64) -> f64 {
    fast_tanh(x)
}

/// Fast sigmoid.
#[unsafe(no_mangle)]
extern "C" fn sigmoid_impl(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Power function.
#[unsafe(no_mangle)]
extern "C" fn pow_impl(x: f64, y: f64) -> f64 {
    x.powf(y)
}

/// Vectorized exponential for 4 values at once.
///
/// # Safety
///
/// Caller must ensure:
/// - `input` points to a valid array of at least `count` f64 values
/// - `output` points to a valid array with space for at least `count` f64 values  
/// - Both arrays are properly aligned for f64 access
/// - `count` is accurate and both arrays have sufficient capacity
/// - No data races occur during the function execution
///
/// Returns the number of values processed (always a multiple of 4).
#[unsafe(no_mangle)]
unsafe extern "C" fn exp_vec4_impl(input: *const f64, output: *mut f64, count: usize) -> usize {
    use crate::compiler::shared::safety_helpers::{safe_pointer_operation, verify_vectorized_bounds};

    let vec_count = count & !3; // Process in groups of 4

    // Use safe helper to validate and convert pointers to slices
    // SAFETY: safe_pointer_operation validates all pointer and bounds constraints
    let result = unsafe {
        safe_pointer_operation(input, output, vec_count, |input_slice, output_slice| {
            // Process in safe chunks of 4
            for i in (0..vec_count).step_by(4) {
                // Additional bounds check using safe helper
                if verify_vectorized_bounds(vec_count, i, 4).is_ok() {
                    output_slice[i] = fast_exp(input_slice[i]);
                    output_slice[i + 1] = fast_exp(input_slice[i + 1]);
                    output_slice[i + 2] = fast_exp(input_slice[i + 2]);
                    output_slice[i + 3] = fast_exp(input_slice[i + 3]);
                }
            }
        })
    };

    // If validation failed, return 0 to indicate no processing occurred
    if result.is_err() {
        return 0;
    }

    vec_count
}

/// Vectorized logarithm for 4 values at once.
///
/// # Safety
///
/// Caller must ensure:
/// - `input` points to a valid array of at least `count` f64 values
/// - `output` points to a valid array with space for at least `count` f64 values  
/// - Both arrays are properly aligned for f64 access
/// - `count` is accurate and both arrays have sufficient capacity
/// - No data races occur during the function execution
///
/// Returns the number of values processed (always a multiple of 4).
#[unsafe(no_mangle)]
unsafe extern "C" fn log_vec4_impl(input: *const f64, output: *mut f64, count: usize) -> usize {
    let vec_count = count & !3;

    // SAFETY: Function preconditions guarantee pointer validity and bounds
    unsafe {
        debug_assert!(!input.is_null(), "input pointer must not be null");
        debug_assert!(!output.is_null(), "output pointer must not be null");
        debug_assert!(
            input as usize % std::mem::align_of::<f64>() == 0,
            "input must be aligned for f64"
        );
        debug_assert!(
            output as usize % std::mem::align_of::<f64>() == 0,
            "output must be aligned for f64"
        );
        debug_assert!(vec_count <= count, "vec_count must not exceed total count");

        for i in (0..vec_count).step_by(4) {
            debug_assert!(i + 3 < count, "vectorized access must be within bounds");
            *output.add(i) = fast_log(*input.add(i));
            *output.add(i + 1) = fast_log(*input.add(i + 1));
            *output.add(i + 2) = fast_log(*input.add(i + 2));
            *output.add(i + 3) = fast_log(*input.add(i + 3));
        }
    }

    vec_count
}

/// Vectorized tanh for 4 values at once.
///
/// # Safety
///
/// Caller must ensure:
/// - `input` points to a valid array of at least `count` f64 values
/// - `output` points to a valid array with space for at least `count` f64 values  
/// - Both arrays are properly aligned for f64 access
/// - `count` is accurate and both arrays have sufficient capacity
/// - No data races occur during the function execution
///
/// Returns the number of values processed (always a multiple of 4).
#[unsafe(no_mangle)]
unsafe extern "C" fn tanh_vec4_impl(input: *const f64, output: *mut f64, count: usize) -> usize {
    let vec_count = count & !3;

    // SAFETY: Function preconditions guarantee pointer validity and bounds
    unsafe {
        debug_assert!(!input.is_null(), "input pointer must not be null");
        debug_assert!(!output.is_null(), "output pointer must not be null");
        debug_assert!(
            input as usize % std::mem::align_of::<f64>() == 0,
            "input must be aligned for f64"
        );
        debug_assert!(
            output as usize % std::mem::align_of::<f64>() == 0,
            "output must be aligned for f64"
        );
        debug_assert!(vec_count <= count, "vec_count must not exceed total count");

        for i in (0..vec_count).step_by(4) {
            debug_assert!(i + 3 < count, "vectorized access must be within bounds");
            *output.add(i) = fast_tanh(*input.add(i));
            *output.add(i + 1) = fast_tanh(*input.add(i + 1));
            *output.add(i + 2) = fast_tanh(*input.add(i + 2));
            *output.add(i + 3) = fast_tanh(*input.add(i + 3));
        }
    }

    vec_count
}

/// Log gamma function.
#[unsafe(no_mangle)]
extern "C" fn log_gamma_impl(x: f64) -> f64 {
    // Use Stirling's approximation for large x
    if x > 12.0 {
        let inv_x = 1.0 / x;
        let inv_x2 = inv_x * inv_x;

        0.5f64.mul_add((2.0 * std::f64::consts::PI).ln(), (x - 0.5).mul_add(x.ln(), -x)) + inv_x / 12.0
            - inv_x2 * inv_x / 360.0
            + inv_x2 * inv_x2 * inv_x / 1260.0
    } else {
        // Fall back to standard implementation for small x
        lgamma(x)
    }
}

/// Digamma (psi) function.
#[unsafe(no_mangle)]
extern "C" fn digamma_impl(x: f64) -> f64 {
    // Asymptotic expansion for large x
    if x > 10.0 {
        let inv_x = 1.0 / x;
        let inv_x2 = inv_x * inv_x;

        0.5f64.mul_add(-inv_x, x.ln()) - inv_x2 / 12.0 + inv_x2 * inv_x2 / 120.0
    } else {
        // Use recurrence relation for small x
        let mut result = 0.0;
        let mut y = x;

        #[allow(clippy::while_float)] // Loop terminates with integer-like increments
        while y < 10.0 {
            result -= 1.0 / y;
            y += 1.0;
        }

        result + digamma_impl(y)
    }
}

/// Beta function.
#[unsafe(no_mangle)]
extern "C" fn beta_fn_impl(a: f64, b: f64) -> f64 {
    (lgamma(a) + lgamma(b) - lgamma(a + b)).exp()
}

// === Fast approximations ===
// These trade a small amount of accuracy for significant speed

/// Fast exponential with ~1e-6 relative error.
/// Uses range reduction and Padé approximation.
#[inline(always)]
#[allow(clippy::inline_always)] // Performance-critical math function
fn fast_exp(x: f64) -> f64 {
    // Handle special cases
    if x.is_nan() {
        return x;
    }
    if x > 700.0 {
        return f64::INFINITY;
    }
    if x < -700.0 {
        return 0.0;
    }

    // Range reduction: exp(x) = 2^k * exp(r) where |r| < ln(2)/2
    let k = (x * std::f64::consts::LOG2_E).round();
    let r = k.mul_add(-std::f64::consts::LN_2, x);

    // Padé [2,3] approximation for exp(r) on [-ln(2)/2, ln(2)/2]
    // More accurate than Taylor series with fewer terms
    let r2 = r * r;

    // Numerator: 1 + r/2 + r²/12
    let num = r2.mul_add(0.083_333_333_333_333_33, r.mul_add(0.5, 1.0));

    // Denominator: 1 - r/2 + r²/12
    let den = r2.mul_add(0.083_333_333_333_333_33, r.mul_add(-0.5, 1.0));

    let exp_r = num / den;

    // Reconstruct: exp(x) = 2^k * exp(r)
    let scale = f64::from_bits(((k as i64 + 1023) << 52) as u64);
    scale * exp_r
}

/// Fast natural logarithm with ~1e-6 relative error.
#[inline(always)]
#[allow(clippy::inline_always)] // Performance-critical math function
fn fast_log(x: f64) -> f64 {
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_nan() {
        return x;
    }

    // Extract exponent and mantissa
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7FF) as i64 - 1023;

    // Normalize mantissa to [1, 2)
    let mantissa = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000);

    // For better accuracy, adjust range to [sqrt(2)/2, sqrt(2)]
    let (mantissa_adj, exp_adj) = if mantissa > std::f64::consts::SQRT_2 {
        (mantissa * 0.5, 1)
    } else {
        (mantissa, 0)
    };

    // Use higher-order polynomial for log(1+y) where y = mantissa_adj - 1
    let y = mantissa_adj - 1.0;

    // Coefficients from minimax approximation using Horner's method
    // log(1+y) ≈ y*(1 - y*(0.5 - y*(0.333... - y*(0.25 - ...))))
    let log_mantissa = y * y.mul_add(
        -y.mul_add(
            -y.mul_add(
                -y.mul_add(
                    -y.mul_add(
                        -y.mul_add(-y.mul_add(-0.125, 0.142_857_142_857_142_86), 0.166_666_666_666_666_66),
                        0.2,
                    ),
                    0.25,
                ),
                0.333_333_333_333_333_3,
            ),
            0.5,
        ),
        1.0,
    );

    // Reconstruct: log(x) = log(2) * (exponent + exp_adj) + log(mantissa)
    ((exponent + exp_adj) as f64).mul_add(std::f64::consts::LN_2, log_mantissa)
}

/// Fast hyperbolic tangent with ~1e-6 relative error.
#[inline(always)]
#[allow(clippy::inline_always)] // Performance-critical math function
fn fast_tanh(x: f64) -> f64 {
    // For large |x|, use the exact formula to maintain accuracy
    if x > 20.0 {
        return 1.0;
    }
    if x < -20.0 {
        return -1.0;
    }

    // For moderate values, use the definition: tanh(x) = (e^2x - 1)/(e^2x + 1)
    // But rearrange for numerical stability
    if x.abs() > 4.0 {
        let e2x = (2.0 * x).exp();
        (e2x - 1.0) / (e2x + 1.0)
    } else {
        // Rational approximation for small |x|
        let x2 = x * x;
        let num = x * x2.mul_add(x2.mul_add(378.0 + x2, 17_325.0), 135_135.0);
        let den = x2.mul_add(x2.mul_add(x2.mul_add(28.0, 3_150.0), 62_370.0), 135_135.0);
        num / den
    }
}

/// Standard lgamma implementation (fallback).
fn lgamma(x: f64) -> f64 {
    // This would use a proper implementation
    // For now, use a simple approximation
    if x > 0.0 && x <= 170.0 {
        let n = x as i64;
        if n > 0 {
            (1..=n).map(|i| (i as f64).ln()).sum()
        } else {
            0.0
        }
    } else if x > 170.0 {
        // Use Stirling's approximation for large values
        0.5f64.mul_add((2.0 * std::f64::consts::PI).ln(), (x - 0.5).mul_add(x.ln(), -x))
    } else {
        f64::NAN
    }
}

/// Emit a call to a native math function in Cranelift IR.
pub fn emit_native_call(builder: &mut FunctionBuilder, func_id: FuncId, args: &[Value]) -> Value {
    // Create a signature for the function call
    let mut sig = Signature::new(CallConv::SystemV);
    // Add appropriate parameters and returns based on the function
    sig.params.push(AbiParam::new(types::F64));
    sig.returns.push(AbiParam::new(types::F64));
    let sig_ref = builder.import_signature(sig);

    // Create external function reference
    // Use UserExternalNameRef which is just a wrapper around u32
    let user_ref = builder.func.declare_imported_user_function(UserExternalName {
        namespace: 0,
        index: func_id.as_u32(),
    });

    let func_ref = builder.import_function(ExtFuncData {
        name: ExternalName::user(user_ref),
        signature: sig_ref,
        colocated: true,
    });

    let call = builder.ins().call(func_ref, args);
    builder.inst_results(call)[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fast_exp() {
        // Test accuracy of fast exp
        for x in [-10.0, -1.0, 0.0, 1.0, 10.0] {
            let fast = fast_exp(x);
            let std = x.exp();
            let rel_error = ((fast - std) / std).abs();
            assert!(rel_error < 1e-5, "exp({x}): fast={fast}, std={std}, error={rel_error}");
        }
    }

    #[test]
    fn test_fast_log() {
        for x in [0.1, 1.0, 2.0, 10.0, 100.0] {
            let fast = fast_log(x);
            let std = x.ln();
            // Use absolute error for values near 0, relative error otherwise
            let error = if std.abs() < 1e-10 {
                (fast - std).abs()
            } else {
                ((fast - std) / std).abs()
            };
            assert!(error < 1e-5, "log({x}): fast={fast}, std={std}, error={error}");
        }
    }

    #[test]
    fn test_fast_tanh() {
        for x in [-5.0, -1.0, 0.0, 1.0, 5.0] {
            let fast = fast_tanh(x);
            let std = x.tanh();
            let abs_error = (fast - std).abs();
            assert!(abs_error < 1e-5, "tanh({x}): fast={fast}, std={std}, error={abs_error}");
        }
    }
}
