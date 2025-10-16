//! Safe FFI abstractions for JIT-compiled functions.
//!
//! This module provides type-safe wrappers around JIT function pointers,
//! eliminating the need for raw transmutation while maintaining zero-cost
//! abstractions.

use std::marker::PhantomData;
use std::ptr::NonNull;

use crate::jit::safety_helpers::safe_function_transmute;

/// Type-safe wrapper for JIT-compiled gradient functions.
///
/// This wrapper encapsulates a JIT function pointer with compile-time
/// type safety, eliminating the need for unsafe transmutation at call sites.
/// Function signature: `extern "C" fn(*const f64, *mut f64, *mut f64) -> f64`
/// Arguments: (`unconstrained_params`, `gradients_output`, `constrained_params_output`) -> `log_prob`
#[repr(transparent)]
pub struct JitFunction {
    /// Non-null pointer to the JIT-compiled code.
    ptr: NonNull<u8>,
    /// Phantom data to encode the function signature type.
    _phantom: PhantomData<unsafe extern "C" fn(*const f64, *mut f64, *mut f64) -> f64>,
}

impl JitFunction {
    /// Create a new JIT function wrapper from a code pointer.
    ///
    /// # Safety
    ///
    /// Caller must ensure:
    /// - `code` points to valid JIT-compiled code
    /// - The code has the signature: `extern "C" fn(*const f64, *mut f64, *mut f64) -> f64`
    /// - The code follows the C ABI calling convention
    /// - The code remains valid for the lifetime of this wrapper
    pub unsafe fn from_jit_code(code: *const u8) -> Option<Self> {
        NonNull::new(code.cast_mut()).map(|ptr| Self {
            ptr,
            _phantom: PhantomData,
        })
    }

    /// Call the JIT function with parameters, gradient output, and constrained parameter output.
    ///
    /// # Arguments
    ///
    /// * `params` - Input parameters slice (unconstrained)
    /// * `gradients` - Output gradients slice (must be same length as params)
    /// * `constrained` - Output constrained parameters slice (must be same length as params)
    ///
    /// # Returns
    ///
    /// The computed log probability value.
    ///
    /// # Panics
    ///
    /// Panics if `params`, `gradients`, and `constrained` have different lengths.
    #[inline]
    pub fn call(&self, params: &[f64], gradients: &mut [f64], constrained: &mut [f64]) -> f64 {
        assert_eq!(
            params.len(),
            gradients.len(),
            "Parameter and gradient arrays must have same length"
        );
        assert_eq!(
            params.len(),
            constrained.len(),
            "Parameter and constrained arrays must have same length"
        );

        tracing::trace!(
            func_ptr = ?self.ptr.as_ptr(),
            params_len = params.len(),
            params_ptr = ?params.as_ptr(),
            gradients_ptr = ?gradients.as_mut_ptr(),
            constrained_ptr = ?constrained.as_mut_ptr(),
            "JIT function call with constrained output starting"
        );

        // Additional safety check: verify pointer alignment
        let ptr_addr = self.ptr.as_ptr() as usize;
        if !ptr_addr.is_multiple_of(std::mem::align_of::<*const u8>()) {
            tracing::error!(
                ptr_addr = ptr_addr,
                alignment = std::mem::align_of::<*const u8>(),
                "JIT function pointer is misaligned"
            );
        }

        // Memory barrier to ensure all previous writes are visible before function call
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);

        // SAFETY: Single unsafe block with clear safety contract:
        // 1. The function pointer was validated when creating JitFunction
        // 2. We ensure all arrays have matching lengths
        // 3. The slices are valid for the duration of the call
        // 4. The JIT code was compiled with the correct signature
        // 5. Memory barrier ensures proper ordering
        let result = unsafe {
            // Use safety helper for function pointer transmutation
            let f: unsafe extern "C" fn(*const f64, *mut f64, *mut f64) -> f64 =
                safe_function_transmute(self.ptr.as_ptr()).expect("JIT function pointer should be valid");

            tracing::trace!("About to call JIT function with constrained output");
            let result = f(params.as_ptr(), gradients.as_mut_ptr(), constrained.as_mut_ptr());
            tracing::trace!(result = result, "JIT function call with constrained output completed");

            result
        };

        // Memory barrier after function call for safety
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);

        tracing::trace!(
            result = result,
            "JIT function call with constrained output finished successfully"
        );

        result
    }

    /// Get the raw function pointer.
    ///
    /// This is primarily for testing and debugging.
    #[cfg(debug_assertions)]
    #[allow(dead_code)]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr().cast_const()
    }
}

// SAFETY: JitFunction is Send because the JIT code it points to is immutable
// and does not contain any thread-local state
unsafe impl Send for JitFunction {}

// SAFETY: JitFunction is Sync because multiple threads can safely call the function
// concurrently - the JIT code is read-only and parameters are passed by value
unsafe impl Sync for JitFunction {}

impl Clone for JitFunction {
    fn clone(&self) -> Self {
        Self {
            ptr: self.ptr,
            _phantom: PhantomData,
        }
    }
}

impl std::fmt::Debug for JitFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JitFunction").field("ptr", &self.ptr).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Test function that doubles the input and copies to constrained output
    extern "C" fn test_double(params: *const f64, grads: *mut f64, constrained: *mut f64) -> f64 {
        // SAFETY: Test function with known valid pointers from test harness
        unsafe {
            let value = *params;
            *grads = 2.0; // Gradient of 2x is 2
            *constrained = value; // For test, constrained = unconstrained
            value * 2.0
        }
    }

    #[test]
    fn test_jit_function_creation() {
        let fn_ptr = test_double as *const u8;
        // SAFETY: test_double is a valid function with correct signature
        let jit_fn = unsafe { JitFunction::from_jit_code(fn_ptr) };
        assert!(jit_fn.is_some());
    }

    #[test]
    fn test_jit_function_call() {
        let fn_ptr = test_double as *const u8;
        // SAFETY: test_double is a valid function with correct signature
        let jit_fn = unsafe { JitFunction::from_jit_code(fn_ptr).unwrap() };

        let params = vec![3.1];
        let mut grads = vec![0.0];
        let mut constrained = vec![0.0];

        let result = jit_fn.call(&params, &mut grads, &mut constrained);

        assert!((result - 6.2).abs() < 1e-10);
        assert!((grads[0] - 2.0).abs() < 1e-10);
        assert!((constrained[0] - 3.1).abs() < 1e-10);
    }

    #[test]
    #[should_panic(expected = "Parameter and gradient arrays must have same length")]
    fn test_jit_function_length_mismatch() {
        let fn_ptr = test_double as *const u8;
        // SAFETY: test_double is a valid function with correct signature
        let jit_fn = unsafe { JitFunction::from_jit_code(fn_ptr).unwrap() };

        let params = vec![1.0, 2.0];
        let mut grads = vec![0.0];
        let mut constrained = vec![0.0];

        jit_fn.call(&params, &mut grads, &mut constrained);
    }

    #[test]
    fn test_jit_function_clone() {
        let fn_ptr = test_double as *const u8;
        // SAFETY: test_double is a valid function with correct signature
        let jit_fn = unsafe { JitFunction::from_jit_code(fn_ptr).unwrap() };
        let cloned = jit_fn.clone();

        assert_eq!(jit_fn.ptr.as_ptr(), cloned.ptr.as_ptr());
    }

    #[test]
    fn test_jit_function_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}

        assert_send::<JitFunction>();
        assert_sync::<JitFunction>();
    }
}
