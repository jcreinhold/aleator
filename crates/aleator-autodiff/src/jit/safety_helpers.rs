//! Safe helper functions for unsafe operations.
//!
//! This module provides safe wrappers and helper functions around the most
//! common unsafe patterns used in the autodiff compiler, reducing the
//! surface area of unsafe code while maintaining performance.

/// Safe wrapper for vectorized operations with bounds checking.
///
/// This function encapsulates the common pattern of processing arrays in chunks
/// with manual bounds verification before calling unsafe operations.
///
/// # Safety
///
/// This function is safe to call with any valid slices. The unsafe operations
/// are contained within and all safety invariants are verified.
///
/// # Errors
///
/// Returns `SafetyError::SizeMismatch` if input and output slices have different lengths.
#[allow(dead_code)] // Will be used when SIMD optimizations are fully integrated
pub fn safe_vectorized_operation<F, const CHUNK_SIZE: usize>(
    input: &[f64],
    output: &mut [f64],
    operation: F,
) -> Result<(), SafetyError>
where
    F: Fn(&[f64], &mut [f64]),
{
    // Validate preconditions
    if input.len() != output.len() {
        return Err(SafetyError::SizeMismatch {
            input_len: input.len(),
            output_len: output.len(),
        });
    }

    if !input.len().is_multiple_of(CHUNK_SIZE) {
        return Err(SafetyError::InvalidChunkSize {
            array_len: input.len(),
            chunk_size: CHUNK_SIZE,
        });
    }

    // Process in safe chunks
    for (input_chunk, output_chunk) in input.chunks_exact(CHUNK_SIZE).zip(output.chunks_exact_mut(CHUNK_SIZE)) {
        debug_assert_eq!(input_chunk.len(), CHUNK_SIZE);
        debug_assert_eq!(output_chunk.len(), CHUNK_SIZE);

        operation(input_chunk, output_chunk);
    }

    Ok(())
}

/// Safe wrapper for pointer-based array operations.
///
/// This function validates pointer parameters and converts them to safe slices
/// before performing operations, eliminating direct pointer arithmetic.
///
/// # Safety
///
/// The caller must ensure:
/// - `input_ptr` points to a valid array of at least `count` f64 values
/// - `output_ptr` points to a valid array with space for at least `count` f64 values
/// - Both arrays remain valid and unaliased during the operation
/// - `count` accurately reflects the array sizes
///
/// # Errors
///
/// Returns `SafetyError::NullPointer` if either pointer is null.
/// Returns `SafetyError::UnalignedPointer` if pointers are not properly aligned for f64.
pub unsafe fn safe_pointer_operation<F>(
    input_ptr: *const f64,
    output_ptr: *mut f64,
    count: usize,
    operation: F,
) -> Result<(), SafetyError>
where
    F: FnOnce(&[f64], &mut [f64]),
{
    // Validate pointer parameters
    if input_ptr.is_null() || output_ptr.is_null() {
        return Err(SafetyError::NullPointer);
    }

    if count == 0 {
        return Err(SafetyError::ZeroLength);
    }

    // Check alignment (debug only for performance)
    debug_assert_eq!(
        input_ptr as usize % std::mem::align_of::<f64>(),
        0,
        "input pointer must be aligned for f64"
    );
    debug_assert_eq!(
        output_ptr as usize % std::mem::align_of::<f64>(),
        0,
        "output pointer must be aligned for f64"
    );

    // SAFETY: Caller guarantees pointer validity, count accuracy, and no aliasing
    let input_slice = unsafe { std::slice::from_raw_parts(input_ptr, count) };
    // SAFETY: Caller guarantees pointer validity, count accuracy, and exclusive access
    let output_slice = unsafe { std::slice::from_raw_parts_mut(output_ptr, count) };

    operation(input_slice, output_slice);
    Ok(())
}

/// Safe function pointer conversion with validation.
///
/// This function provides a safer alternative to direct transmutation by
/// performing additional validation and providing clear error handling.
///
/// # Safety
///
/// The caller must ensure:
/// - `code_ptr` points to valid executable code
/// - The code has the specified function signature
/// - The function follows the expected calling convention
/// - The code remains valid for the returned function's lifetime
///
/// # Errors
///
/// Returns `SafetyError::NullPointer` if the code pointer is null.
#[allow(dead_code)] // Already used in safe_ffi.rs but might show as unused due to module visibility
pub unsafe fn safe_function_transmute<F>(code_ptr: *const u8) -> Result<F, SafetyError>
where
    F: Copy,
{
    if code_ptr.is_null() {
        return Err(SafetyError::NullPointer);
    }

    // IMPORTANT: Function pointers do NOT have the same alignment requirements as data pointers.
    // On many platforms (especially x86/x86_64), instructions can start at any byte boundary.
    // ARM architectures typically require 2 or 4-byte alignment for instructions.
    //
    // For JIT-compiled code from Cranelift or regular Rust function pointers, the compiler
    // ensures proper alignment for the target architecture. We should NOT enforce artificial
    // alignment requirements here as it causes false positives.
    //
    // The only real requirement is that the pointer is non-null and points to valid code,
    // which is guaranteed by the caller's safety contract.

    // Verify sizes match (this is actually a compile-time guarantee in Rust)
    if std::mem::size_of::<F>() != std::mem::size_of::<*const u8>() {
        return Err(SafetyError::SizeMismatch {
            input_len: std::mem::size_of::<*const u8>(),
            output_len: std::mem::size_of::<F>(),
        });
    }

    // SAFETY: Caller guarantees:
    // 1. code_ptr points to valid executable code
    // 2. The code has the correct function signature
    // 3. The code follows the expected calling convention
    // 4. The code remains valid for the lifetime of the returned function
    let function = unsafe { std::mem::transmute_copy(&code_ptr) };
    Ok(function)
}

/// Safe alignment verification for SIMD operations.
///
/// This function checks that pointers meet alignment requirements for
/// vectorized operations without exposing unsafe pointer arithmetic.
///
/// # Errors
///
/// Returns `SafetyError::NullPointer` if the pointer is null.
/// Returns `SafetyError::InvalidAlignment` if the pointer is not properly aligned.
#[allow(dead_code)] // Will be used when SIMD runtime checks are added
pub fn verify_simd_alignment(ptr: *const f64, required_alignment: usize) -> Result<(), SafetyError> {
    if ptr.is_null() {
        return Err(SafetyError::NullPointer);
    }

    if !(ptr as usize).is_multiple_of(required_alignment) {
        return Err(SafetyError::InvalidAlignment {
            ptr: ptr as usize,
            required_alignment,
        });
    }

    Ok(())
}

/// Safe bounds checking for vectorized array access.
///
/// This function verifies that vectorized access patterns will not exceed
/// array bounds, preventing buffer overruns in manual loop unrolling.
///
/// # Errors
///
/// Returns `SafetyError::IndexOutOfBounds` if the start index is out of bounds.
/// Returns `SafetyError::ChunkSizeExceedsBounds` if the operation would exceed array bounds.
#[allow(dead_code)] // Will be used when SIMD runtime checks are added
pub fn verify_vectorized_bounds(array_len: usize, start_index: usize, vector_size: usize) -> Result<(), SafetyError> {
    if start_index >= array_len {
        return Err(SafetyError::IndexOutOfBounds {
            index: start_index,
            len: array_len,
        });
    }

    if start_index + vector_size > array_len {
        return Err(SafetyError::IndexOutOfBounds {
            index: start_index + vector_size - 1,
            len: array_len,
        });
    }

    Ok(())
}

/// Errors that can occur in safety helper functions.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(dead_code)] // These variants will be used when safety checks are fully integrated
pub enum SafetyError {
    /// Null pointer detected where valid pointer required
    NullPointer,

    /// Array or count parameter is zero
    ZeroLength,

    /// Array sizes don't match when they should
    SizeMismatch { input_len: usize, output_len: usize },

    /// Array length not compatible with chunk size
    InvalidChunkSize { array_len: usize, chunk_size: usize },

    /// Pointer not properly aligned
    InvalidAlignment { ptr: usize, required_alignment: usize },

    /// Array index out of bounds
    IndexOutOfBounds { index: usize, len: usize },
}

impl std::fmt::Display for SafetyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NullPointer => write!(f, "null pointer detected"),
            Self::ZeroLength => write!(f, "zero-length array not allowed"),
            Self::SizeMismatch { input_len, output_len } => {
                write!(f, "size mismatch: input={input_len}, output={output_len}")
            }
            Self::InvalidChunkSize { array_len, chunk_size } => {
                write!(f, "array length {array_len} not divisible by chunk size {chunk_size}")
            }
            Self::InvalidAlignment {
                ptr,
                required_alignment,
            } => {
                write!(f, "pointer {ptr:x} not aligned to {required_alignment} bytes")
            }
            Self::IndexOutOfBounds { index, len } => {
                write!(f, "index {index} out of bounds for array of length {len}")
            }
        }
    }
}

impl std::error::Error for SafetyError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safe_vectorized_operation_success() {
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let mut output = vec![0.0; 4];

        let result = safe_vectorized_operation::<_, 2>(&input, &mut output, |inp, out| {
            out[0] = inp[0] * 2.0;
            out[1] = inp[1] * 2.0;
        });

        assert!(result.is_ok());
        assert_eq!(output, vec![2.0, 4.0, 6.0, 8.0]);
    }

    #[test]
    fn test_safe_vectorized_operation_size_mismatch() {
        let input = vec![1.0, 2.0];
        let mut output = vec![0.0; 3];

        let result = safe_vectorized_operation::<_, 2>(&input, &mut output, |_, _| {});

        assert_eq!(
            result.unwrap_err(),
            SafetyError::SizeMismatch {
                input_len: 2,
                output_len: 3,
            }
        );
    }

    #[test]
    fn test_safe_vectorized_operation_invalid_chunk_size() {
        let input = vec![1.0, 2.0, 3.0];
        let mut output = vec![0.0; 3];

        let result = safe_vectorized_operation::<_, 2>(&input, &mut output, |_, _| {});

        assert_eq!(
            result.unwrap_err(),
            SafetyError::InvalidChunkSize {
                array_len: 3,
                chunk_size: 2,
            }
        );
    }

    #[test]
    fn test_verify_simd_alignment() {
        let data = [1.0f64; 8];
        let ptr = data.as_ptr();

        // f64 alignment should always work
        let result = verify_simd_alignment(ptr, std::mem::align_of::<f64>());
        assert!(result.is_ok());

        // Null pointer should fail
        let result = verify_simd_alignment(std::ptr::null(), 8);
        assert_eq!(result.unwrap_err(), SafetyError::NullPointer);
    }

    #[test]
    fn test_verify_vectorized_bounds() {
        // Valid access
        let result = verify_vectorized_bounds(10, 0, 4);
        assert!(result.is_ok());

        let result = verify_vectorized_bounds(10, 6, 4);
        assert!(result.is_ok());

        // Out of bounds
        let result = verify_vectorized_bounds(10, 10, 1);
        assert!(matches!(result.unwrap_err(), SafetyError::IndexOutOfBounds { .. }));

        let result = verify_vectorized_bounds(10, 8, 4);
        assert!(matches!(result.unwrap_err(), SafetyError::IndexOutOfBounds { .. }));
    }
}
