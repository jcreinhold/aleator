//! Miri safety tests for unsafe code in aleator-autodiff.
//!
//! These tests are designed to be run with Miri to detect undefined behavior
//! in our unsafe code paths. Run with:
//!
//! ```bash
//! cargo +nightly miri test miri_safety
//! ```

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

#[cfg(test)]
mod miri_safety_tests {
    use aleator_autodiff::compiler::runtime::memory::MemoryPool;
    use approx::assert_relative_eq;
    use std::sync::Arc;

    /// Test memory pool's raw pointer usage under Miri.
    #[test]
    fn test_memory_pool_workspace_guard_safety() {
        let pool = Arc::new(MemoryPool::new());

        // Test single acquisition and release
        {
            let workspace = pool.acquire();
            assert!(workspace.gradients.capacity() > 0);
            // WorkspaceGuard drop happens here - tests unsafe pointer dereference
        }

        // Test multiple acquisitions to stress the pooling mechanism
        let mut guards = Vec::new();
        for _ in 0..5 {
            guards.push(pool.acquire());
        }

        // All guards drop here, testing concurrent returns to pool
        drop(guards);

        // Verify pool state is consistent
        assert!(pool.available_workspaces() > 0);
    }

    /// Test memory pool with multiple threads.
    #[test]
    fn test_memory_pool_thread_safety() {
        let pool = Arc::new(MemoryPool::new());

        // Spawn multiple threads that acquire and release workspaces
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let pool = Arc::clone(&pool);
                std::thread::spawn(move || {
                    for _ in 0..10 {
                        let workspace = pool.acquire();
                        // Do some work with the workspace
                        let _ = workspace.gradients.capacity();
                        // workspace drops here
                    }
                })
            })
            .collect();

        // Wait for all threads to complete
        for handle in handles {
            handle.join().unwrap();
        }

        // Verify pool state
        assert!(pool.available_workspaces() > 0);
    }

    /// Test raw pointer operations with valid data.
    #[test]
    fn test_pointer_arithmetic_safety() {
        let input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut output = [0.0; 8];

        // This simulates the pattern used in vectorized math functions
        let input_ptr = input.as_ptr();
        let output_ptr = output.as_mut_ptr();
        let count = input.len();

        // Verify basic pointer operations that our unsafe code relies on
        unsafe {
            for i in 0..count {
                *output_ptr.add(i) = *input_ptr.add(i) * 2.0;
            }
        }

        // Verify results
        for i in 0..count {
            assert_relative_eq!(output[i], input[i] * 2.0);
        }
    }

    /// Test function pointer transmutation safety.
    #[test]
    fn test_function_pointer_safety() {
        // Test the pattern used in JIT compilation for function pointer handling
        extern "C" fn test_fn(x: f64) -> f64 {
            x * 2.0
        }

        let fn_ptr = test_fn as *const u8;

        // This simulates the transmutation pattern used in JIT compilation
        let transmuted_fn: extern "C" fn(f64) -> f64 = unsafe { std::mem::transmute(fn_ptr) };

        // Verify the transmuted function works correctly
        let result = transmuted_fn(3.1);
        assert_relative_eq!(result, 6.2);
    }

    /// Test bounds checking in vector operations.
    #[test]
    fn test_vector_bounds_safety() {
        let values = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut jacobians = [0.0f64; 8];

        // Test the chunking pattern used in SIMD operations
        let chunks_val = values.chunks_exact(2);
        let chunks_jac = jacobians.chunks_exact_mut(2);

        for (val_chunk, jac_chunk) in chunks_val.zip(chunks_jac) {
            // Verify chunk sizes are correct
            assert_eq!(val_chunk.len(), 2);
            assert_eq!(jac_chunk.len(), 2);

            // Simulate the operations done in our SIMD code
            jac_chunk[0] = val_chunk[0].ln();
            jac_chunk[1] = val_chunk[1].ln();
        }

        // Verify results
        for i in 0..values.len() {
            assert_relative_eq!(jacobians[i], values[i].ln());
        }
    }

    /// Test alignment requirements for SIMD operations.
    #[test]
    fn test_alignment_safety() {
        // Test aligned buffer usage
        let mut buffer = vec![0.0f64; 16];
        let ptr = buffer.as_mut_ptr();

        // Verify alignment (this is what our debug assertions check)
        assert_eq!(ptr as usize % std::mem::align_of::<f64>(), 0);

        // Test that we can safely perform operations on aligned data
        unsafe {
            for i in 0..buffer.len() {
                *ptr.add(i) = i as f64;
            }
        }

        for (i, &value) in buffer.iter().enumerate() {
            assert_relative_eq!(value, i as f64);
        }
    }

    /// Test error conditions that our debug assertions should catch.
    #[test]
    #[should_panic(expected = "must not be null")]
    #[cfg(debug_assertions)]
    fn test_null_pointer_assertion() {
        // This test verifies our debug assertions work
        // Note: This will only panic in debug builds
        let null_ptr: *mut f64 = std::ptr::null_mut();
        debug_assert!(!null_ptr.is_null(), "pointer must not be null");
    }

    /// Test that our safety contracts hold under normal usage.
    #[test]
    fn test_safety_contracts() {
        // Test that all safety invariants we document are actually maintained

        // 1. Memory pool lifetime guarantees
        let pool = Arc::new(MemoryPool::new());
        let guard = pool.acquire();
        // Guard should be valid as long as pool exists
        assert!(guard.gradients.capacity() > 0);
        drop(guard);

        // 2. Pointer alignment for f64
        let buffer = [1.0f64; 8];
        let ptr = buffer.as_ptr();
        assert_eq!(ptr as usize % std::mem::align_of::<f64>(), 0);

        // 3. Chunk size guarantees for SIMD
        let data = [1.0; 8];
        let chunks = data.chunks_exact(4);
        for chunk in chunks {
            assert_eq!(chunk.len(), 4);
        }
    }
}
