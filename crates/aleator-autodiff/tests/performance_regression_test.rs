//! Performance regression tests for safety improvements.
//!
//! These tests ensure that our safety improvements don't introduce significant
//! performance regressions in critical paths.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

#[cfg(test)]
mod performance_tests {
    use aleator_autodiff::compiler::runtime::memory::MemoryPool;
    use std::time::Instant;

    /// Test that memory pool operations remain fast after safety improvements.
    #[test]
    fn test_memory_pool_performance() {
        use std::sync::Arc;
        let pool = Arc::new(MemoryPool::new());
        let iterations = 10_000;

        let start = Instant::now();

        for _ in 0..iterations {
            let workspace = pool.acquire();
            // Simulate some work
            let _ = workspace.gradients.capacity();
            // WorkspaceGuard drops here - tests our improved unsafe code
        }

        let duration = start.elapsed();

        // Should complete 10,000 acquisitions/releases in under 100ms
        // This is a generous bound to catch major regressions
        assert!(
            duration.as_millis() < 100,
            "Memory pool operations took {}ms, expected < 100ms",
            duration.as_millis()
        );

        println!(
            "Memory pool: {} operations in {}μs ({:.2}ns/op)",
            iterations,
            duration.as_micros(),
            duration.as_nanos() as f64 / f64::from(iterations)
        );
    }

    /// Test that vectorized operations maintain reasonable performance.
    #[test]
    fn test_vectorized_operation_performance() {
        use aleator_autodiff::compiler::shared::safety_helpers::safe_vectorized_operation;

        let size = 1000;
        let iterations = 1000;
        let input = vec![1.0; size];
        let mut output = vec![0.0; size];

        let start = Instant::now();

        for _ in 0..iterations {
            let result = safe_vectorized_operation::<_, 4>(&input, &mut output, |inp, out| {
                for i in 0..4 {
                    out[i] = inp[i] * 2.0;
                }
            });
            assert!(result.is_ok());
        }

        let duration = start.elapsed();

        // Should process 1M elements in under 100ms
        assert!(
            duration.as_millis() < 100,
            "Vectorized operations took {}ms, expected < 100ms",
            duration.as_millis()
        );

        println!(
            "Vectorized ops: {} elements * {} iterations in {}μs ({:.2}ns/element)",
            size,
            iterations,
            duration.as_micros(),
            duration.as_nanos() as f64 / (size * iterations) as f64
        );
    }

    /// Test that pointer validation doesn't add significant overhead.
    #[test]
    fn test_pointer_validation_overhead() {
        use aleator_autodiff::compiler::shared::safety_helpers::{verify_simd_alignment, verify_vectorized_bounds};

        let data = vec![1.0f64; 1000];
        let ptr = data.as_ptr();
        let iterations = 100_000;

        let start = Instant::now();

        for i in 0..iterations {
            // Test alignment validation
            let _ = verify_simd_alignment(ptr, std::mem::align_of::<f64>());

            // Test bounds validation
            let _ = verify_vectorized_bounds(data.len(), i % data.len(), 4);
        }

        let duration = start.elapsed();

        // Validation should be very fast - under 10ms for 100k checks
        assert!(
            duration.as_millis() < 10,
            "Pointer validation took {}ms, expected < 10ms",
            duration.as_millis()
        );

        println!(
            "Pointer validation: {} checks in {}μs ({:.2}ns/check)",
            iterations * 2,
            duration.as_micros(),
            duration.as_nanos() as f64 / (iterations * 2) as f64
        );
    }

    /// Test that function pointer operations remain fast.
    #[test]
    fn test_function_pointer_performance() {
        use aleator_autodiff::compiler::shared::safety_helpers::safe_function_transmute;

        // Simple test function for transmutation
        extern "C" fn test_fn(x: f64) -> f64 {
            x * 2.0
        }

        let fn_ptr = test_fn as *const u8;
        let iterations = 10_000;

        let start = Instant::now();

        for _ in 0..iterations {
            let result: Result<extern "C" fn(f64) -> f64, _> = unsafe { safe_function_transmute(fn_ptr) };
            if let Err(ref e) = result {
                println!("Function transmute failed: {e}");
            }
            assert!(result.is_ok());

            // Test the function works
            let f = result.unwrap();
            let result = f(3.1);
            assert!((result - 6.2).abs() < 1e-10);
        }

        let duration = start.elapsed();

        // Function transmutation should be very fast - under 10ms for 10k operations
        assert!(
            duration.as_millis() < 10,
            "Function transmutation took {}ms, expected < 10ms",
            duration.as_millis()
        );

        println!(
            "Function transmutation: {} operations in {}μs ({:.2}ns/op)",
            iterations,
            duration.as_micros(),
            duration.as_nanos() as f64 / f64::from(iterations)
        );
    }

    /// Comprehensive performance regression test.
    #[test]
    fn test_overall_safety_overhead() {
        use std::sync::Arc;
        let iterations = 1000;
        let data_size = 1000;

        let start = Instant::now();

        for _ in 0..iterations {
            // Test memory pool
            let pool = Arc::new(MemoryPool::new());
            let _workspace = pool.acquire();

            // Test vectorized operations
            let input = vec![1.0; data_size];
            let mut output = vec![0.0; data_size];

            let _result = aleator_autodiff::compiler::shared::safety_helpers::safe_vectorized_operation::<_, 8>(
                &input,
                &mut output,
                |inp, out| {
                    for i in 0..8 {
                        out[i] = inp[i].exp();
                    }
                },
            );
        }

        let duration = start.elapsed();

        // Overall operations should complete in reasonable time
        assert!(
            duration.as_millis() < 500,
            "Overall safety operations took {}ms, expected < 500ms",
            duration.as_millis()
        );

        println!(
            "Overall safety overhead: {} iterations in {}ms ({:.2}μs/iteration)",
            iterations,
            duration.as_millis(),
            duration.as_micros() as f64 / f64::from(iterations)
        );
    }
}
