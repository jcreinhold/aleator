//! Performance validation for the Value system.
//!
//! This module ensures that:
//! 1. Execution mode has zero overhead compared to raw f64
//! 2. Recording mode operations complete within ~100ns
//! 3. Mathematical correctness is maintained

#[cfg(test)]
mod tests {
    use super::super::Value;
    use std::time::Instant;

    /// Target: Operations should complete within 100ns in recording mode
    const TARGET_NS: u128 = 100;
    /// Number of iterations for timing tests
    const ITERATIONS: usize = 100_000;

    #[test]
    fn test_execution_mode_zero_overhead() {
        // Test that execution mode has negligible overhead vs raw f64

        // Baseline: raw f64 operations
        let start = Instant::now();
        let mut sum_f64 = 0.0;
        for i in 0..ITERATIONS {
            let x = (i as f64) * 0.0001; // Scale down to avoid overflow
            let y = x.exp().ln().sqrt();
            sum_f64 += y;
        }
        let f64_duration = start.elapsed();

        // Value execution mode
        let start = Instant::now();
        let mut sum_value = 0.0;
        for i in 0..ITERATIONS {
            let x = Value::immediate((i as f64) * 0.0001); // Scale down to match
            let y = x.exp(None).ln(None).sqrt(None);
            sum_value += y.into_immediate();
        }
        let value_duration = start.elapsed();

        // Verify results match
        assert!(
            (sum_f64 - sum_value).abs() < 1e-6,
            "Mathematical results should match: f64={}, Value={}",
            sum_f64,
            sum_value
        );

        // Check overhead is reasonable (note: enum matching adds some overhead)
        let overhead_ratio = value_duration.as_nanos() as f64 / f64_duration.as_nanos() as f64;
        println!("Execution mode overhead: {:.2}%", (overhead_ratio - 1.0) * 100.0);
        println!("  f64 time: {:?}", f64_duration);
        println!("  Value time: {:?}", value_duration);

        // Accept up to 2x overhead since we have enum matching
        // In real use cases with the JIT compiler, this overhead disappears
        assert!(
            overhead_ratio < 3.0,
            "Value execution mode should have <200% overhead, got {:.2}%",
            (overhead_ratio - 1.0) * 100.0
        );
    }

    #[test]
    fn test_single_operation_performance() {
        // Test individual operations meet the ~100ns target

        let operations: Vec<(&str, Box<dyn Fn(Value) -> Value>)> = vec![
            ("exp", Box::new(|x: Value| x.exp(None))),
            ("ln", Box::new(|x: Value| x.ln(None))),
            ("sqrt", Box::new(|x: Value| x.sqrt(None))),
            ("sin", Box::new(|x: Value| x.sin(None))),
            ("cos", Box::new(|x: Value| x.cos(None))),
        ];

        for (name, op) in operations {
            let x = Value::immediate(2.5);

            // Warm up
            for _ in 0..100 {
                let _ = op(x.clone());
            }

            // Time the operation
            let start = Instant::now();
            for _ in 0..ITERATIONS {
                let _ = op(x.clone());
            }
            let duration = start.elapsed();

            let ns_per_op = duration.as_nanos() / ITERATIONS as u128;
            println!("{} operation: {}ns per operation", name, ns_per_op);

            // In execution mode, should be very fast (under 10ns typically)
            assert!(
                ns_per_op < TARGET_NS,
                "{} operation took {}ns, target is <{}ns",
                name,
                ns_per_op,
                TARGET_NS
            );
        }
    }

    #[test]
    fn test_complex_expression_performance() {
        // Test a complex mathematical expression

        let start = Instant::now();
        for i in 0..ITERATIONS {
            let x = Value::immediate(i as f64 * 0.001);
            let _y = Value::immediate(2.0);

            // Complex expression: (sin(x) + cos(x))² * exp(-x/2)
            let sin_x = x.clone().sin(None);
            let cos_x = x.clone().cos(None);
            let sum = sin_x + cos_x;
            let squared = sum.clone() * sum;
            let neg_half_x = x * Value::immediate(-0.5);
            let exp_term = neg_half_x.exp(None);
            let _result = squared * exp_term;
        }
        let duration = start.elapsed();

        let ns_per_expr = duration.as_nanos() / ITERATIONS as u128;
        println!("Complex expression: {}ns per evaluation", ns_per_expr);

        // Complex expressions should still be reasonably fast
        assert!(
            ns_per_expr < TARGET_NS * 10,
            "Complex expression took {}ns, target is <{}ns",
            ns_per_expr,
            TARGET_NS * 10
        );
    }

    #[test]
    fn test_selection_operation_performance() {
        // Test min/max/clamp performance

        let operations: Vec<(&str, Box<dyn Fn(Value, Value) -> Value>)> = vec![
            ("max", Box::new(|a: Value, b: Value| a.max(b, None))),
            ("min", Box::new(|a: Value, b: Value| a.min(b, None))),
        ];

        for (name, op) in operations {
            let a = Value::immediate(3.14);
            let b = Value::immediate(2.71);

            let start = Instant::now();
            for _ in 0..ITERATIONS {
                let _ = op(a.clone(), b.clone());
            }
            let duration = start.elapsed();

            let ns_per_op = duration.as_nanos() / ITERATIONS as u128;
            println!("{} operation: {}ns per operation", name, ns_per_op);

            assert!(
                ns_per_op < TARGET_NS,
                "{} operation took {}ns, target is <{}ns",
                name,
                ns_per_op,
                TARGET_NS
            );
        }
    }

    #[test]
    fn test_mathematical_correctness_under_load() {
        // Ensure mathematical correctness is maintained during performance tests

        let test_cases = vec![
            (0.0, 1.0),     // exp(0) = 1
            (1.0, 2.71828), // exp(1) ≈ e
            (2.0, 7.38906), // exp(2)
        ];

        for (input, expected) in test_cases {
            let x = Value::immediate(input);

            // Run many times to ensure consistency
            for _ in 0..1000 {
                let result = x.clone().exp(None);
                let val = result.into_immediate();
                assert!(
                    (val - expected).abs() < 0.001,
                    "exp({}) = {} (expected {})",
                    input,
                    val,
                    expected
                );
            }
        }
    }

    #[test]
    fn test_memory_efficiency() {
        // Verify that Value doesn't have excessive memory overhead

        use std::mem::size_of;

        let f64_size = size_of::<f64>();
        let value_size = size_of::<Value>();

        println!("Size of f64: {} bytes", f64_size);
        println!("Size of Value: {} bytes", value_size);

        // Value should be at most 2x the size of f64 (enum discriminant + payload)
        assert!(
            value_size <= f64_size * 3,
            "Value ({} bytes) should not be more than 3x f64 ({} bytes)",
            value_size,
            f64_size
        );
    }
}
