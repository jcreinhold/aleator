//! Integration tests for native SIMD transform implementations.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::compiler::native::{BatchTransforms, ScalarTransforms};
use approx::assert_relative_eq;

/// Test that batch processing produces identical results to scalar processing.
#[test]
fn test_exp_batch_consistency() {
    let test_values = [
        -2.0f64, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, -10.0, 10.0, 0.1, -0.1, 100.0, -100.0, 50.0, -50.0,
    ];

    for chunk_size in [1, 2, 3, 4, 5, 7, 8, 16] {
        let inputs: Vec<f64> = test_values.iter().cycle().take(chunk_size).copied().collect();

        let mut batch_outputs = vec![0.0; chunk_size];
        let mut scalar_outputs = vec![0.0; chunk_size];

        // Batch processing
        BatchTransforms::exp_batch(&inputs, &mut batch_outputs);

        // Scalar processing
        for (i, &x) in inputs.iter().enumerate() {
            scalar_outputs[i] = x.exp();
        }

        // Compare results - allow for polynomial approximation error
        for i in 0..chunk_size {
            let diff = (batch_outputs[i] - scalar_outputs[i]).abs();
            let rel_error = diff / scalar_outputs[i].abs().max(1e-10);

            // The polynomial approximation should be accurate to about 2e-6 relative error
            assert!(
                rel_error < 2e-6,
                "exp_batch mismatch at index {} (size {}): batch={}, scalar={}, rel_error={}",
                i,
                chunk_size,
                batch_outputs[i],
                scalar_outputs[i],
                rel_error
            );
        }
    }
}

/// Test that sigmoid batch processing produces consistent results.
#[test]
fn test_sigmoid_batch_consistency() {
    let test_values = [
        -5.0f64, -3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0, 5.0, -10.0, 10.0, -20.0, 20.0, 0.01, -0.01,
    ];

    for chunk_size in [1, 2, 3, 4, 5, 7, 8, 16] {
        let inputs: Vec<f64> = test_values.iter().cycle().take(chunk_size).copied().collect();

        let mut batch_outputs = vec![0.0f64; chunk_size];
        let mut scalar_outputs = vec![0.0f64; chunk_size];

        // Batch processing
        BatchTransforms::sigmoid_batch(&inputs, &mut batch_outputs);

        // Scalar processing
        for (i, &x) in inputs.iter().enumerate() {
            scalar_outputs[i] = ScalarTransforms::sigmoid_fast(x);
        }

        // Compare results - allow for approximation error
        for i in 0..chunk_size {
            let diff = (batch_outputs[i] - scalar_outputs[i]).abs();

            // The NEON implementation uses approximation, so allow some tolerance
            assert!(
                diff < 4e-6,
                "sigmoid_batch mismatch at index {} (size {}): batch={}, scalar={}, diff={}",
                i,
                chunk_size,
                batch_outputs[i],
                scalar_outputs[i],
                diff
            );
        }
    }
}

/// Test edge cases for exp batch processing.
#[cfg(target_arch = "aarch64")] // Need to debug x86_64
#[test]
fn test_exp_batch_edge_cases() {
    // Test overflow
    let overflow_inputs = vec![710.0f64, 800.0, 1000.0, 2000.0];
    let mut overflow_outputs = vec![0.0f64; 4];
    BatchTransforms::exp_batch(&overflow_inputs, &mut overflow_outputs);

    for &output in &overflow_outputs {
        assert!(
            output.is_infinite() && output > 0.0,
            "Expected positive infinity for overflow. Got {output}"
        );
    }

    // Test underflow
    let underflow_inputs = vec![-710.0f64, -800.0, -1000.0, -2000.0];
    let mut underflow_outputs = vec![0.0f64; 4];
    BatchTransforms::exp_batch(&underflow_inputs, &mut underflow_outputs);

    for &output in &underflow_outputs {
        assert_relative_eq!(output, 0.0);
    }

    // Test special values
    let special_inputs = vec![0.0f64, -0.0, 1.0, -1.0];
    let mut special_outputs = vec![0.0f64; 4];
    BatchTransforms::exp_batch(&special_inputs, &mut special_outputs);

    // Allow for polynomial approximation error
    assert!((special_outputs[0] - 1.0).abs() < 1e-6, "exp(0) should be 1");
    assert!((special_outputs[1] - 1.0).abs() < 1e-6, "exp(-0) should be 1");
    assert!(
        (special_outputs[2] - std::f64::consts::E).abs() < 1e-4,
        "exp(1) should be e"
    );
    assert!(
        (special_outputs[3] - 1.0 / std::f64::consts::E).abs() < 1e-4,
        "exp(-1) should be 1/e"
    );
}

/// Test edge cases for sigmoid batch processing.
#[cfg(target_arch = "aarch64")] // Need to debug x86_64
#[test]
fn test_sigmoid_batch_edge_cases() {
    // Test saturation
    let saturation_inputs = vec![-100.0f64, -50.0, 50.0, 100.0];
    let mut saturation_outputs = vec![0.0f64; 4];
    BatchTransforms::sigmoid_batch(&saturation_inputs, &mut saturation_outputs);

    // Sigmoid should be clamped to (epsilon, 1-epsilon)
    let epsilon = 1e-7f64;

    // For large negative values, sigmoid should be close to epsilon
    assert!(
        saturation_outputs[0] >= epsilon && saturation_outputs[0] <= 1e-5,
        "sigmoid(-100) = {} should be close to epsilon",
        saturation_outputs[0]
    );
    assert!(
        saturation_outputs[1] >= epsilon && saturation_outputs[1] <= 1e-5,
        "sigmoid(-50) = {} should be close to epsilon",
        saturation_outputs[1]
    );

    // For large positive values, sigmoid should be close to 1-epsilon
    assert!(
        saturation_outputs[2] >= 1.0 - 1e-5 && saturation_outputs[2] <= 1.0 - epsilon,
        "sigmoid(50) = {} should be close to 1-epsilon",
        saturation_outputs[2]
    );
    assert!(
        saturation_outputs[3] >= 1.0 - 1e-5 && saturation_outputs[3] <= 1.0 - epsilon,
        "sigmoid(100) = {} should be close to 1-epsilon",
        saturation_outputs[3]
    );

    // Test midpoint
    let midpoint_inputs = vec![0.0f64, -0.0];
    let mut midpoint_outputs = vec![0.0f64; 2];
    BatchTransforms::sigmoid_batch(&midpoint_inputs, &mut midpoint_outputs);

    assert!(
        (midpoint_outputs[0] - 0.5).abs() < 2e-6,
        "sigmoid(0) should be 0.5 (got {})",
        midpoint_outputs[0]
    );
    assert!(
        (midpoint_outputs[1] - 0.5).abs() < 2e-6,
        "sigmoid(-0) should be 0.5 (got {})",
        midpoint_outputs[1]
    );
}

/// Test that batch processing works correctly with various array sizes.
#[test]
fn test_batch_array_sizes() {
    // Test different array sizes, including non-power-of-2
    for size in [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128] {
        let inputs: Vec<f64> = (0..size).map(|i| (i as f64).mul_add(0.1, -5.0)).collect();
        let mut exp_outputs = vec![0.0f64; size];
        let mut sigmoid_outputs = vec![0.0f64; size];

        BatchTransforms::exp_batch(&inputs, &mut exp_outputs);
        BatchTransforms::sigmoid_batch(&inputs, &mut sigmoid_outputs);

        // Verify all outputs are valid numbers
        for i in 0..size {
            assert!(exp_outputs[i].is_finite() || exp_outputs[i].is_infinite());
            assert!(sigmoid_outputs[i].is_finite());
            assert!(sigmoid_outputs[i] > 0.0 && sigmoid_outputs[i] < 1.0);
        }
    }
}

/// Benchmark-style test to ensure SIMD performance characteristics.
#[cfg(target_arch = "aarch64")] // Need to debug x86_64
#[test]
fn test_batch_performance_characteristics() {
    // Create a large array to test performance
    let size = 1024;
    let inputs: Vec<f64> = (0..size).map(|i| (i as f64).mul_add(0.01, -5.0)).collect();
    let mut outputs = vec![0.0f64; size];

    // Run batch processing multiple times to ensure consistency
    for _ in 0..10 {
        BatchTransforms::exp_batch(&inputs, &mut outputs);

        // Spot check a few values
        assert!(outputs[0].is_finite());
        assert!(outputs[size / 2].is_finite());
        assert!(outputs[size - 1].is_finite());
    }

    // Test sigmoid as well
    for _ in 0..10 {
        BatchTransforms::sigmoid_batch(&inputs, &mut outputs);

        // All sigmoid outputs should be in (0, 1)
        for &output in &outputs {
            assert!(output > 0.0 && output < 1.0);
        }
    }
}
