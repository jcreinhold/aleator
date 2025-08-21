//! Profile the impact of memory pool and SIMD optimizations.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

#[cfg(feature = "simd")]
use aleator::linalg::CovarianceMatrix;
#[cfg(feature = "simd")]
use aleator::simd;
#[cfg(feature = "simd")]
use std::time::Instant;

fn main() {
    println!("Performance Optimization Validation");
    println!("===================================\n");

    // Test 1: Matrix solve with workspace pooling
    #[cfg(feature = "simd")]
    profile_matrix_solve();

    // Test 2: SIMD ln operations
    #[cfg(feature = "simd")]
    profile_simd_ln();
}

#[cfg(feature = "simd")]
fn profile_matrix_solve() {
    println!("Matrix Solve (with workspace pooling):");
    println!("--------------------------------------");

    let dims = [8, 16, 32];
    let iterations = 100_000;

    for &dim in &dims {
        let mut matrix = CovarianceMatrix::identity(dim);
        let v = vec![1.0; dim];

        // Warmup
        for _ in 0..1000 {
            let _ = matrix.solve(&v);
        }

        // Benchmark
        let start = Instant::now();
        for _ in 0..iterations {
            let _ = matrix.solve(&v).unwrap();
        }
        let elapsed = start.elapsed();

        let ops_per_sec = f64::from(iterations) / elapsed.as_secs_f64();
        let ns_per_op = elapsed.as_nanos() / iterations as u128;

        println!("  Dim {dim}: {ops_per_sec:.2} ops/sec ({ns_per_op} ns/op)");
    }
    println!();
}

#[cfg(feature = "simd")]
fn profile_simd_ln() {
    println!("SIMD ln operations (M4 MacBook NEON):");
    println!("--------------------------------------");

    let sizes = [16, 64, 256, 1024];
    let iterations = 1_000_000; // More iterations for better precision

    for &size in &sizes {
        // Test values that exercise full range
        let data: Vec<f64> = (0..size).map(|i| f64::from(i).mul_add(0.01, 0.1)).collect();

        // Warmup
        for _ in 0..1000 {
            let mut temp = data.clone();
            simd::batch_ln(&mut temp);
        }

        // Benchmark SIMD batch_ln
        let start = Instant::now();
        for _ in 0..iterations {
            let mut temp = data.clone();
            simd::batch_ln(&mut temp);
        }
        let simd_elapsed = start.elapsed();

        // Benchmark scalar version
        let start = Instant::now();
        for _ in 0..iterations {
            let mut temp = data.clone();
            for v in &mut temp {
                *v = v.ln();
            }
        }
        let scalar_elapsed = start.elapsed();

        let total_ops = f64::from(iterations * size);
        let simd_ops_per_sec = total_ops / simd_elapsed.as_secs_f64();
        let scalar_ops_per_sec = total_ops / scalar_elapsed.as_secs_f64();
        let speedup = scalar_elapsed.as_secs_f64() / simd_elapsed.as_secs_f64();

        println!(
            "  Size {}: SIMD {:.1}M ln/sec, Scalar {:.1}M ln/sec, Speedup: {:.2}x",
            size,
            simd_ops_per_sec / 1_000_000.0,
            scalar_ops_per_sec / 1_000_000.0,
            speedup
        );

        // Accuracy test
        let test_val = std::f64::consts::E;
        let mut simd_test = vec![test_val; 2];
        simd::batch_ln(&mut simd_test);
        let expected = test_val.ln();
        let error = ((simd_test[0] - expected) / expected).abs() * 100.0;
        println!("    Accuracy: {error:.4}% relative error");
    }
    println!();
}
