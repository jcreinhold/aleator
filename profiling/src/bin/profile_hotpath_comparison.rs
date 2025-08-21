//! Compare hot path performance before and after optimizations.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator::linalg::CovarianceMatrix;
#[cfg(feature = "simd")]
use aleator::simd;
use std::time::Instant;

fn main() {
    println!("Hot Path Performance Comparison");
    println!("===============================\n");

    // Test 1: Profile matrix operations with workspace pooling
    profile_matrix_operations();

    // Test 2: Profile ln operations with SIMD
    #[cfg(feature = "simd")]
    profile_ln_operations();
}

// This function tests our workspace pooling optimization
fn profile_matrix_operations() {
    println!("Matrix Operations (with workspace pooling):");
    println!("-------------------------------------------");

    let dims = [8, 16, 32];
    let iterations = 50_000;

    for &dim in &dims {
        let mut matrix = CovarianceMatrix::identity(dim);
        let v = vec![1.0; dim];

        // Warmup
        for _ in 0..1000 {
            let _ = matrix.solve(&v);
        }

        let start = Instant::now();
        for _ in 0..iterations {
            let _ = matrix.solve(&v).unwrap();
        }
        let elapsed = start.elapsed();

        let ops_per_sec = f64::from(iterations) / elapsed.as_secs_f64();
        let ns_per_op = elapsed.as_nanos() / iterations as u128;

        println!(
            "  Dim {}: {:.2}M ops/sec ({} ns/op)",
            dim,
            ops_per_sec / 1_000_000.0,
            ns_per_op
        );
    }
    println!();
}

#[cfg(feature = "simd")]
fn profile_ln_operations() {
    println!("ln Operations (SIMD vs Scalar):");
    println!("-------------------------------");

    let size = 1000;
    let iterations = 1_000_000;
    let data: Vec<f64> = (0..size).map(|i| f64::from(i).mul_add(0.001, 0.1)).collect();

    // Test scalar
    let start = Instant::now();
    for _ in 0..iterations {
        let mut temp = data.clone();
        for v in &mut temp {
            *v = v.ln();
        }
    }
    let scalar_elapsed = start.elapsed();

    // Test SIMD
    let start = Instant::now();
    for _ in 0..iterations {
        let mut temp = data.clone();
        simd::batch_ln(&mut temp);
    }
    let simd_elapsed = start.elapsed();

    let total_ops = f64::from(iterations * size);
    let scalar_ops_per_sec = total_ops / scalar_elapsed.as_secs_f64();
    let simd_ops_per_sec = total_ops / simd_elapsed.as_secs_f64();
    let speedup = scalar_elapsed.as_secs_f64() / simd_elapsed.as_secs_f64();

    println!(
        "  Size {}: Scalar {:.1}M ln/sec, SIMD {:.1}M ln/sec",
        size,
        scalar_ops_per_sec / 1_000_000.0,
        simd_ops_per_sec / 1_000_000.0
    );
    println!("  Speedup: {speedup:.2}x");
    println!();
}
