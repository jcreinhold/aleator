//! Numerical stability tests for linear algebra operations.
//!
//! Tests edge cases, ill-conditioned matrices, and numerical precision.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_math::CovarianceMatrix;
use approx::assert_relative_eq;

/// Test Cholesky decomposition with near-singular matrices.
#[test]
fn test_cholesky_near_singular() {
    // Create a matrix that is barely positive definite
    let n = 4;
    let mut cov = CovarianceMatrix::identity(n);

    // Make it nearly singular by adding small eigenvalues
    let v = vec![1.0, 0.1, 0.01, 0.001];
    cov.update(&v, 1e-6);

    // Should still decompose successfully with regularization
    let result = cov.solve(&vec![1.0; n]);
    assert!(result.is_ok(), "Failed to solve near-singular system");
}

/// Test Cholesky decomposition with various condition numbers.
#[test]
fn test_cholesky_condition_numbers() {
    for &kappa in &[1.0, 10.0, 100.0, 1000.0, 10000.0] {
        let n = 8;

        // Create matrix with specified condition number
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    // Diagonal: eigenvalues from 1 to kappa
                    let eigenval = 1.0 + (kappa - 1.0) * (i as f64) / (n as f64 - 1.0);
                    data[i * n + j] = eigenval;
                } else {
                    // Small off-diagonal elements
                    data[i * n + j] = 0.01 * ((i + j) as f64).sin();
                }
            }
        }

        let mut cov = CovarianceMatrix::from_full_matrix(data, n, 1e-10);
        let v = vec![1.0; n];

        let result = cov.solve(&v);
        assert!(result.is_ok(), "Failed for condition number {kappa}");

        // Verify solution accuracy
        if let Ok(solution) = result {
            // Multiply back: M * x should equal v
            let mv = cov.multiply_vector(&solution);
            for i in 0..n {
                assert_relative_eq!(mv[i], v[i], epsilon = kappa * 1e-8);
            }
        }
    }
}

/// Test stability of outer product updates.
#[test]
fn test_outer_product_stability() {
    let n = 16;
    let mut cov = CovarianceMatrix::identity(n);

    // Perform many small updates
    for i in 0..1000 {
        let mut v = vec![0.0; n];
        v[i % n] = 0.01;
        cov.update(&v, 0.001);
    }

    // Matrix should still be positive definite
    let test_vec = vec![1.0; n];
    let result = cov.solve(&test_vec);
    assert!(result.is_ok(), "Matrix became non-positive definite after updates");
}

/// Test matrix operations preserve symmetry.
#[test]
#[allow(clippy::needless_range_loop)] // Loop over indices is clearer for symmetry test
fn test_symmetry_preservation() {
    let n = 16;
    let mut cov = CovarianceMatrix::identity(n);

    // Perform random updates
    for _ in 0..20 {
        let v: Vec<f64> = (0..n).map(|i| ((i * 7) as f64).sin()).collect();
        cov.update(&v, 0.1);
    }

    // Check symmetry is preserved
    // We can't directly access the matrix, but we can verify through operations
    let e_i = |i: usize| {
        let mut v = vec![0.0; n];
        v[i] = 1.0;
        v
    };

    // M * e_i gives column i, M^T * e_i gives row i
    // For symmetric matrix, these should be equal
    for i in 0..n {
        let col_i = cov.multiply_vector(&e_i(i));

        // Since multiply_vector computes M * v and M is symmetric,
        // col_i[j] should equal col_j[i]
        for j in 0..n {
            let col_j = cov.multiply_vector(&e_i(j));
            assert_relative_eq!(col_i[j], col_j[i], epsilon = 1e-12);
        }
    }
}

/// Test Mahalanobis distance computation.
#[test]
fn test_mahalanobis_distance() {
    let n = 4;
    let mut cov = CovarianceMatrix::identity(n);

    // Distance from origin should be norm of vector for identity covariance
    let x = vec![3.0, 4.0, 0.0, 0.0];
    let dist = cov.mahalanobis_distance(&x).unwrap();
    assert_relative_eq!(dist, 5.0, epsilon = 1e-9);

    // Scale the covariance
    cov.add_regularization(3.0); // Now covariance is 4*I

    // Distance should scale accordingly
    let dist2 = cov.mahalanobis_distance(&x).unwrap();
    assert_relative_eq!(dist2, 2.5, epsilon = 1e-8);
}
