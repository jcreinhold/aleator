//! Numerical stability tests for linear algebra operations.
//!
//! Tests edge cases, ill-conditioned matrices, and numerical precision.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_math::linalg::{matrix::CovarianceMatrix, ops};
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

/// Test vector operations with various sizes.
#[test]
fn test_vector_operations_correctness() {
    // Test various sizes including non-aligned
    for n in [7, 15, 31, 63, 127, 255] {
        let x = (0..n).map(|i| (i as f64).sin()).collect::<Vec<_>>();
        let y = (0..n).map(|i| (i as f64).cos()).collect::<Vec<_>>();

        // Test dot product
        let dot_result = ops::dot(&x, &y);
        let expected_dot: f64 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
        assert_relative_eq!(dot_result, expected_dot, epsilon = 1e-14);

        // Test axpy
        let mut y_result = y.clone();
        ops::axpy(2.5, &x, 1.5, &mut y_result);

        for i in 0..n {
            let expected = 2.5f64.mul_add(x[i], 1.5 * y[i]);
            assert_relative_eq!(y_result[i], expected, epsilon = 1e-14);
        }

        // Test scale
        let mut x_result = x.clone();
        ops::scale(3.1, &mut x_result);

        for i in 0..n {
            assert_relative_eq!(x_result[i], x[i] * 3.1, epsilon = 1e-14);
        }
    }
}

/// Test blocked Cholesky produces same result as standard.
#[test]
fn test_blocked_cholesky_equivalence() {
    use aleator_math::linalg::cholesky::blocked::cholesky_decompose_blocked;
    use aleator_math::linalg::cholesky::cholesky_decompose_inplace;

    for n in [8, 16, 32, 64, 128] {
        // Create positive definite matrix
        let mut matrix = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let val = if i == j {
                    n as f64 + (i as f64).sin().abs()
                } else {
                    0.1 * ((i + j) as f64).cos()
                };
                matrix[i * n + j] = val;
                if i != j {
                    matrix[j * n + i] = val;
                }
            }
        }

        let mut standard = matrix.clone();
        let mut blocked = matrix.clone();

        let success_standard = cholesky_decompose_inplace(&mut standard, n);
        let success_blocked = cholesky_decompose_blocked(&mut blocked, n);

        assert_eq!(success_standard, success_blocked);

        if success_standard {
            // Results should be nearly identical
            for i in 0..n * n {
                assert_relative_eq!(standard[i], blocked[i], epsilon = 1e-12);
            }
        }
    }
}

/// Test operations with extreme values.
#[test]
fn test_extreme_values() {
    let n = 8;

    // Test with very small values
    let small = vec![1e-100; n];
    let result = ops::dot(&small, &small);
    assert!(result.is_finite());
    assert!(result >= 0.0);

    // Test with very large values (but not overflow)
    let large = vec![1e100; n];
    let mut y = vec![1.0; n];
    ops::axpy(1e-100, &large, 1.0, &mut y);

    for val in &y {
        assert!(val.is_finite());
    }

    // Test mixed scales
    let mixed: Vec<f64> = (0..n).map(|i| 10_f64.powi(i as i32 - 4)).collect();
    let result = ops::dot(&mixed, &mixed);
    assert!(result.is_finite());
    assert!(result > 0.0);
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

/// Test numerical stability of triangular solves.
#[test]
fn test_triangular_solve_stability() {
    for n in [4, 8, 16, 32] {
        // Create well-conditioned lower triangular matrix
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                if i == j {
                    l[i * n + j] = 0.1f64.mul_add(i as f64, 1.0);
                } else {
                    l[i * n + j] = 0.01 * (i - j) as f64;
                }
            }
        }

        let b = vec![1.0; n];
        let mut x = vec![0.0; n];

        // Forward solve
        ops::solve_triangular(&l, &b, &mut x, n, true);

        // Verify: L * x = b
        let mut result = vec![0.0; n];
        ops::gemv(1.0, &l, &x, 0.0, &mut result, n);

        for i in 0..n {
            assert_relative_eq!(result[i], b[i], epsilon = 1e-12);
        }
    }
}
