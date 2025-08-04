//! Test mathematical correctness of mass matrix operations.

#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use aleator::metropolis_hastings::linalg::CovarianceMatrix;
use fastrand::Rng;
use std::f64::consts::PI;

/// Sample from standard normal distribution using Box-Muller transform
fn sample_standard_normal(rng: &mut Rng) -> f64 {
    let u1 = rng.f64();
    let u2 = rng.f64();
    let u1 = if u1 == 0.0 { f64::EPSILON } else { u1 };
    (-2.0_f64 * u1.ln()).sqrt() * (2.0_f64 * PI * u2).cos()
}

#[test]
fn test_identity_matrix_operations() {
    let mut mass_matrix = CovarianceMatrix::identity(3);
    let test_vector = vec![1.0, 2.0, 3.0];

    // M * v should equal v for identity matrix
    let mv = mass_matrix.multiply_vector(&test_vector);
    for i in 0..3 {
        assert!(
            (mv[i] - test_vector[i]).abs() < 1e-12,
            "Identity multiplication failed: {} != {}",
            mv[i],
            test_vector[i]
        );
    }

    // M^(-1) * v should equal v for identity matrix
    let m_inv_v = mass_matrix.solve(&test_vector).unwrap();
    for i in 0..3 {
        assert!(
            (m_inv_v[i] - test_vector[i]).abs() < 1e-12,
            "Identity solve failed: {} != {}",
            m_inv_v[i],
            test_vector[i]
        );
    }

    // Quadratic form v^T * M^(-1) * v should equal ||v||^2 for identity
    let expected_quad = test_vector.iter().map(|x| x * x).sum::<f64>();
    let actual_quad = mass_matrix.quadratic_form_inv(&test_vector).unwrap();
    assert!(
        (actual_quad - expected_quad).abs() < 1e-12,
        "Identity quadratic form failed: {actual_quad} != {expected_quad}"
    );
}

#[test]
fn test_matrix_vector_consistency() {
    // Test that M * (M^(-1) * v) = v for any matrix
    let mut mass_matrix = CovarianceMatrix::identity(2);

    // Make it non-identity by adding some structure
    mass_matrix.update(&[1.0, 1.0], 0.5);

    let test_vector = vec![3.0, 7.0];

    // Test matrix-vector multiply and solve consistency: M * (M^(-1) * v) = v
    let m_inv_v = mass_matrix.solve(&test_vector).unwrap();
    let m_times_m_inv_v = mass_matrix.multiply_vector(&m_inv_v);

    for i in 0..2 {
        assert!(
            (m_times_m_inv_v[i] - test_vector[i]).abs() < 1e-7,
            "M * M^(-1) * v != v at {}: {} != {}",
            i,
            m_times_m_inv_v[i],
            test_vector[i]
        );
    }
}

#[test]
fn test_momentum_sampling_properties() {
    let mut rng = Rng::new();
    let mut mass_matrix = CovarianceMatrix::identity(2);

    // Sample many momentum vectors
    let n_samples = 1000;
    let mut samples = Vec::new();

    for _ in 0..n_samples {
        let z = vec![sample_standard_normal(&mut rng), sample_standard_normal(&mut rng)];
        let p = mass_matrix.sample_multivariate_normal(&z).unwrap();
        samples.push(p);
    }

    // Check sample statistics (for identity matrix, should be N(0, I))
    let mean_0: f64 = samples.iter().map(|s| s[0]).sum::<f64>() / f64::from(n_samples);
    let mean_1: f64 = samples.iter().map(|s| s[1]).sum::<f64>() / f64::from(n_samples);

    let var_0: f64 = samples.iter().map(|s| (s[0] - mean_0).powi(2)).sum::<f64>() / f64::from(n_samples);
    let var_1: f64 = samples.iter().map(|s| (s[1] - mean_1).powi(2)).sum::<f64>() / f64::from(n_samples);

    // Should have mean ≈ 0, variance ≈ 1 (identity matrix)
    assert!(mean_0.abs() < 0.2, "Sample mean[0] too far from 0: {mean_0}");
    assert!(mean_1.abs() < 0.2, "Sample mean[1] too far from 0: {mean_1}");
    assert!((var_0 - 1.0).abs() < 0.3, "Sample var[0] too far from 1: {var_0}");
    assert!((var_1 - 1.0).abs() < 0.3, "Sample var[1] too far from 1: {var_1}");
}

#[test]
fn test_quadratic_form_accuracy() {
    let mut mass_matrix = CovarianceMatrix::identity(3);
    let test_vector = vec![2.0, 3.0, 4.0];

    // For identity matrix: v^T * I^(-1) * v = v^T * v = ||v||^2
    let expected = test_vector.iter().map(|x| x * x).sum::<f64>();
    let actual = mass_matrix.quadratic_form_inv(&test_vector).unwrap();

    assert!(
        (actual - expected).abs() < 1e-12,
        "Quadratic form failed: {actual} != {expected}"
    );
}

#[test]
fn test_cholesky_consistency() {
    // Test that L * L^T reconstruction works
    let mut mass_matrix = CovarianceMatrix::identity(2);

    // Add some off-diagonal structure
    mass_matrix.update(&[1.0, 1.0], 0.3);

    // Get Cholesky factor
    let _chol_factor = mass_matrix.cholesky_factor().unwrap();

    // Test that solve still works correctly
    let test_vec = vec![1.0, 2.0];
    let solution = mass_matrix.solve(&test_vec).unwrap();
    let reconstruction = mass_matrix.multiply_vector(&solution);

    for i in 0..2 {
        assert!(
            (reconstruction[i] - test_vec[i]).abs() < 1e-7,
            "Cholesky solve reconstruction failed: {} != {}",
            reconstruction[i],
            test_vec[i]
        );
    }
}

#[test]
fn test_diagonal_access() {
    let mut mass_matrix = CovarianceMatrix::identity(3);

    // Should start as identity
    let diag = mass_matrix.diagonal();
    assert_eq!(diag, vec![1.0, 1.0, 1.0]);

    // Should correctly identify as diagonal
    assert!(mass_matrix.is_diagonal());

    // Add off-diagonal elements
    mass_matrix.update(&[1.0, 1.0, 0.0], 0.1);

    // Should no longer be diagonal
    assert!(!mass_matrix.is_diagonal());
}

#[test]
fn test_regularization() {
    let mut mass_matrix = CovarianceMatrix::identity(2);

    // Add regularization
    mass_matrix.add_regularization(0.01);

    // Diagonal should now be 1.01
    let diag = mass_matrix.diagonal();
    for &d in &diag {
        assert!((d - 1.01).abs() < 1e-12, "Regularization failed: diagonal = {d}");
    }
}
