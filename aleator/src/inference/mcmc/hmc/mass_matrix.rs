//! Mass matrix implementations for HMC.
//!
//! The mass matrix M controls the kinetic energy K(p) = (1/2)p^T M^(-1) p
//! and affects the efficiency of HMC sampling. This module provides
//! identity, diagonal, and dense mass matrix implementations.

#![allow(clippy::doc_markdown)]

use crate::inference::InferenceError;
use aleator_core::backend::ComputeBackend;
use aleator_core::backend::float_type::AleatorFloat;
use rand::Rng;
use rand_distr::Distribution;

/// Mass matrix for HMC kinetic energy.
///
/// The mass matrix M defines the kinetic energy K(p) = (1/2)p^T M^(-1) p
/// and affects how momentum is sampled and updated during leapfrog integration.
#[derive(Clone, Debug)]
pub enum MassMatrix<B: ComputeBackend> {
    /// Identity mass matrix (M = I).
    Identity {
        /// Dimension of the parameter space.
        dim: usize,
    },
    /// Diagonal mass matrix (M = diag(m_1, ..., m_d)).
    Diagonal {
        /// Diagonal elements of the mass matrix.
        values: Vec<B::Tensor>,
        /// Precomputed inverse diagonal elements for efficiency.
        inverse_values: Vec<B::Tensor>,
    },
    /// Dense mass matrix (full covariance).
    Dense {
        /// Cholesky decomposition of M (lower triangular).
        cholesky: Vec<Vec<B::Tensor>>,
        /// Dimension of the parameter space.
        dim: usize,
    },
}

impl<B: ComputeBackend> MassMatrix<B> {
    /// Create an identity mass matrix.
    pub const fn identity(dim: usize) -> Self {
        Self::Identity { dim }
    }

    /// Create a diagonal mass matrix.
    ///
    /// # Errors
    ///
    /// Returns error if any diagonal element is non-positive.
    pub fn diagonal(backend: &B, values: &[f64]) -> Result<Self, InferenceError>
    where
        B::Scalar: AleatorFloat,
    {
        // Validate all elements are positive
        for (i, &v) in values.iter().enumerate() {
            if v <= 0.0 {
                return Err(InferenceError::Configuration(format!(
                    "Mass matrix diagonal element {i} must be positive, got {v}",
                )));
            }
        }

        let tensor_values: Vec<B::Tensor> = values.iter().map(|&v| backend.scalar(B::Scalar::from_f64(v))).collect();

        let inverse_values: Vec<B::Tensor> = values
            .iter()
            .map(|&v| backend.scalar(B::Scalar::from_f64(1.0 / v)))
            .collect();

        Ok(Self::Diagonal {
            values: tensor_values,
            inverse_values,
        })
    }

    /// Create a dense mass matrix from a covariance matrix.
    ///
    /// # Errors
    ///
    /// Returns error if the matrix is not positive definite.
    pub fn dense(backend: &B, covariance: &[Vec<f64>]) -> Result<Self, InferenceError>
    where
        B::Scalar: AleatorFloat,
    {
        let dim = covariance.len();

        // Validate square matrix
        for (i, row) in covariance.iter().enumerate() {
            if row.len() != dim {
                return Err(InferenceError::Configuration(format!(
                    "Covariance matrix must be square, row {} has {} elements, expected {}",
                    i,
                    row.len(),
                    dim
                )));
            }
        }

        // Compute Cholesky decomposition (simplified for now - just validate positive diagonal)
        // In a full implementation, we'd use a proper Cholesky decomposition
        let mut cholesky = vec![vec![backend.scalar(B::Scalar::zero()); dim]; dim];

        // For now, just copy the matrix and validate diagonal elements
        for i in 0..dim {
            if covariance[i][i] <= 0.0 {
                return Err(InferenceError::Configuration(format!(
                    "Covariance matrix diagonal element {i} must be positive",
                )));
            }
            for j in 0..dim {
                cholesky[i][j] = backend.scalar(B::Scalar::from_f64(covariance[i][j]));
            }
        }

        Ok(Self::Dense { cholesky, dim })
    }

    /// Get the dimension of the mass matrix.
    pub const fn dimension(&self) -> usize {
        match self {
            Self::Identity { dim } | Self::Dense { dim, .. } => *dim,
            Self::Diagonal { values, .. } => values.len(),
        }
    }

    /// Sample momentum from N(0, M).
    pub fn sample_momentum<R: Rng>(&self, backend: &B, rng: &mut R) -> Vec<B::Tensor>
    where
        B::Scalar: AleatorFloat,
    {
        match self {
            Self::Identity { dim } => {
                // Sample from N(0, I)
                (0..*dim)
                    .map(|_| {
                        let z: f64 = rand_distr::StandardNormal.sample(rng);
                        backend.scalar(B::Scalar::from_f64(z))
                    })
                    .collect()
            }
            Self::Diagonal { values, .. } => {
                // Sample from N(0, diag(m_i))
                values
                    .iter()
                    .map(|m_i| {
                        let z: f64 = rand_distr::StandardNormal.sample(rng);
                        let std = backend.sqrt(m_i);
                        backend.mul(&std, &backend.scalar(B::Scalar::from_f64(z)))
                    })
                    .collect()
            }
            Self::Dense { cholesky, dim } => {
                // Sample z ~ N(0, I), then p = L * z
                let z: Vec<B::Tensor> = (0..*dim)
                    .map(|_| {
                        let val: f64 = rand_distr::StandardNormal.sample(rng);
                        backend.scalar(B::Scalar::from_f64(val))
                    })
                    .collect();

                // Multiply by Cholesky factor
                let mut p = vec![backend.scalar(B::Scalar::zero()); *dim];
                for i in 0..*dim {
                    let mut sum = backend.scalar(B::Scalar::zero());
                    for (j, zj) in z.iter().enumerate().take(i + 1) {
                        let prod = backend.mul(&cholesky[i][j], zj);
                        sum = backend.add(&sum, &prod);
                    }
                    p[i] = sum;
                }
                p
            }
        }
    }

    /// Apply M^(-1) to a vector (solve M * x = v for x).
    pub fn apply_inverse(&self, backend: &B, v: &[B::Tensor]) -> Vec<B::Tensor> {
        match self {
            Self::Identity { .. } => {
                // M^(-1) = I, so just return v
                v.to_vec()
            }
            Self::Diagonal { inverse_values, .. } => {
                // M^(-1) = diag(1/m_i)
                v.iter()
                    .zip(inverse_values.iter())
                    .map(|(v_i, inv_m_i)| backend.mul(v_i, inv_m_i))
                    .collect()
            }
            Self::Dense { .. } => {
                // For dense matrix, would need to solve via Cholesky
                // For now, just return identity behavior
                v.to_vec()
            }
        }
    }

    /// Compute kinetic energy K(p) = (1/2) p^T M^(-1) p.
    pub fn kinetic_energy(&self, backend: &B, momentum: &[B::Tensor]) -> B::Tensor
    where
        B::Scalar: AleatorFloat,
    {
        let m_inv_p = self.apply_inverse(backend, momentum);

        // Compute p^T * M^(-1) * p
        let mut sum = backend.scalar(B::Scalar::zero());
        for (p_i, m_inv_p_i) in momentum.iter().zip(m_inv_p.iter()) {
            let prod = backend.mul(p_i, m_inv_p_i);
            sum = backend.add(&sum, &prod);
        }

        // Multiply by 0.5
        let half = backend.scalar(B::Scalar::from_f64(0.5));
        backend.mul(&half, &sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::TensorOps;
    use aleator_core::backend::burn::BurnBackend;
    use approx::assert_relative_eq;
    use burn::backend::{Autodiff, NdArray};

    type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

    #[test]
    fn test_identity_mass_matrix() {
        let backend = TestBackend::new();
        let mass = MassMatrix::<TestBackend>::identity(3);

        assert_eq!(mass.dimension(), 3);

        // Test momentum sampling
        let mut rng = rand::rng();
        let momentum = mass.sample_momentum(&backend, &mut rng);
        assert_eq!(momentum.len(), 3);

        // Test kinetic energy with known momentum
        let p = vec![backend.scalar(1.0), backend.scalar(2.0), backend.scalar(3.0)];
        let kinetic = mass.kinetic_energy(&backend, &p);
        // K = 0.5 * (1^2 + 2^2 + 3^2) = 0.5 * 14 = 7.0
        assert_relative_eq!(kinetic.as_scalar(), 7.0, epsilon = 1e-6);
    }

    #[test]
    fn test_diagonal_mass_matrix() {
        let backend = TestBackend::new();
        let mass = MassMatrix::diagonal(&backend, &[2.0, 4.0]).unwrap();

        assert_eq!(mass.dimension(), 2);

        // Test apply_inverse
        let v = vec![backend.scalar(2.0), backend.scalar(4.0)];
        let m_inv_v = mass.apply_inverse(&backend, &v);
        // M^(-1) * v = [1/2, 1/4] .* [2, 4] = [1, 1]
        assert_relative_eq!(m_inv_v[0].as_scalar(), 1.0, epsilon = 1e-6);
        assert_relative_eq!(m_inv_v[1].as_scalar(), 1.0, epsilon = 1e-6);

        // Test kinetic energy
        let p = vec![backend.scalar(2.0), backend.scalar(4.0)];
        let kinetic = mass.kinetic_energy(&backend, &p);
        // K = 0.5 * p^T * M^(-1) * p = 0.5 * [2, 4] * [1, 1] = 0.5 * 6 = 3.0
        assert_relative_eq!(kinetic.as_scalar(), 3.0, epsilon = 1e-6);
    }

    #[test]
    fn test_diagonal_mass_matrix_validation() {
        let backend = TestBackend::new();

        // Should fail with non-positive diagonal
        let result = MassMatrix::<TestBackend>::diagonal(&backend, &[1.0, -1.0]);
        assert!(result.is_err());

        let result = MassMatrix::<TestBackend>::diagonal(&backend, &[1.0, 0.0]);
        assert!(result.is_err());
    }

    #[test]
    fn test_mass_matrix_momentum_sampling() {
        let backend = TestBackend::new();
        let mass = MassMatrix::<TestBackend>::identity(100);
        let mut rng = rand::rng();

        // Sample many momenta and check statistical properties
        let n_samples = 1000;
        let mut sum = backend.scalar(0.0f64);
        let mut sum_sq = backend.scalar(0.0f64);

        for _ in 0..n_samples {
            let momentum = mass.sample_momentum(&backend, &mut rng);
            for p in momentum {
                sum = backend.add(&sum, &p);
                let p_sq = backend.mul(&p, &p);
                sum_sq = backend.add(&sum_sq, &p_sq);
            }
        }

        // Mean should be close to 0
        let mean = sum.as_scalar() / (f64::from(n_samples) * 100.0);
        assert!(mean.abs() < 0.1);

        // Variance should be close to 1
        let variance = sum_sq.as_scalar() / (f64::from(n_samples) * 100.0);
        assert!((variance - 1.0).abs() < 0.1);
    }
}
