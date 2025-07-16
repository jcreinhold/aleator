use aleator_core::backend::burn::GradientBackend;
use thiserror::Error;

/// Errors that can occur when working with mass matrices
#[derive(Debug, Error)]
pub enum MassMatrixError {
    /// Mass matrix dimension mismatch
    #[error("Mass matrix dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected dimension
        expected: usize,
        /// Actual dimension
        actual: usize,
    },

    /// Mass matrix is not positive definite
    #[error("Mass matrix not positive definite")]
    NotPositiveDefinite,

    /// Invalid mass matrix element
    #[error("Invalid mass matrix element: {value}")]
    InvalidElement {
        /// The invalid element value
        value: f64,
    },
}

/// Mass matrix for HMC
#[derive(Debug, Clone)]
pub enum MassMatrix<B: GradientBackend> {
    /// Identity matrix (unit mass)
    Identity(usize),
    /// Diagonal matrix
    Diagonal(Vec<B::Scalar>),
    /// Full matrix (for future extensions)
    Full(Vec<Vec<B::Scalar>>),
}

impl<B: GradientBackend> MassMatrix<B> {
    /// Create an identity mass matrix
    pub const fn identity(dim: usize) -> Self {
        Self::Identity(dim)
    }

    /// Create a diagonal mass matrix
    ///
    /// # Errors
    ///
    /// Returns [`MassMatrixError::NotPositiveDefinite`] if any mass is not positive and finite.
    pub fn diagonal(masses: Vec<f64>) -> Result<Self, MassMatrixError> {
        if masses.iter().any(|&m| m <= 0.0 || !m.is_finite()) {
            return Err(MassMatrixError::NotPositiveDefinite);
        }

        let mass_scalars: Vec<B::Scalar> = masses.into_iter().map(B::from_f64).collect();

        Ok(Self::Diagonal(mass_scalars))
    }

    /// Get the dimensionality of the mass matrix
    pub const fn dimensionality(&self) -> usize {
        match self {
            Self::Identity(dim) => *dim,
            Self::Diagonal(masses) => masses.len(),
            Self::Full(matrix) => matrix.len(),
        }
    }

    /// Get inverse mass matrix as vector (for diagonal case)
    ///
    /// # Errors
    ///
    /// Returns [`MassMatrixError::NotPositiveDefinite`] if called on a full mass matrix,
    /// which is not yet implemented.
    pub fn inverse_diagonal(&self) -> Result<Vec<B::Scalar>, MassMatrixError> {
        match self {
            Self::Identity(dim) => Ok(vec![B::from_f64(1.0); *dim]),
            Self::Diagonal(masses) => Ok(masses.iter().map(|m| B::div(&B::from_f64(1.0), m)).collect()),
            Self::Full(_) => {
                // For full matrix, would need matrix inversion
                // TODO: Implement full mass matrix inversion when needed
                Err(MassMatrixError::NotPositiveDefinite)
            }
        }
    }

    /// Apply mass matrix to vector: result = M * vector
    ///
    /// # Errors
    ///
    /// Returns [`MassMatrixError::DimensionMismatch`] if vector dimension doesn't match matrix dimension.
    /// Returns [`MassMatrixError::NotPositiveDefinite`] if called on a full mass matrix, which is not yet implemented.
    pub fn apply(&self, vector: &[B::Scalar]) -> Result<Vec<B::Scalar>, MassMatrixError> {
        match self {
            Self::Identity(dim) => {
                if vector.len() != *dim {
                    return Err(MassMatrixError::DimensionMismatch {
                        expected: *dim,
                        actual: vector.len(),
                    });
                }
                Ok(vector.to_vec())
            }
            Self::Diagonal(masses) => {
                if masses.len() != vector.len() {
                    return Err(MassMatrixError::DimensionMismatch {
                        expected: masses.len(),
                        actual: vector.len(),
                    });
                }
                Ok(masses.iter().zip(vector.iter()).map(|(m, v)| B::mul(m, v)).collect())
            }
            Self::Full(_) => {
                // TODO: Implement full mass matrix operations when needed
                Err(MassMatrixError::NotPositiveDefinite)
            }
        }
    }

    /// Apply inverse mass matrix to vector: result = M⁻¹ * vector
    ///
    /// # Errors
    ///
    /// Returns [`MassMatrixError::DimensionMismatch`] if vector dimension doesn't match matrix dimension.
    /// Returns [`MassMatrixError::NotPositiveDefinite`] if called on a full mass matrix, which is not yet implemented.
    pub fn apply_inverse(&self, vector: &[B::Scalar]) -> Result<Vec<B::Scalar>, MassMatrixError> {
        let inv_masses = self.inverse_diagonal()?;

        if inv_masses.len() != vector.len() {
            return Err(MassMatrixError::DimensionMismatch {
                expected: inv_masses.len(),
                actual: vector.len(),
            });
        }

        Ok(inv_masses
            .iter()
            .zip(vector.iter())
            .map(|(m_inv, v)| B::mul(m_inv, v))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::{BurnBackend, ComputationBackend};
    use approx::assert_relative_eq;

    #[cfg(feature = "burn-backend")]
    use burn_autodiff::Autodiff;
    #[cfg(feature = "burn-backend")]
    use burn_ndarray::NdArray;

    #[cfg(feature = "burn-backend")]
    type TestBackend = BurnBackend<Autodiff<NdArray>>;

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_identity_mass_matrix() {
        let mass: MassMatrix<TestBackend> = MassMatrix::identity(3);

        assert_eq!(mass.dimensionality(), 3);

        let inv = mass.inverse_diagonal().unwrap();
        assert_eq!(inv.len(), 3);
        for i in &inv {
            assert_relative_eq!(TestBackend::to_f64(i), 1.0, epsilon = 1e-10);
        }
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_diagonal_mass_matrix() {
        let masses = vec![2.0, 4.0, 0.5];
        let mass: MassMatrix<TestBackend> = MassMatrix::diagonal(masses).unwrap();

        assert_eq!(mass.dimensionality(), 3);

        let inv = mass.inverse_diagonal().unwrap();
        assert_eq!(inv.len(), 3);
        let expected = [0.5, 0.25, 2.0];
        for (actual, &expected_val) in inv.iter().zip(expected.iter()) {
            assert_relative_eq!(TestBackend::to_f64(actual), expected_val, epsilon = 1e-10);
        }
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_invalid_mass_matrix() {
        // Negative mass
        let result = MassMatrix::<TestBackend>::diagonal(vec![1.0, -2.0]);
        assert!(result.is_err());

        // Zero mass
        let result = MassMatrix::<TestBackend>::diagonal(vec![1.0, 0.0]);
        assert!(result.is_err());

        // NaN mass
        let result = MassMatrix::<TestBackend>::diagonal(vec![1.0, f64::NAN]);
        assert!(result.is_err());

        // Infinite mass
        let result = MassMatrix::<TestBackend>::diagonal(vec![1.0, f64::INFINITY]);
        assert!(result.is_err());
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_apply_mass_matrix() {
        let mass: MassMatrix<TestBackend> = MassMatrix::diagonal(vec![2.0, 0.5]).unwrap();
        let vector = vec![TestBackend::from_f64(3.0), TestBackend::from_f64(4.0)];

        let result = mass.apply(&vector).unwrap();
        assert_eq!(result.len(), 2);
        let expected = [6.0, 2.0];
        for (actual, &expected_val) in result.iter().zip(expected.iter()) {
            assert_relative_eq!(TestBackend::to_f64(actual), expected_val, epsilon = 1e-10);
        }
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_apply_inverse_mass_matrix() {
        let mass: MassMatrix<TestBackend> = MassMatrix::diagonal(vec![2.0, 0.5]).unwrap();
        let vector = vec![TestBackend::from_f64(6.0), TestBackend::from_f64(2.0)];

        let result = mass.apply_inverse(&vector).unwrap();
        assert_eq!(result.len(), 2);
        let expected = [3.0, 4.0];
        for (actual, &expected_val) in result.iter().zip(expected.iter()) {
            assert_relative_eq!(TestBackend::to_f64(actual), expected_val, epsilon = 1e-10);
        }
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_identity_apply() {
        let mass: MassMatrix<TestBackend> = MassMatrix::identity(2);
        let vector = vec![TestBackend::from_f64(3.0), TestBackend::from_f64(4.0)];

        let result = mass.apply(&vector).unwrap();
        assert_eq!(result.len(), 2);
        let expected = [3.0, 4.0];
        for (actual, &expected_val) in result.iter().zip(expected.iter()) {
            assert_relative_eq!(TestBackend::to_f64(actual), expected_val, epsilon = 1e-10);
        }

        let result_inv = mass.apply_inverse(&vector).unwrap();
        assert_eq!(result_inv.len(), 2);
        for (actual, &expected_val) in result_inv.iter().zip(expected.iter()) {
            assert_relative_eq!(TestBackend::to_f64(actual), expected_val, epsilon = 1e-10);
        }
    }
}
