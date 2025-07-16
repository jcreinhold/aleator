use aleator_core::backend::burn::GradientBackend;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MassMatrixError {
    #[error("Mass matrix dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    #[error("Mass matrix not positive definite")]
    NotPositiveDefinite,

    #[error("Invalid mass matrix element: {value}")]
    InvalidElement { value: f64 },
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
    pub fn identity(dim: usize) -> Self {
        MassMatrix::Identity(dim)
    }

    pub fn diagonal(masses: Vec<f64>) -> Result<Self, MassMatrixError> {
        if masses.iter().any(|&m| m <= 0.0 || !m.is_finite()) {
            return Err(MassMatrixError::NotPositiveDefinite);
        }

        let mass_scalars: Vec<B::Scalar> = masses.into_iter().map(B::from_f64).collect();

        Ok(MassMatrix::Diagonal(mass_scalars))
    }

    pub fn dimensionality(&self) -> usize {
        match self {
            MassMatrix::Identity(dim) => *dim,
            MassMatrix::Diagonal(masses) => masses.len(),
            MassMatrix::Full(matrix) => matrix.len(),
        }
    }

    /// Get inverse mass matrix as vector (for diagonal case)
    pub fn inverse_diagonal(&self) -> Vec<B::Scalar> {
        match self {
            MassMatrix::Identity(dim) => {
                vec![B::from_f64(1.0); *dim]
            }
            MassMatrix::Diagonal(masses) => masses.iter().map(|m| B::div(&B::from_f64(1.0), m)).collect(),
            MassMatrix::Full(_) => {
                // For full matrix, would need matrix inversion
                todo!("Full mass matrix not yet implemented")
            }
        }
    }

    /// Apply mass matrix to vector: result = M * vector
    pub fn apply(&self, vector: &[B::Scalar]) -> Vec<B::Scalar> {
        match self {
            MassMatrix::Identity(_) => vector.to_vec(),
            MassMatrix::Diagonal(masses) => {
                assert_eq!(masses.len(), vector.len());
                masses.iter().zip(vector.iter()).map(|(m, v)| B::mul(m, v)).collect()
            }
            MassMatrix::Full(_) => {
                todo!("Full mass matrix not yet implemented")
            }
        }
    }

    /// Apply inverse mass matrix to vector: result = M⁻¹ * vector
    pub fn apply_inverse(&self, vector: &[B::Scalar]) -> Vec<B::Scalar> {
        let inv_masses = self.inverse_diagonal();
        assert_eq!(inv_masses.len(), vector.len());

        inv_masses
            .iter()
            .zip(vector.iter())
            .map(|(m_inv, v)| B::mul(m_inv, v))
            .collect()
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

        let inv = mass.inverse_diagonal();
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

        let inv = mass.inverse_diagonal();
        assert_eq!(inv.len(), 3);
        assert_relative_eq!(TestBackend::to_f64(&inv[0]), 0.5, epsilon = 1e-10);
        assert_relative_eq!(TestBackend::to_f64(&inv[1]), 0.25, epsilon = 1e-10);
        assert_relative_eq!(TestBackend::to_f64(&inv[2]), 2.0, epsilon = 1e-10);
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

        let result = mass.apply(&vector);
        assert_eq!(result.len(), 2);
        assert_relative_eq!(TestBackend::to_f64(&result[0]), 6.0, epsilon = 1e-10);
        assert_relative_eq!(TestBackend::to_f64(&result[1]), 2.0, epsilon = 1e-10);
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_apply_inverse_mass_matrix() {
        let mass: MassMatrix<TestBackend> = MassMatrix::diagonal(vec![2.0, 0.5]).unwrap();
        let vector = vec![TestBackend::from_f64(6.0), TestBackend::from_f64(2.0)];

        let result = mass.apply_inverse(&vector);
        assert_eq!(result.len(), 2);
        assert_relative_eq!(TestBackend::to_f64(&result[0]), 3.0, epsilon = 1e-10);
        assert_relative_eq!(TestBackend::to_f64(&result[1]), 4.0, epsilon = 1e-10);
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_identity_apply() {
        let mass: MassMatrix<TestBackend> = MassMatrix::identity(2);
        let vector = vec![TestBackend::from_f64(3.0), TestBackend::from_f64(4.0)];

        let result = mass.apply(&vector);
        assert_eq!(result.len(), 2);
        assert_relative_eq!(TestBackend::to_f64(&result[0]), 3.0, epsilon = 1e-10);
        assert_relative_eq!(TestBackend::to_f64(&result[1]), 4.0, epsilon = 1e-10);

        let result_inv = mass.apply_inverse(&vector);
        assert_eq!(result_inv.len(), 2);
        assert_relative_eq!(TestBackend::to_f64(&result_inv[0]), 3.0, epsilon = 1e-10);
        assert_relative_eq!(TestBackend::to_f64(&result_inv[1]), 4.0, epsilon = 1e-10);
    }
}
