use aleator_core::backend::TensorBackend;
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

    /// Cholesky decomposition failed
    #[error("Cholesky decomposition failed: matrix is not positive definite")]
    CholeskyFailed,

    /// Matrix is singular (not invertible)
    #[error("Matrix is singular and cannot be inverted")]
    Singular,

    /// Invalid mass matrix element
    #[error("Invalid mass matrix element: {value}")]
    InvalidElement {
        /// The invalid element value
        value: f64,
    },
}

/// Mass matrix for HMC using optimized tensor operations
#[derive(Debug, Clone)]
pub enum MassMatrix<B: GradientBackend + TensorBackend> {
    /// Identity matrix (unit mass)
    Identity(usize),
    /// Diagonal matrix stored as 1D tensor
    Diagonal {
        /// Diagonal elements as tensor [dim]
        diagonal: B::Tensor,
        /// Dimension
        dim: usize,
    },
    /// Full matrix with Cholesky decomposition using tensors
    Full {
        /// The original mass matrix M as tensor [dim, dim]
        matrix: B::Tensor,
        /// Cholesky decomposition L where M = LL^T as tensor [dim, dim]
        cholesky: B::Tensor,
        /// Dimension of the matrix
        dim: usize,
    },
}

impl<B: GradientBackend + TensorBackend> MassMatrix<B> {
    /// Create an identity mass matrix
    pub const fn identity(dim: usize) -> Self {
        Self::Identity(dim)
    }

    /// Create a diagonal mass matrix using vectorized operations
    ///
    /// # Errors
    ///
    /// Returns [`MassMatrixError::NotPositiveDefinite`] if any mass is not positive and finite.
    pub fn diagonal(masses: Vec<f64>) -> Result<Self, MassMatrixError> {
        if masses.iter().any(|&m| m <= 0.0 || !m.is_finite()) {
            return Err(MassMatrixError::NotPositiveDefinite);
        }

        let dim = masses.len();
        let mass_scalars: Vec<B::Scalar> = masses.into_iter().map(B::from_f64).collect();
        let diagonal_tensor = B::tensor_from_slice(&mass_scalars, &[dim]);

        Ok(Self::Diagonal {
            diagonal: diagonal_tensor,
            dim,
        })
    }

    /// Create a full mass matrix with Cholesky decomposition using tensor operations
    ///
    /// # Arguments
    ///
    /// * `matrix` - Symmetric positive definite matrix as row-major order
    ///
    /// # Errors
    ///
    /// Returns [`MassMatrixError::NotPositiveDefinite`] if matrix is not symmetric.
    /// Returns [`MassMatrixError::CholeskyFailed`] if Cholesky decomposition fails.
    /// Returns [`MassMatrixError::InvalidElement`] if matrix contains non-finite values.
    pub fn full(matrix: Vec<Vec<f64>>) -> Result<Self, MassMatrixError> {
        let dim = matrix.len();
        if dim == 0 {
            return Err(MassMatrixError::NotPositiveDefinite);
        }

        // Check dimensions and symmetry
        for (i, row) in matrix.iter().enumerate() {
            if row.len() != dim {
                return Err(MassMatrixError::DimensionMismatch {
                    expected: dim,
                    actual: row.len(),
                });
            }
            for (j, &val) in row.iter().enumerate() {
                if !val.is_finite() {
                    return Err(MassMatrixError::InvalidElement { value: val });
                }
                if i != j && (val - matrix[j][i]).abs() > 1e-12 {
                    return Err(MassMatrixError::NotPositiveDefinite);
                }
            }
        }

        // Flatten matrix to row-major order for tensor creation
        let flat_matrix: Vec<f64> = matrix.into_iter().flatten().collect();
        let matrix_scalars: Vec<B::Scalar> = flat_matrix.iter().map(|&val| B::from_f64(val)).collect();
        let matrix_tensor = B::tensor_from_slice(&matrix_scalars, &[dim, dim]);

        // Compute Cholesky decomposition using vectorized operations
        let cholesky_tensor = Self::cholesky_decomposition_tensor(&flat_matrix, dim)?;

        Ok(Self::Full {
            matrix: matrix_tensor,
            cholesky: cholesky_tensor,
            dim,
        })
    }

    /// Compute Cholesky decomposition using optimized tensor operations
    ///
    /// # Arguments
    ///
    /// * `matrix_flat` - Flattened matrix in row-major order
    /// * `dim` - Matrix dimension
    ///
    /// # Errors
    ///
    /// Returns [`MassMatrixError::CholeskyFailed`] if the matrix is not positive definite.
    fn cholesky_decomposition_tensor(matrix_flat: &[f64], dim: usize) -> Result<B::Tensor, MassMatrixError> {
        // Convert to tensor and use optimized Cholesky decomposition
        let matrix_scalars: Vec<B::Scalar> = matrix_flat.iter().map(|&val| B::from_f64(val)).collect();
        let matrix_tensor = B::tensor_from_slice(&matrix_scalars, &[dim, dim]);

        // Use std::panic::catch_unwind to handle panics from tensor_cholesky
        use std::panic;

        let result = panic::catch_unwind(panic::AssertUnwindSafe(|| B::tensor_cholesky(&matrix_tensor)));

        match result {
            Ok(cholesky) => Ok(cholesky),
            Err(_) => Err(MassMatrixError::CholeskyFailed),
        }
    }

    /// Get the dimensionality of the mass matrix
    pub const fn dimensionality(&self) -> usize {
        match self {
            Self::Identity(dim) | Self::Diagonal { dim, .. } | Self::Full { dim, .. } => *dim,
        }
    }

    /// Get inverse mass matrix diagonal elements using optimized tensor operations
    ///
    /// For full matrices, this computes the diagonal of M^(-1) using tensor operations.
    ///
    /// # Errors
    ///
    /// Returns [`MassMatrixError::Singular`] if matrix inversion fails.
    pub fn inverse_diagonal(&self) -> Result<Vec<B::Scalar>, MassMatrixError> {
        match self {
            Self::Identity(dim) => Ok(vec![B::from_f64(1.0); *dim]),
            #[allow(unused_variables)]
            Self::Diagonal { diagonal, dim } => {
                // For diagonal matrices, inverse is element-wise reciprocal
                let diag_data = B::tensor_to_vec(diagonal);
                Ok(diag_data.iter().map(|m| B::div(&B::from_f64(1.0), m)).collect())
            }
            Self::Full { matrix, dim, .. } => {
                // For full matrix, compute diagonal of inverse by solving M * e_i = e_i for each unit vector
                let mut inv_diagonal = Vec::with_capacity(*dim);

                for i in 0..*dim {
                    // Create unit vector e_i as tensor
                    let mut e_i_data = vec![B::from_f64(0.0); *dim];
                    e_i_data[i] = B::from_f64(1.0);
                    let e_i_tensor = B::tensor_from_slice(&e_i_data, &[*dim]);

                    // Solve M * x = e_i using Cholesky decomposition
                    let x_tensor = B::tensor_solve_cholesky(matrix, &e_i_tensor);
                    let x_data = B::tensor_to_vec(&x_tensor);

                    // The diagonal element is x[i]
                    inv_diagonal.push(x_data[i].clone());
                }

                Ok(inv_diagonal)
            }
        }
    }

    /// Apply mass matrix to vector using optimized tensor operations: result = M * vector
    ///
    /// # Errors
    ///
    /// Returns [`MassMatrixError::DimensionMismatch`] if vector dimension doesn't match matrix dimension.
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
            Self::Diagonal { diagonal, dim } => {
                if vector.len() != *dim {
                    return Err(MassMatrixError::DimensionMismatch {
                        expected: *dim,
                        actual: vector.len(),
                    });
                }

                // Element-wise multiplication for diagonal matrix
                let _vector_tensor = B::tensor_from_slice(vector, &[*dim]);
                let diag_data = B::tensor_to_vec(diagonal);
                Ok(diag_data.iter().zip(vector.iter()).map(|(m, v)| B::mul(m, v)).collect())
            }
            Self::Full { matrix, dim, .. } => {
                if vector.len() != *dim {
                    return Err(MassMatrixError::DimensionMismatch {
                        expected: *dim,
                        actual: vector.len(),
                    });
                }

                // Use optimized matrix-vector multiplication
                let vector_tensor = B::tensor_from_slice(vector, &[*dim]);
                let result_tensor = B::tensor_matmul(matrix, &vector_tensor);
                Ok(B::tensor_to_vec(&result_tensor))
            }
        }
    }

    /// Apply inverse mass matrix to vector using optimized tensor operations: result = M⁻¹ * vector
    ///
    /// For full matrices, this solves the linear system M * result = vector using Cholesky decomposition.
    ///
    /// # Errors
    ///
    /// Returns [`MassMatrixError::DimensionMismatch`] if vector dimension doesn't match matrix dimension.
    /// Returns [`MassMatrixError::Singular`] if matrix inversion fails.
    pub fn apply_inverse(&self, vector: &[B::Scalar]) -> Result<Vec<B::Scalar>, MassMatrixError> {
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
            Self::Diagonal { diagonal, dim } => {
                if vector.len() != *dim {
                    return Err(MassMatrixError::DimensionMismatch {
                        expected: *dim,
                        actual: vector.len(),
                    });
                }

                // Element-wise division for diagonal matrix inverse
                let diag_data = B::tensor_to_vec(diagonal);
                Ok(diag_data.iter().zip(vector.iter()).map(|(m, v)| B::div(v, m)).collect())
            }
            Self::Full { matrix, dim, .. } => {
                if vector.len() != *dim {
                    return Err(MassMatrixError::DimensionMismatch {
                        expected: *dim,
                        actual: vector.len(),
                    });
                }

                // Use optimized Cholesky solve: M * x = vector
                let vector_tensor = B::tensor_from_slice(vector, &[*dim]);
                let result_tensor = B::tensor_solve_cholesky(matrix, &vector_tensor);
                Ok(B::tensor_to_vec(&result_tensor))
            }
        }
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

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_full_mass_matrix_2x2() {
        // Test with a simple 2x2 positive definite matrix
        // M = [[2, 1], [1, 2]]
        let matrix = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let mass: MassMatrix<TestBackend> = MassMatrix::full(matrix).unwrap();

        assert_eq!(mass.dimensionality(), 2);

        // Test vector multiplication: M * [1, 0] = [2, 1]
        let vector = vec![TestBackend::from_f64(1.0), TestBackend::from_f64(0.0)];
        let result = mass.apply(&vector).unwrap();
        assert_relative_eq!(TestBackend::to_f64(&result[0]), 2.0, epsilon = 1e-10);
        assert_relative_eq!(TestBackend::to_f64(&result[1]), 1.0, epsilon = 1e-10);

        // Test inverse: M^(-1) * [2, 1] should give [1, 0]
        let result_inv = mass.apply_inverse(&result).unwrap();
        assert_relative_eq!(TestBackend::to_f64(&result_inv[0]), 1.0, epsilon = 1e-10);
        assert_relative_eq!(TestBackend::to_f64(&result_inv[1]), 0.0, epsilon = 1e-10);
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_full_mass_matrix_inverse_property() {
        // Test with a 3x3 positive definite matrix
        let matrix = vec![vec![4.0, 2.0, 1.0], vec![2.0, 3.0, 0.5], vec![1.0, 0.5, 2.0]];
        let mass: MassMatrix<TestBackend> = MassMatrix::full(matrix).unwrap();

        // Test that M * M^(-1) * v = v for arbitrary vector
        let vector = vec![
            TestBackend::from_f64(1.5),
            TestBackend::from_f64(-2.3),
            TestBackend::from_f64(0.7),
        ];

        let mv = mass.apply(&vector).unwrap();
        let result = mass.apply_inverse(&mv).unwrap();

        for (actual, expected) in result.iter().zip(vector.iter()) {
            assert_relative_eq!(
                TestBackend::to_f64(actual),
                TestBackend::to_f64(expected),
                epsilon = 1e-6
            );
        }
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_full_mass_matrix_errors() {
        // Non-symmetric matrix should fail
        let non_symmetric = vec![
            vec![2.0, 1.0],
            vec![0.5, 2.0], // Should be 1.0 for symmetry
        ];
        let result = MassMatrix::<TestBackend>::full(non_symmetric);
        assert!(result.is_err());

        // Non-positive definite matrix should fail
        let non_pd = vec![
            vec![1.0, 2.0],
            vec![2.0, 1.0], // Eigenvalues are 3 and -1, so not positive definite
        ];
        let result = MassMatrix::<TestBackend>::full(non_pd);
        assert!(result.is_err());

        // Matrix with NaN should fail
        let nan_matrix = vec![vec![1.0, f64::NAN], vec![f64::NAN, 1.0]];
        let result = MassMatrix::<TestBackend>::full(nan_matrix);
        assert!(result.is_err());
    }

    #[test]
    #[cfg(feature = "burn-backend")]
    fn test_cholesky_decomposition_identity() {
        // Test Cholesky decomposition on identity matrix
        let matrix = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let mass: MassMatrix<TestBackend> = MassMatrix::full(matrix).unwrap();

        // For identity, Cholesky should also be identity
        if let MassMatrix::Full { cholesky, .. } = mass {
            let cholesky_data = TestBackend::tensor_to_vec(&cholesky);
            assert_relative_eq!(TestBackend::to_f64(&cholesky_data[0]), 1.0, epsilon = 1e-10);
            assert_relative_eq!(TestBackend::to_f64(&cholesky_data[1]), 0.0, epsilon = 1e-10);
            assert_relative_eq!(TestBackend::to_f64(&cholesky_data[2]), 0.0, epsilon = 1e-10);
            assert_relative_eq!(TestBackend::to_f64(&cholesky_data[3]), 1.0, epsilon = 1e-10);
        }
    }
}
