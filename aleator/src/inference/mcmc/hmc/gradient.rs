use crate::context::ContextError;
use aleator_core::backend::burn::GradientBackend;
use thiserror::Error;

/// Errors that can occur during gradient computation
#[derive(Debug, Error)]
pub enum GradientError {
    /// Error from probabilistic context evaluation
    #[error("Context error: {0}")]
    Context(#[from] ContextError),

    /// Gradient computation failed
    #[error("Gradient computation failed: {details}")]
    ComputationFailed {
        /// Details about the computation failure
        details: String,
    },

    /// Parameter dimension mismatch
    #[error("Parameter dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected dimension
        expected: usize,
        /// Actual dimension
        actual: usize,
    },

    /// Gradient contains NaN or infinite values
    #[error("Gradient contains NaN or infinite values")]
    InvalidGradient,
}

/// Gradient computation for probabilistic programs
pub trait GradientComputer<B: GradientBackend>: Send + Sync {
    /// Compute log probability and gradient at given parameters
    ///
    /// # Errors
    ///
    /// Returns [`GradientError`] if gradient computation fails due to:
    /// - Invalid parameter dimensions
    /// - Numerical instability (NaN/infinite values)
    /// - Context evaluation errors
    fn compute_log_prob_and_gradient(
        &self,
        parameters: &[B::Scalar],
    ) -> Result<(B::Scalar, Vec<B::Scalar>), GradientError>;

    /// Compute only gradient (when log probability is not needed)
    ///
    /// # Errors
    ///
    /// Returns [`GradientError`] if gradient computation fails due to:
    /// - Invalid parameter dimensions
    /// - Numerical instability (NaN/infinite values)
    /// - Context evaluation errors
    fn compute_gradient(&self, parameters: &[B::Scalar]) -> Result<Vec<B::Scalar>, GradientError> {
        let (_, gradient) = self.compute_log_prob_and_gradient(parameters)?;
        Ok(gradient)
    }

    /// Get parameter dimension
    fn parameter_dimension(&self) -> usize;
}

// TODO: Implement BurnGradientComputer once we figure out the proper integration
// between Aleator's Context/Scalar system and Burn's autodiff capabilities.
// For now, tests will use MockGradientComputer.

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    // Mock gradient computer for testing
    pub struct MockGradientComputer<B: GradientBackend, F> {
        compute_fn: F,
        dim: usize,
        _phantom: std::marker::PhantomData<B>,
    }

    impl<B: GradientBackend, F> MockGradientComputer<B, F> {
        pub fn new(compute_fn: F, dim: usize) -> Self {
            Self {
                compute_fn,
                dim,
                _phantom: std::marker::PhantomData,
            }
        }
    }

    impl<B: GradientBackend, F> GradientComputer<B> for MockGradientComputer<B, F>
    where
        F: Fn(&[B::Scalar]) -> Result<(B::Scalar, Vec<B::Scalar>), GradientError> + Send + Sync,
    {
        fn compute_log_prob_and_gradient(
            &self,
            parameters: &[B::Scalar],
        ) -> Result<(B::Scalar, Vec<B::Scalar>), GradientError> {
            (self.compute_fn)(parameters)
        }

        fn parameter_dimension(&self) -> usize {
            self.dim
        }
    }

    #[cfg(feature = "burn-backend")]
    mod burn_tests {
        use super::*;
        use aleator_core::backend::{BurnBackend, ComputationBackend};
        use approx::assert_relative_eq;
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;

        type TestBackend = BurnBackend<Autodiff<NdArray>>;

        #[test]
        fn test_mock_gradient_computer() {
            // Simple quadratic potential: U(θ) = θ²/2, ∇U(θ) = θ
            let gradient_computer = MockGradientComputer::<TestBackend, _>::new(
                |params: &[<TestBackend as ComputationBackend>::Scalar]| {
                    let theta = params.first().expect("Expected at least one parameter");
                    let half = TestBackend::from_f64(0.5);
                    let log_prob = TestBackend::neg(&TestBackend::mul(&TestBackend::mul(theta, theta), &half));
                    let gradient = vec![theta.clone()];
                    Ok((log_prob, gradient))
                },
                1,
            );

            let params = vec![TestBackend::from_f64(3.0)];
            let (log_prob, gradient) = gradient_computer.compute_log_prob_and_gradient(&params).unwrap();

            // log_prob = -θ²/2 = -9/2 = -4.5
            assert_relative_eq!(TestBackend::to_f64(&log_prob), -4.5, epsilon = 1e-10);

            // gradient = θ = 3.0
            assert_eq!(gradient.len(), 1);
            assert_relative_eq!(
                TestBackend::to_f64(gradient.first().expect("Expected gradient element")),
                3.0,
                epsilon = 1e-10
            );
        }

        #[test]
        fn test_dimension_mismatch() {
            let gradient_computer = MockGradientComputer::<TestBackend, _>::new(
                |_params: &[<TestBackend as ComputationBackend>::Scalar]| -> Result<(_, Vec<_>), GradientError> {
                    Err(GradientError::DimensionMismatch { expected: 2, actual: 1 })
                },
                2,
            );

            let params = vec![TestBackend::from_f64(1.0)];
            let result = gradient_computer.compute_log_prob_and_gradient(&params);

            // MockGradientComputer will return the error we provided in the closure
            assert!(result.is_err());
            match result {
                Err(GradientError::DimensionMismatch { expected, actual }) => {
                    assert_eq!(expected, 2);
                    assert_eq!(actual, 1);
                }
                _ => unreachable!("Expected DimensionMismatch error"),
            }
        }

        #[test]
        fn test_invalid_gradient() {
            let gradient_computer = MockGradientComputer::<TestBackend, _>::new(
                |_params: &[<TestBackend as ComputationBackend>::Scalar]| {
                    let log_prob = TestBackend::from_f64(0.0);
                    let gradient = vec![TestBackend::from_f64(f64::NAN)];
                    Ok((log_prob, gradient))
                },
                1,
            );

            let params = vec![TestBackend::from_f64(1.0)];
            let result = gradient_computer.compute_log_prob_and_gradient(&params);

            // MockGradientComputer doesn't validate gradients, it just returns them
            assert!(result.is_ok());
            let (_, gradient) = result.unwrap();
            assert!(!TestBackend::is_finite(
                gradient.first().expect("Expected gradient element")
            ));
        }
    }
}
