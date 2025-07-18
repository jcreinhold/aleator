#![allow(clippy::indexing_slicing)]
#![allow(clippy::uninlined_format_args)]
#![allow(clippy::missing_const_for_fn)]
//! Finite difference gradient computation using parameter injection
//!
//! This computes gradients using finite difference approximations.
//! It leverages our parameter injection mechanism to evaluate programs
//! at different parameter values.

use crate::inference::mcmc::hmc::gradient_trait::{GradientComputer, GradientError};
use crate::inference::mcmc::hmc::simple_program_evaluator::SimpleProgramEvaluator;
use aleator_core::backend::{ComputationBackend, SimpleBackend};

/// Gradient computer using finite differences
#[derive(Debug, Clone)]
pub struct FiniteDifferenceGradient<P>
where
    P: crate::inference::Program<SimpleBackend> + Clone + Send + Sync,
{
    evaluator: SimpleProgramEvaluator<P, SimpleBackend>,
    epsilon: f64,
}

impl<P> FiniteDifferenceGradient<P>
where
    P: crate::inference::Program<SimpleBackend> + Clone + Send + Sync,
{
    /// Create with default epsilon
    pub const fn new(evaluator: SimpleProgramEvaluator<P, SimpleBackend>) -> Self {
        Self {
            evaluator,
            epsilon: 1e-8,
        }
    }

    /// Create with custom epsilon
    pub const fn with_epsilon(evaluator: SimpleProgramEvaluator<P, SimpleBackend>, epsilon: f64) -> Self {
        Self { evaluator, epsilon }
    }
}

impl<P> GradientComputer<SimpleBackend> for FiniteDifferenceGradient<P>
where
    P: crate::inference::Program<SimpleBackend> + Clone + Send + Sync,
{
    fn compute_log_prob_and_gradient(&self, parameters: &[f64]) -> Result<(f64, Vec<f64>), GradientError> {
        // Validate dimension
        if parameters.len() != self.evaluator.num_parameters() {
            return Err(GradientError::DimensionMismatch {
                expected: self.evaluator.num_parameters(),
                actual: parameters.len(),
            });
        }

        // Convert to backend scalar for the evaluator
        let scalar_params: Vec<<SimpleBackend as ComputationBackend>::Scalar> = parameters
            .iter()
            .map(|&p| <SimpleBackend as ComputationBackend>::from_f64(p))
            .collect();

        // Compute log probability
        let log_prob_scalar = self
            .evaluator
            .log_prob(&scalar_params)
            .map_err(|e| GradientError::ComputationFailed { details: e.to_string() })?;

        let log_prob = <SimpleBackend as ComputationBackend>::to_f64(&log_prob_scalar);

        // Compute gradients using finite differences
        let mut gradients = Vec::with_capacity(parameters.len());

        for i in 0..parameters.len() {
            // Forward difference
            let mut params_plus = scalar_params.clone();
            params_plus[i] = <SimpleBackend as ComputationBackend>::from_f64(
                <SimpleBackend as ComputationBackend>::to_f64(&params_plus[i]) + self.epsilon,
            );

            let f_plus = self
                .evaluator
                .log_prob(&params_plus)
                .map_err(|e| GradientError::ComputationFailed { details: e.to_string() })?;

            let grad_i = (<SimpleBackend as ComputationBackend>::to_f64(&f_plus) - log_prob) / self.epsilon;

            // Check for invalid gradient
            if !grad_i.is_finite() {
                return Err(GradientError::InvalidGradient);
            }

            gradients.push(grad_i);
        }

        Ok((log_prob, gradients))
    }

    fn parameter_dimension(&self) -> usize {
        self.evaluator.num_parameters()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Context;
    use crate::normal;

    #[derive(Clone)]
    struct QuadraticProgram;

    impl crate::inference::Program<SimpleBackend> for QuadraticProgram {
        type Output = <SimpleBackend as ComputationBackend>::Scalar;

        fn call(&self, context: &mut Context<SimpleBackend>) -> Result<Self::Output, crate::context::ContextError> {
            // Simple quadratic: Normal(0, 1) gives log prob = -0.5 * x^2 - const
            let x = context.sample("x", &normal(0.0, 1.0))?;
            Ok(x)
        }
    }

    #[test]
    fn test_foundational_gradient() {
        let program = QuadraticProgram;
        let evaluator = SimpleProgramEvaluator::new(program).unwrap();
        let grad_computer = FiniteDifferenceGradient::new(evaluator);

        // Test at x = 1.0
        let params = vec![1.0];
        let (log_prob, gradient) = grad_computer.compute_log_prob_and_gradient(&params).unwrap();

        // For Normal(0,1): log_prob(x) = -0.5 * x^2 - 0.5 * log(2π)
        let expected_log_prob = (-0.5_f64 * 1.0).mul_add(1.0, -(0.5 * (2.0 * std::f64::consts::PI).ln()));
        assert!((log_prob - expected_log_prob).abs() < 1e-10);

        // Gradient should be -x = -1.0
        assert!((gradient[0] - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_multidimensional() {
        #[derive(Clone)]
        struct MultiProgram;

        impl crate::inference::Program<SimpleBackend> for MultiProgram {
            type Output = <SimpleBackend as ComputationBackend>::Scalar;

            fn call(&self, context: &mut Context<SimpleBackend>) -> Result<Self::Output, crate::context::ContextError> {
                let x = context.sample("x", &normal(0.0, 1.0))?;
                let y = context.sample("y", &normal(<SimpleBackend as ComputationBackend>::to_f64(&x), 1.0))?;
                Ok(y)
            }
        }

        let program = MultiProgram;
        let evaluator = SimpleProgramEvaluator::new(program).unwrap();
        let grad_computer = FiniteDifferenceGradient::new(evaluator);

        // Test at x = 0.5, y = 1.0
        let params = vec![0.5, 1.0];
        let (log_prob, gradient) = grad_computer.compute_log_prob_and_gradient(&params).unwrap();

        // Check that we get reasonable values
        assert!(log_prob.is_finite());
        assert_eq!(gradient.len(), 2);
        assert!(gradient[0].is_finite());
        assert!(gradient[1].is_finite());

        // Gradient wrt x should be: -x + (y - x) = y - 2x = 1.0 - 1.0 = 0.0
        assert!(gradient[0].abs() < 1e-6);

        // Gradient wrt y should be: -(y - x) = -(1.0 - 0.5) = -0.5
        assert!((gradient[1] - (-0.5)).abs() < 1e-6);
    }
}
