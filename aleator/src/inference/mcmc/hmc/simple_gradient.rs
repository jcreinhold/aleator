#![allow(clippy::indexing_slicing)]
#![allow(clippy::uninlined_format_args)]
#![allow(clippy::missing_const_for_fn)]
//! Simple gradient computer for testing without Burn backend
//!
//! This module provides a finite difference gradient computer that works
//! with the SimpleBackend for testing HMC infrastructure.

use crate::inference::mcmc::hmc::gradient_trait::{GradientComputer, GradientError};
use crate::inference::mcmc::hmc::{EvaluatorError, ProgramEvaluator};
use aleator_core::backend::{ComputationBackend, SimpleBackend};

/// Simple gradient computer using finite differences
pub struct SimpleGradientComputer<P>
where
    P: crate::inference::Program<SimpleBackend> + Clone + Send + Sync,
{
    evaluator: ProgramEvaluator<P, SimpleBackend>,
    epsilon: f64,
}

impl<P> SimpleGradientComputer<P>
where
    P: crate::inference::Program<SimpleBackend> + Clone + Send + Sync,
{
    /// Create with default epsilon
    pub const fn new(evaluator: ProgramEvaluator<P, SimpleBackend>) -> Self {
        Self {
            evaluator,
            epsilon: 1e-8,
        }
    }

    /// Create with custom epsilon
    pub const fn with_epsilon(evaluator: ProgramEvaluator<P, SimpleBackend>, epsilon: f64) -> Self {
        Self { evaluator, epsilon }
    }
}

impl<P> GradientComputer<SimpleBackend> for SimpleGradientComputer<P>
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

        // Convert to backend scalar type
        let scalar_params: Vec<<SimpleBackend as ComputationBackend>::Scalar> = parameters
            .iter()
            .map(|&p| <SimpleBackend as ComputationBackend>::from_f64(p))
            .collect();

        // Compute log probability
        let log_prob_value = self.evaluator.log_prob(&scalar_params).map_err(|e| {
            use crate::context::ContextError;
            let ctx_err = match e {
                EvaluatorError::ProgramError(s) => ContextError::Distribution(s),
                EvaluatorError::DimensionMismatch { .. } => ContextError::InvalidState(e.to_string()),
                EvaluatorError::ParameterNotFound(s) => ContextError::InvalidState(format!("Parameter not found: {s}")),
                EvaluatorError::InvalidTrace(s) => ContextError::InvalidState(s),
            };
            GradientError::Context(ctx_err)
        })?;

        let f64_log_prob = <SimpleBackend as ComputationBackend>::to_f64(&log_prob_value);

        // Compute gradients using finite differences
        let mut gradients = Vec::with_capacity(parameters.len());

        for i in 0..parameters.len() {
            // Forward difference
            let mut params_plus = scalar_params.clone();
            params_plus[i] = <SimpleBackend as ComputationBackend>::from_f64(
                <SimpleBackend as ComputationBackend>::to_f64(&params_plus[i]) + self.epsilon,
            );

            let f_plus = self.evaluator.log_prob(&params_plus).map_err(|e| {
                use crate::context::ContextError;
                let ctx_err = match e {
                    EvaluatorError::ProgramError(s) => ContextError::Distribution(s),
                    EvaluatorError::DimensionMismatch { .. } => ContextError::InvalidState(e.to_string()),
                    EvaluatorError::ParameterNotFound(s) => {
                        ContextError::InvalidState(format!("Parameter not found: {s}"))
                    }
                    EvaluatorError::InvalidTrace(s) => ContextError::InvalidState(s),
                };
                GradientError::Context(ctx_err)
            })?;

            let grad_i = (<SimpleBackend as ComputationBackend>::to_f64(&f_plus) - f64_log_prob) / self.epsilon;

            // Check for invalid gradient
            if !grad_i.is_finite() {
                return Err(GradientError::InvalidGradient);
            }

            gradients.push(grad_i);
        }

        Ok((f64_log_prob, gradients))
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
    use aleator_core::backend::SimpleBackend;

    #[derive(Clone)]
    struct QuadraticProgram;

    impl crate::inference::Program<SimpleBackend> for QuadraticProgram {
        type Output = <SimpleBackend as aleator_core::backend::ComputationBackend>::Scalar;

        fn call(&self, context: &mut Context<SimpleBackend>) -> Result<Self::Output, crate::context::ContextError> {
            // Simple quadratic: -0.5 * x^2 (like Normal(0, 1) log prob)
            let x = context.sample("x", &normal(0.0, 1.0))?;
            Ok(x)
        }
    }

    #[test]
    fn test_simple_gradient_computer() {
        let program = QuadraticProgram;
        let evaluator = ProgramEvaluator::new(program).unwrap();

        let grad_computer = SimpleGradientComputer::new(evaluator);

        // Test at x = 1.0
        let params = vec![1.0];
        let (_log_prob, gradient) = grad_computer.compute_log_prob_and_gradient(&params).unwrap();

        // The log probability includes the actual Normal log prob calculation
        // For Normal(0,1): log_prob(x) = -0.5 * x^2 - 0.5 * log(2π)

        // Gradient should be -x = -1.0 for Normal(0,1)
        assert!((gradient[0] - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_dimension_mismatch() {
        let program = QuadraticProgram;
        let evaluator = ProgramEvaluator::new(program).unwrap();

        let grad_computer = SimpleGradientComputer::new(evaluator);

        // Wrong number of parameters
        let params = vec![1.0, 2.0];
        let result = grad_computer.compute_log_prob_and_gradient(&params);

        assert!(matches!(result, Err(GradientError::DimensionMismatch { .. })));
    }
}
