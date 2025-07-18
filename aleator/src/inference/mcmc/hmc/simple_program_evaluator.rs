//! Simple program evaluator using parameter injection
//!
//! This is the foundational solution for gradient-based inference.
//! Programs are pure functions from parameters to log probabilities.
//! We inject parameters through the Context rather than manipulating traces.

#![allow(clippy::missing_const_for_fn)]

use crate::context::{Context, ParameterStore};
use crate::inference::Program;
use aleator_core::backend::ComputationBackend;
use thiserror::Error;

/// Errors during evaluation
#[derive(Debug, Error)]
pub enum EvaluatorError {
    /// Program execution failed
    #[error("Program execution failed: {0}")]
    ProgramError(String),

    /// Wrong number of parameters
    #[error("Expected {expected} parameters, got {actual}")]
    /// Dimension mismatch error
    DimensionMismatch {
        /// Expected dimension size
        expected: usize,
        /// Actual dimension size
        actual: usize,
    },
}

/// Simple evaluator that uses parameter injection
#[derive(Debug, Clone)]
pub struct SimpleProgramEvaluator<P, B>
where
    P: Program<B> + Clone + Send + Sync,
    B: ComputationBackend + Clone,
{
    program: P,
    parameter_names: Vec<String>,
    _phantom: std::marker::PhantomData<B>,
}

impl<P, B> SimpleProgramEvaluator<P, B>
where
    P: Program<B> + Clone + Send + Sync,
    B: ComputationBackend + Clone,
{
    /// Create evaluator by discovering parameters
    ///
    /// # Errors
    ///
    /// Returns an error if the program execution fails during parameter discovery.
    pub fn new(program: P) -> Result<Self, EvaluatorError> {
        // Run once to discover parameters
        let mut context = Context::<B>::with_seed(12345);
        program
            .call(&mut context)
            .map_err(|e| EvaluatorError::ProgramError(e.to_string()))?;

        let trace = context
            .trace()
            .map_err(|e| EvaluatorError::ProgramError(e.to_string()))?;

        // Extract continuous parameters
        let mut parameter_names = Vec::new();
        for (address, site) in trace.iter_sites() {
            if is_continuous(&site.dist_info.type_name) && !site.is_observed {
                parameter_names.push(address.to_string());
            }
        }
        parameter_names.sort();

        Ok(Self {
            program,
            parameter_names,
            _phantom: std::marker::PhantomData,
        })
    }

    /// Number of parameters
    pub fn num_parameters(&self) -> usize {
        self.parameter_names.len()
    }

    /// Get parameter names
    pub fn parameter_names(&self) -> &[String] {
        &self.parameter_names
    }

    /// Evaluate at given parameters
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The number of parameters doesn't match the expected count
    /// - The program execution fails
    /// - The trace cannot be retrieved
    pub fn log_prob(&self, parameters: &[B::Scalar]) -> Result<B::Scalar, EvaluatorError> {
        if parameters.len() != self.parameter_names.len() {
            return Err(EvaluatorError::DimensionMismatch {
                expected: self.parameter_names.len(),
                actual: parameters.len(),
            });
        }

        // Create parameter store
        let parameter_store = ParameterStore::from_values(&self.parameter_names, parameters);

        // Run with injected parameters
        let mut context = Context::<B>::with_parameters_and_seed(parameter_store, 12345);
        self.program
            .call(&mut context)
            .map_err(|e| EvaluatorError::ProgramError(e.to_string()))?;

        // Get total log probability
        let trace = context
            .trace()
            .map_err(|e| EvaluatorError::ProgramError(e.to_string()))?;

        Ok(trace.total_log_prob())
    }
}

fn is_continuous(dist_type: &str) -> bool {
    matches!(dist_type, "Normal" | "Uniform" | "Beta" | "Gamma" | "Exponential")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normal;
    use aleator_core::backend::{ComputationBackend, SimpleBackend};

    #[derive(Clone)]
    struct TestProgram;

    impl Program<SimpleBackend> for TestProgram {
        type Output = <SimpleBackend as ComputationBackend>::Scalar;

        fn call(&self, ctx: &mut Context<SimpleBackend>) -> Result<Self::Output, crate::context::ContextError> {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            let y = ctx.sample("y", &normal(<SimpleBackend as ComputationBackend>::to_f64(&x), 1.0))?;
            Ok(y)
        }
    }

    #[test]
    fn test_parameter_injection() {
        let evaluator = SimpleProgramEvaluator::new(TestProgram).unwrap();

        assert_eq!(evaluator.num_parameters(), 2);
        assert_eq!(evaluator.parameter_names(), &["x", "y"]);

        // Test evaluation at specific parameters
        let params = vec![
            <SimpleBackend as ComputationBackend>::from_f64(0.5),
            <SimpleBackend as ComputationBackend>::from_f64(1.0),
        ];
        let log_prob = evaluator.log_prob(&params).unwrap();

        // Should be finite
        assert!(<SimpleBackend as ComputationBackend>::to_f64(&log_prob).is_finite());

        // Manually calculate expected log prob:
        // log P(x=0.5 | Normal(0,1)) + log P(y=1.0 | Normal(0.5,1))
        // = -0.5 * 0.5^2 - 0.5 * log(2π) + (-0.5 * 0.5^2 - 0.5 * log(2π))
        // = -0.125 - 0.919 + (-0.125 - 0.919)
        // ≈ -2.088
        let expected = -0.125 - 0.918_938_533_204_672_7 + (-0.125 - 0.918_938_533_204_672_7);
        assert!((<SimpleBackend as ComputationBackend>::to_f64(&log_prob) - expected).abs() < 1e-10);
    }

    #[test]
    fn test_gradient_computation() {
        let evaluator = SimpleProgramEvaluator::new(TestProgram).unwrap();

        // Test finite difference gradient
        let params = vec![
            <SimpleBackend as ComputationBackend>::from_f64(1.0),
            <SimpleBackend as ComputationBackend>::from_f64(1.5),
        ];
        let eps = 1e-8;

        // Gradient wrt x
        let params_x_plus = vec![
            <SimpleBackend as ComputationBackend>::from_f64(1.0 + eps),
            <SimpleBackend as ComputationBackend>::from_f64(1.5),
        ];
        let f = <SimpleBackend as ComputationBackend>::to_f64(&evaluator.log_prob(&params).unwrap());
        let f_plus = <SimpleBackend as ComputationBackend>::to_f64(&evaluator.log_prob(&params_x_plus).unwrap());
        let grad_x = (f_plus - f) / eps;

        // For this model, ∂log P/∂x = -x + (y-x) = y - 2x = 1.5 - 2.0 = -0.5
        assert!((grad_x - (-0.5)).abs() < 1e-6);
    }
}
