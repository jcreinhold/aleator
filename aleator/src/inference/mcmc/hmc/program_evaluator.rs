//! Program evaluator for extracting parameters and computing log probabilities
//!
//! This module provides functionality to evaluate probabilistic programs
//! for use in gradient-based inference algorithms like HMC and NUTS.

#![allow(clippy::indexing_slicing)]

use crate::context::{Context, ExecutionTrace};
use aleator_core::backend::ComputationBackend;
use thiserror::Error;

/// Errors that can occur during program evaluation
#[derive(Debug, Error)]
pub enum EvaluatorError {
    /// Error during program execution
    #[error("Program execution failed: {0}")]
    ProgramError(String),

    /// Dimension mismatch between parameters and program
    #[error("Dimension mismatch: expected {expected} parameters, got {actual}")]
    DimensionMismatch {
        /// Expected number of parameters
        expected: usize,
        /// Actual number of parameters provided
        actual: usize,
    },

    /// Parameter not found in trace
    #[error("Parameter {0} not found in trace")]
    ParameterNotFound(String),

    /// Invalid trace structure
    #[error("Invalid trace structure: {0}")]
    InvalidTrace(String),
}

/// Evaluates a probabilistic program at given parameter values
/// This is a pure function - given parameters, returns log probability
pub struct ProgramEvaluator<P, B>
where
    P: crate::inference::Program<B> + Clone + Send + Sync,
    B: ComputationBackend + Clone,
{
    /// The program to evaluate
    program: P,
    /// Parameter names in order
    parameter_names: Vec<String>,
    /// Phantom data for B
    _phantom: std::marker::PhantomData<B>,
}

impl<P, B> ProgramEvaluator<P, B>
where
    P: crate::inference::Program<B> + Clone + Send + Sync,
    B: ComputationBackend + Clone,
{
    /// Create from a program by running it once
    ///
    /// # Errors
    ///
    /// Returns an error if program execution fails or trace is invalid
    pub fn new(program: P) -> Result<Self, EvaluatorError> {
        // Run program once to get parameter names and structure
        let mut context = Context::<B>::with_seed(12345);
        let _result = program
            .call(&mut context)
            .map_err(|e| EvaluatorError::ProgramError(e.to_string()))?;
        let trace = context
            .trace()
            .map_err(|e| EvaluatorError::InvalidTrace(e.to_string()))?;

        // Extract continuous parameter names
        let parameter_names = extract_continuous_parameters(&trace);

        Ok(Self {
            program,
            parameter_names,
            _phantom: std::marker::PhantomData,
        })
    }

    /// Get the number of parameters
    pub const fn num_parameters(&self) -> usize {
        self.parameter_names.len()
    }

    /// Get parameter names in order
    pub fn parameter_names(&self) -> &[String] {
        &self.parameter_names
    }

    /// Evaluate log probability at given parameters
    /// Pure function: parameters -> `log_prob`
    ///
    /// # Errors
    ///
    /// Returns an error if the number of parameters doesn't match
    pub fn log_prob(&self, parameters: &[B::Scalar]) -> Result<B::Scalar, EvaluatorError> {
        if parameters.len() != self.parameter_names.len() {
            return Err(EvaluatorError::DimensionMismatch {
                expected: self.parameter_names.len(),
                actual: parameters.len(),
            });
        }

        // Create a trace with the new parameter values
        let mut replay_trace = ExecutionTrace::new();

        // Build replay trace with new parameter values
        // We need to run the program once to get the structure, then update values
        let mut discovery_context = Context::<B>::with_seed(12345);
        self.program
            .call(&mut discovery_context)
            .map_err(|e| EvaluatorError::ProgramError(e.to_string()))?;
        let template_trace = discovery_context
            .trace()
            .map_err(|e| EvaluatorError::InvalidTrace(e.to_string()))?;

        // Copy sites but update parameter values
        for (address, site) in template_trace.iter_sites() {
            if let Some(idx) = self.parameter_names.iter().position(|n| n == address) {
                // This is a parameter - use the provided value
                let mut updated_site = site.clone();
                updated_site.value = parameters[idx].clone();
                replay_trace
                    .add_site(updated_site)
                    .map_err(|e| EvaluatorError::InvalidTrace(e.to_string()))?;
            } else {
                // Not a parameter - keep as is
                replay_trace
                    .add_site(site.clone())
                    .map_err(|e| EvaluatorError::InvalidTrace(e.to_string()))?;
            }
        }

        // Re-run the program with the replay trace to get correct log probabilities
        let mut context = Context::<B>::with_trace_replay(replay_trace);
        self.program
            .call(&mut context)
            .map_err(|e| EvaluatorError::ProgramError(e.to_string()))?;

        // Get the total log probability from the new execution
        let final_trace = context
            .trace()
            .map_err(|e| EvaluatorError::InvalidTrace(e.to_string()))?;
        Ok(final_trace.total_log_prob())
    }

    /// Create a parameter vector from the current trace
    ///
    /// # Errors
    ///
    /// Returns an error if any parameter is not found in the trace
    pub fn parameters_from_trace(&self, trace: &ExecutionTrace<B>) -> Result<Vec<B::Scalar>, EvaluatorError> {
        let mut parameters = Vec::with_capacity(self.parameter_names.len());

        for name in &self.parameter_names {
            let site = trace
                .get_site(name)
                .ok_or_else(|| EvaluatorError::ParameterNotFound(name.clone()))?;
            parameters.push(site.value.clone());
        }

        Ok(parameters)
    }
}

/// Extract continuous parameter names from a trace
fn extract_continuous_parameters<B: ComputationBackend + Clone>(trace: &ExecutionTrace<B>) -> Vec<String> {
    let mut parameters = Vec::new();

    // Get all sites from the trace
    for (address, site) in trace.iter_sites() {
        // Only include continuous distributions (not discrete)
        if is_continuous_distribution(&site.dist_info.type_name) {
            parameters.push(address.to_string());
        }
    }

    // Sort for consistent ordering
    parameters.sort();
    parameters
}

/// Check if a distribution type is continuous
fn is_continuous_distribution(dist_type: &str) -> bool {
    matches!(
        dist_type,
        "Normal" | "Uniform" | "Beta" | "Gamma" | "Exponential" | "LogNormal"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normal;
    use aleator_core::backend::{ComputationBackend, SimpleBackend};

    #[derive(Clone)]
    struct SimpleNormalProgram;

    impl crate::inference::Program<SimpleBackend> for SimpleNormalProgram {
        type Output = <SimpleBackend as ComputationBackend>::Scalar;

        fn call(&self, context: &mut Context<SimpleBackend>) -> Result<Self::Output, crate::context::ContextError> {
            let mu = context.sample("mu", &normal(0.0, 1.0))?;
            let x = context.sample("x", &normal(SimpleBackend::to_f64(&mu), 1.0))?;
            Ok(x)
        }
    }

    #[test]
    fn test_evaluator_creation() {
        let program = SimpleNormalProgram;
        let evaluator = ProgramEvaluator::new(program).unwrap();

        assert_eq!(evaluator.num_parameters(), 2);
        assert!(evaluator.parameter_names().contains(&"mu".to_string()));
        assert!(evaluator.parameter_names().contains(&"x".to_string()));
    }

    #[test]
    fn test_log_prob_evaluation() {
        let program = SimpleNormalProgram;
        let evaluator = ProgramEvaluator::new(program).unwrap();

        // Test with specific parameter values
        let params = vec![
            <SimpleBackend as ComputationBackend>::from_f64(0.5),
            <SimpleBackend as ComputationBackend>::from_f64(1.0),
        ];
        let log_prob = evaluator.log_prob(&params).unwrap();

        // The log probability should be finite
        assert!(log_prob.is_finite());
    }

    #[test]
    fn test_dimension_mismatch() {
        let program = SimpleNormalProgram;
        let evaluator = ProgramEvaluator::new(program).unwrap();

        // Test with wrong number of parameters
        let params = vec![<SimpleBackend as ComputationBackend>::from_f64(0.5)]; // Only one parameter
        let result = evaluator.log_prob(&params);

        assert!(matches!(result, Err(EvaluatorError::DimensionMismatch { .. })));
    }
}
