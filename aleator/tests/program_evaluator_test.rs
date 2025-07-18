//! Tests for the `ProgramEvaluator`

#![allow(clippy::panic)]

use aleator::context::Context;
use aleator::inference::mcmc::hmc::ProgramEvaluator;
use aleator::normal;
use aleator_core::backend::SimpleBackend;

#[derive(Clone)]
struct SimpleNormalProgram;

impl aleator::inference::Program<SimpleBackend> for SimpleNormalProgram {
    type Output = f64;

    fn call(&self, context: &mut Context<SimpleBackend>) -> Result<Self::Output, aleator::context::ContextError> {
        let mu = context.sample("mu", &normal(0.0, 1.0))?;
        let x = context.sample("x", &normal(mu, 1.0))?;
        Ok(x)
    }
}

#[test]
fn test_program_evaluator_creation() {
    let program = SimpleNormalProgram;
    let evaluator = ProgramEvaluator::new(program).unwrap();

    assert_eq!(evaluator.num_parameters(), 2);
    let param_names = evaluator.parameter_names();
    assert!(param_names.contains(&"mu".to_string()));
    assert!(param_names.contains(&"x".to_string()));
}

#[test]
fn test_log_prob_evaluation() {
    let program = SimpleNormalProgram;
    let evaluator = ProgramEvaluator::new(program).unwrap();

    // Test with specific parameter values
    let params = vec![0.5, 1.0];
    let log_prob = evaluator.log_prob(&params).unwrap();

    // The log probability should be finite
    assert!(log_prob.is_finite());
}

#[test]
fn test_dimension_mismatch() {
    let program = SimpleNormalProgram;
    let evaluator = ProgramEvaluator::new(program).unwrap();

    // Test with wrong number of parameters
    let params = vec![0.5]; // Only one parameter
    let result = evaluator.log_prob(&params);

    assert!(result.is_err());
    match result {
        Err(aleator::inference::mcmc::hmc::EvaluatorError::DimensionMismatch { expected, actual }) => {
            assert_eq!(expected, 2);
            assert_eq!(actual, 1);
        }
        _ => panic!("Expected DimensionMismatch error"),
    }
}

#[test]
fn test_parameters_from_trace() {
    let program = SimpleNormalProgram;
    let evaluator = ProgramEvaluator::new(program.clone()).unwrap();

    // Run the program to get a trace
    let mut context = Context::with_seed(42);
    let _result = aleator::inference::Program::call(&program, &mut context).unwrap();
    let trace = context.trace().unwrap();

    // Extract parameters from the trace
    let params = evaluator.parameters_from_trace(&trace).unwrap();
    assert_eq!(params.len(), 2);
}

#[derive(Clone)]
struct HierarchicalProgram;

impl aleator::inference::Program<SimpleBackend> for HierarchicalProgram {
    type Output = f64;

    fn call(&self, context: &mut Context<SimpleBackend>) -> Result<Self::Output, aleator::context::ContextError> {
        let mu_global = context.sample("mu_global", &normal(0.0, 10.0))?;
        let sigma_global = context.sample("sigma_global", &aleator::gamma(2.0, 2.0))?;

        let mut sum = 0.0;
        for i in 0..3 {
            let mu_i = context.sample(&format!("mu_{i}"), &normal(mu_global, sigma_global))?;
            let x_i = context.sample(&format!("x_{i}"), &normal(mu_i, 1.0))?;
            sum += x_i;
        }

        Ok(sum)
    }
}

#[test]
fn test_hierarchical_program() {
    let program = HierarchicalProgram;
    let evaluator = ProgramEvaluator::new(program).unwrap();

    // Should have parameters: mu_global, sigma_global, mu_0, mu_1, mu_2, x_0, x_1, x_2
    assert_eq!(evaluator.num_parameters(), 8);

    // Test log probability evaluation
    let params: Vec<f64> = (0..8).map(|i| f64::from(i) * 0.1).collect();
    let log_prob = evaluator.log_prob(&params).unwrap();
    assert!(log_prob.is_finite());
}
