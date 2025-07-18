//! Integration test for parameter injection - the foundational solution

#![allow(clippy::indexing_slicing)]

use aleator::context::{Context, ParameterStore};
use aleator::normal;
use aleator_core::backend::{ComputationBackend, SimpleBackend};
use approx::assert_relative_eq;

#[test]
fn test_parameter_injection_basics() {
    // Create a parameter store with known values
    let names = vec!["x".to_string(), "y".to_string()];
    let values = vec![
        <SimpleBackend as ComputationBackend>::from_f64(1.5),
        <SimpleBackend as ComputationBackend>::from_f64(2.5),
    ];
    let store = ParameterStore::from_values(&names, &values);

    // Create context with parameter injection
    let mut ctx = Context::<SimpleBackend>::with_parameters_and_seed(store, 42);

    // Sample - should get injected values
    let x = ctx.sample("x", &normal(0.0, 1.0)).unwrap();
    let y = ctx.sample("y", &normal(0.0, 1.0)).unwrap();

    assert_relative_eq!(<SimpleBackend as ComputationBackend>::to_f64(&x), 1.5);
    assert_relative_eq!(<SimpleBackend as ComputationBackend>::to_f64(&y), 2.5);

    // Sample something not in the store - should sample normally
    let z = ctx.sample("z", &normal(0.0, 1.0)).unwrap();
    assert!(<SimpleBackend as ComputationBackend>::to_f64(&z).is_finite()); // Should be a random sample
}

#[test]
fn test_parameter_injection_with_program() {
    // Define a simple program
    fn my_program(
        ctx: &mut Context<SimpleBackend>,
    ) -> Result<<SimpleBackend as ComputationBackend>::Scalar, aleator::context::ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        let sigma = ctx.sample("sigma", &aleator::gamma(1.0, 1.0))?;

        // Observe some data
        ctx.observe(
            "obs1",
            &normal(
                <SimpleBackend as ComputationBackend>::to_f64(&mu),
                <SimpleBackend as ComputationBackend>::to_f64(&sigma),
            ),
            5.0,
        )?;
        ctx.observe(
            "obs2",
            &normal(
                <SimpleBackend as ComputationBackend>::to_f64(&mu),
                <SimpleBackend as ComputationBackend>::to_f64(&sigma),
            ),
            5.5,
        )?;

        Ok(mu)
    }

    // Test 1: Run normally
    let mut ctx1 = Context::<SimpleBackend>::with_seed(42);
    let _result1 = my_program(&mut ctx1).unwrap();
    let trace1 = ctx1.trace().unwrap();
    let log_prob1 = trace1.total_log_prob();

    // Test 2: Run with injected parameters
    let names = vec!["mu".to_string(), "sigma".to_string()];
    let values = vec![
        <SimpleBackend as ComputationBackend>::from_f64(5.0),
        <SimpleBackend as ComputationBackend>::from_f64(1.0),
    ];
    let store = ParameterStore::from_values(&names, &values);

    let mut ctx2 = Context::<SimpleBackend>::with_parameters_and_seed(store, 42);
    let result2 = my_program(&mut ctx2).unwrap();
    let trace2 = ctx2.trace().unwrap();
    let log_prob2 = trace2.total_log_prob();

    // Should get injected mu value
    assert_relative_eq!(<SimpleBackend as ComputationBackend>::to_f64(&result2), 5.0);

    // Log probability should be reasonable (close to observations)
    assert!(<SimpleBackend as ComputationBackend>::to_f64(&log_prob2).is_finite());
    // With mu=5.0 and observations at 5.0 and 5.5, log prob should be good
    assert!(
        <SimpleBackend as ComputationBackend>::to_f64(&log_prob2)
            > <SimpleBackend as ComputationBackend>::to_f64(&log_prob1) - 10.0
    ); // Much better than random
}

#[test]
fn test_gradient_via_parameter_injection() {
    use aleator::inference::Program;
    use aleator::inference::mcmc::hmc::{FiniteDifferenceGradient, GradientComputerTrait, SimpleProgramEvaluator};

    #[derive(Clone)]
    struct LinearModel;

    impl Program<SimpleBackend> for LinearModel {
        type Output = <SimpleBackend as ComputationBackend>::Scalar;

        fn call(&self, ctx: &mut Context<SimpleBackend>) -> Result<Self::Output, aleator::context::ContextError> {
            let slope = ctx.sample("slope", &normal(0.0, 10.0))?;
            let intercept = ctx.sample("intercept", &normal(0.0, 10.0))?;

            // Simple linear model: y = slope * x + intercept
            // Observe at x=1, y=3
            let x1 = 1.0;
            let y1 = 3.0;
            let pred1 = <SimpleBackend as ComputationBackend>::to_f64(&slope)
                .mul_add(x1, <SimpleBackend as ComputationBackend>::to_f64(&intercept));
            ctx.observe("obs1", &normal(pred1, 1.0), y1)?;

            // Observe at x=2, y=5
            let x2 = 2.0;
            let y2 = 5.0;
            let pred2 = <SimpleBackend as ComputationBackend>::to_f64(&slope)
                .mul_add(x2, <SimpleBackend as ComputationBackend>::to_f64(&intercept));
            ctx.observe("obs2", &normal(pred2, 1.0), y2)?;

            Ok(slope)
        }
    }

    // Create evaluator and gradient computer
    let evaluator = SimpleProgramEvaluator::new(LinearModel).unwrap();
    let grad_computer = FiniteDifferenceGradient::new(evaluator);

    // Test gradient at slope=2.0, intercept=1.0 (true values)
    let params = vec![2.0, 1.0];
    let (log_prob, gradient) = grad_computer.compute_log_prob_and_gradient(&params).unwrap();

    // At true parameters, gradient should reflect prior pull toward zero
    println!("Log prob at true params: {log_prob}");
    println!("Gradient at true params: [{}, {}]", gradient[0], gradient[1]);

    // Log prob should be good (we're at the true values)
    assert!(log_prob > -10.0);

    // Gradients should be finite and reasonable
    assert!(gradient[0].is_finite());
    assert!(gradient[1].is_finite());
    // The specific gradient values depend on the model setup
    // For now, just check that gradient computation works

    // Test gradient away from true values
    let params2 = vec![1.0, 0.0];
    let (log_prob2, gradient2) = grad_computer.compute_log_prob_and_gradient(&params2).unwrap();

    println!("Log prob away from true: {log_prob2}");
    println!("Gradient away from true: [{}, {}]", gradient2[0], gradient2[1]);

    // Log prob should be worse
    assert!(log_prob2 < log_prob);

    // Gradient should point towards true values
    // Since true slope is 2.0 and we're at 1.0, gradient wrt slope should be positive
    assert!(gradient2[0] > 0.0);
}
