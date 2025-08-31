//! Integration tests for basic AST transformation functionality.
//!
//! Tests the core functionality of the #[model] macro:
//! - Parameter name extraction from let bindings
//! - Transformation of sample() to sample_named()
//! - Transformation of observe() to observe_named() when appropriate

use aleator_macros::model;

// Mock types for testing
#[allow(dead_code)]
struct MockContext {
    captured_sample_names: Vec<String>,
    captured_observe_names: Vec<String>,
}

#[allow(dead_code)]
struct Normal(f64, f64);

fn normal(mu: f64, sigma: f64) -> Normal {
    Normal(mu, sigma)
}

impl MockContext {
    fn new() -> Self {
        Self {
            captured_sample_names: Vec::new(),
            captured_observe_names: Vec::new(),
        }
    }

    fn sample_named(&mut self, name: &str, _dist: &Normal) -> Result<f64, ()> {
        self.captured_sample_names.push(name.to_string());
        Ok(1.0)
    }

    fn observe_named(&mut self, name: &str, _dist: &Normal, _value: f64) -> Result<(), ()> {
        self.captured_observe_names.push(name.to_string());
        Ok(())
    }
}

#[test]
fn test_single_parameter_transformation() {
    #[model]
    fn test_model(ctx: &mut MockContext) -> Result<(), ()> {
        let theta = ctx.sample(&normal(0.0, 1.0))?;
        let _ = theta; // Use variable to avoid warning
        Ok(())
    }

    let mut ctx = MockContext::new();
    test_model(&mut ctx).unwrap();

    assert_eq!(ctx.captured_sample_names, vec!["theta"]);
}

#[test]
fn test_multiple_parameters_transformation() {
    #[model]
    fn test_model(ctx: &mut MockContext) -> Result<(), ()> {
        let mu = ctx.sample(&normal(0.0, 1.0))?;
        let sigma = ctx.sample(&normal(1.0, 1.0))?;
        let alpha = ctx.sample(&normal(2.0, 1.0))?;
        let _ = (mu, sigma, alpha); // Use variables
        Ok(())
    }

    let mut ctx = MockContext::new();
    test_model(&mut ctx).unwrap();

    assert_eq!(ctx.captured_sample_names, vec!["mu", "sigma", "alpha"]);
}

#[test]
fn test_observation_transformation() {
    #[model]
    fn test_model(ctx: &mut MockContext) -> Result<(), ()> {
        let mu = ctx.sample(&normal(0.0, 1.0))?;

        // Named observation - should be transformed
        let likelihood = ctx.observe(&normal(mu, 1.0), 2.0)?;
        let _ = likelihood;

        // Another named observation
        let obs = ctx.observe(&normal(mu, 1.0), 3.0)?;
        let _ = obs;

        Ok(())
    }

    let mut ctx = MockContext::new();
    test_model(&mut ctx).unwrap();

    assert_eq!(ctx.captured_sample_names, vec!["mu"]);
    assert_eq!(ctx.captured_observe_names, vec!["likelihood", "obs"]);
}
