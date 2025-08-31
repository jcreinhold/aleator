//! Integration tests for the Model derive macro.
//!
//! These tests verify that the macro generates correct code for various
//! model structures and that the generated code behaves as expected.

#![allow(clippy::float_cmp)] // Exact float comparisons are intentional in tests

use aleator_derive::Model;
use aleator_distributions::sampling::new_rng;
use aleator_distributions::*;

#[test]
fn test_simple_model_generation() {
    #[derive(Model)]
    struct SimpleModel {
        #[param(prior = "normal(0.0, 1.0)")]
        mean: f64,

        #[param(prior = "gamma(2.0, 1.0)")]
        precision: f64,

        #[data]
        observations: Vec<f64>,
    }

    // Test that all generated methods work
    let mut rng = new_rng();
    let model = SimpleModel::sample(&mut rng);

    // Verify sampled values are reasonable
    assert!(model.mean.is_finite());
    assert!(model.precision > 0.0);
    assert!(model.observations.is_empty()); // Data fields default to empty

    // Test log probability computation
    let log_prob = model.log_prob();
    assert!(log_prob.is_finite());
    assert!(log_prob < 0.0); // Log probabilities are typically negative

    // Test metadata methods
    assert_eq!(SimpleModel::param_names(), &["mean", "precision"]);

    let priors = SimpleModel::param_priors();
    assert_eq!(priors.get("mean"), Some(&"normal(0.0, 1.0)"));
    assert_eq!(priors.get("precision"), Some(&"gamma(2.0, 1.0)"));
}

#[test]
fn test_bayesian_linear_regression_model() {
    #[derive(Model)]
    #[allow(dead_code)]
    struct BayesianLinearRegression {
        #[param(prior = "normal(0.0, 10.0)")]
        intercept: f64,

        #[param(prior = "normal(0.0, 10.0)")]
        slope: f64,

        #[param(prior = "gamma(1.0, 1.0)")]
        noise: f64,

        #[data]
        x_data: Vec<f64>,

        #[data]
        y_data: Vec<f64>,
    }

    // Test sampling
    let mut rng = new_rng();
    let model = BayesianLinearRegression::sample(&mut rng);

    assert!(model.intercept.is_finite());
    assert!(model.slope.is_finite());
    assert!(model.noise > 0.0);

    // Test metadata
    let param_names = BayesianLinearRegression::param_names();
    assert_eq!(param_names.len(), 3);
    assert!(param_names.contains(&"intercept"));
    assert!(param_names.contains(&"slope"));
    assert!(param_names.contains(&"noise"));

    // Data fields should not appear in parameters
    assert!(!param_names.contains(&"x_data"));
    assert!(!param_names.contains(&"y_data"));
}

#[test]
fn test_model_with_different_distributions() {
    #[derive(Model)]
    #[allow(dead_code)]
    struct MixedDistributionModel {
        #[param(prior = "normal(0.0, 1.0)")]
        normal_param: f64,

        #[param(prior = "uniform(0.0, 1.0)")]
        uniform_param: f64,

        #[param(prior = "beta(2.0, 3.0)")]
        beta_param: f64,

        #[param(prior = "exponential(1.5)")]
        exp_param: f64,

        #[data]
        data: Vec<f64>,
    }

    let mut rng = new_rng();
    let model = MixedDistributionModel::sample(&mut rng);

    // Verify constraints from distributions
    assert!(model.normal_param.is_finite());
    assert!(model.uniform_param >= 0.0 && model.uniform_param <= 1.0);
    assert!(model.beta_param >= 0.0 && model.beta_param <= 1.0);
    assert!(model.exp_param >= 0.0);

    // Test log probability
    let log_prob = model.log_prob();
    assert!(log_prob.is_finite());
}

#[test]
fn test_model_always_generates_default() {
    // The Model macro always generates a Default implementation
    #[derive(Model)]
    struct ModelAlwaysHasDefault {
        #[param(prior = "normal(5.0, 2.0)")]
        param: f64,

        #[data]
        data: Vec<f64>,
    }

    // Default should work
    let default_model = ModelAlwaysHasDefault::default();
    assert_eq!(default_model.param, 0.0);
    assert!(default_model.data.is_empty());
}

#[test]
fn test_model_without_explicit_default() {
    #[derive(Model)]
    struct ModelWithoutDefault {
        #[param(prior = "gamma(1.0, 1.0)")]
        rate: f64,

        #[data]
        counts: Vec<u32>,
    }

    // Macro should generate Default
    let default_model = ModelWithoutDefault::default();
    assert_eq!(default_model.rate, 0.0);
    assert!(default_model.counts.is_empty());
}

#[test]
fn test_deterministic_sampling_with_seed() {
    #[derive(Model)]
    struct DeterministicModel {
        #[param(prior = "normal(0.0, 1.0)")]
        value: f64,
    }

    // Sample with same seed should give same results
    let mut rng1 = aleator_distributions::sampling::new_rng_seeded(42);
    let model1 = DeterministicModel::sample(&mut rng1);

    let mut rng2 = aleator_distributions::sampling::new_rng_seeded(42);
    let model2 = DeterministicModel::sample(&mut rng2);

    assert_eq!(model1.value, model2.value);
}

#[test]
fn test_log_prob_consistency() {
    #[derive(Model)]
    struct ConsistentModel {
        #[param(prior = "normal(5.0, 2.0)")]
        param1: f64,

        #[param(prior = "normal(5.0, 2.0)")]
        param2: f64,
    }

    // Create model with same values
    let model = ConsistentModel {
        param1: 5.0,
        param2: 5.0,
    };

    let log_prob = model.log_prob();

    // Both parameters have same value and distribution
    // So log_prob should be 2 * log_prob of single param
    let single_log_prob = normal(5.0, 2.0).log_prob(5.0);
    assert!(2.0f64.mul_add(-single_log_prob, log_prob).abs() < 1e-10);
}

#[test]
fn test_model_with_validation_attribute() {
    // This tests that validation attributes are parsed correctly
    #[derive(Model)]
    #[allow(dead_code)]
    struct ValidatedModel {
        #[param(prior = "gamma(1.0, 1.0)", validate = "value > 0.0")]
        positive_rate: f64,

        #[param(prior = "beta(2.0, 2.0)", validate = "0.0 <= value && value <= 1.0")]
        probability: f64,
    }

    // The macro should compile with validation attributes
    // Actual validation would be implemented in a future version
    let _names = ValidatedModel::param_names();
}

#[test]
fn test_empty_model_data_only() {
    // This should NOT compile - models need at least one parameter
    // We test this via trybuild in a separate test
}
