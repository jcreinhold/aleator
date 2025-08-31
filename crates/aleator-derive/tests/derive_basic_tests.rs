//! Simple test to verify Model derive macro basic functionality.

use aleator_derive::Model;
use aleator_distributions::sampling::new_rng;

#[test]
fn test_model_derives_successfully() {
    // This test just verifies the macro generates compilable code
    #[derive(Model, Debug)]
    #[allow(dead_code)]
    struct TestModel {
        #[param(prior = "normal(0.0, 1.0)")]
        mean: f64,

        #[param(prior = "gamma(2.0, 1.0)")]
        rate: f64,

        #[data]
        observations: Vec<f64>,
    }

    // Verify we can sample from the model
    let mut rng = new_rng();
    let sampled = TestModel::sample(&mut rng);

    // Verify log_prob method exists
    let _log_prob = sampled.log_prob();

    // Verify param_names method exists
    let param_names = TestModel::param_names();
    assert_eq!(param_names, &["mean", "rate"]);

    // Verify param_priors method exists
    let priors = TestModel::param_priors();
    assert_eq!(priors.get("mean"), Some(&"normal(0.0, 1.0)"));
    assert_eq!(priors.get("rate"), Some(&"gamma(2.0, 1.0)"));

    // Verify Default implementation was generated
    let _default = TestModel::default();
}
