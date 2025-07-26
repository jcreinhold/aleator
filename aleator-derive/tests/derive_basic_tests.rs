//! Simple test to verify Model derive macro basic functionality.

use aleator_core::backend::NativeBackend;
use aleator_core::sampling::new_rng;
use aleator_derive::Model;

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
    let backend = NativeBackend::<f64>::new();
    let mut rng = new_rng();
    let sampled = TestModel::sample(&backend, &mut rng);

    // Verify log_prob method exists
    let _log_prob = sampled.log_prob(&backend);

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
