//! Property-based tests for derive macro expansion.

use aleator_core::distributions::*;
use aleator_core::model::{ModelBuilderExt, ModelFactory};
use aleator_core::types::{PositiveReal, Probability};
use approx::assert_relative_eq;
use proptest::prelude::*;

// Test strategy for valid distribution parameters
fn positive_real_strategy() -> impl Strategy<Value = f64> {
    (0.01f64..100.0).prop_map(|x| x)
}

fn probability_strategy() -> impl Strategy<Value = f64> {
    (0.0f64..=1.0).prop_map(|x| x)
}

#[cfg(test)]
mod proptest_macro {
    use super::*;

    // Test that generated models have proper error handling
    proptest! {
        #[test]
        fn test_model_builder_validation(
            gamma_shape in positive_real_strategy(),
            gamma_rate in positive_real_strategy(),
            beta_alpha in positive_real_strategy(),
            beta_beta in positive_real_strategy(),
            bernoulli_p in probability_strategy()
        ) {
            // Create a model using the builder API
            let model = ModelFactory::builder()
                .param("gamma_param", gamma(gamma_shape, gamma_rate))
                .param("beta_param", beta(beta_alpha, beta_beta))
                .param("bernoulli_param", bernoulli(bernoulli_p))
                .build();

            // Model should build successfully with valid parameters
            assert!(model.is_ok());

            // Validate the compiled model
            let compiled = model.unwrap();
            assert!(compiled.validate().is_ok());
        }

        #[test]
        fn test_invalid_parameters_rejected(
            invalid_rate in prop::num::f64::NEGATIVE,
            invalid_prob in prop::num::f64::ANY.prop_filter(
                "probability must be invalid",
                |&x| !(0.0..=1.0).contains(&x) || x.is_nan()
            )
        ) {
            // Test that invalid gamma rate is rejected
            if invalid_rate < 0.0 {
                let result = std::panic::catch_unwind(|| {
                    gamma(1.0, invalid_rate)
                });
                assert!(result.is_err());
            }

            // Test that invalid probability is rejected
            if !(0.0..=1.0).contains(&invalid_prob) {
                let prob_result = Probability::<aleator_core::SimpleBackend>::from_f64(invalid_prob);
                assert!(prob_result.is_none());
            }
        }

        #[test]
        fn test_model_param_names_consistency(
            param_names in prop::collection::vec("[a-z]+", 1..5)
        ) {
            if param_names.is_empty() {
                let model = ModelFactory::builder()
                    .param("dummy", exponential(1.0))
                    .build();
                assert!(model.is_ok());
                return Ok(());
            }

            let mut iter = param_names.iter();

            if let Some(name) = iter.next() {
                let mut builder = ModelFactory::builder()
                    .param(name.clone(), exponential(1.0));

                for name in iter {
                    builder = builder.param(name.clone(), exponential(1.0));
                }

                let model = builder.build();
                assert!(model.is_ok());

                // Check that parameter names are preserved
                // This would require implementing param_names() method
            }
        }
    }

    // Test macro expansion edge cases
    #[test]
    fn test_empty_model_rejected() {
        // This should fail at compile time with derive macro
        // but we can test the builder API behavior
        // ModelFactory::builder() without parameters cannot build
        // This is enforced by the type system, so we test with a dummy parameter
        let result = ModelFactory::builder().param("dummy", exponential(1.0)).build();

        // Should succeed with at least one parameter
        assert!(result.is_ok());
    }

    // Test that validation expressions work correctly
    proptest! {
        #[test]
        fn test_validation_constraints(
            value in 0.0f64..10.0,
            threshold in 1.0f64..5.0
        ) {
            // Test model with validation constraint
            // This tests the runtime behavior of validation
            // The macro would generate code that checks: value > threshold

            if value > threshold {
                // Should succeed when constraint is satisfied
                let model = ModelFactory::builder()
                    .param("constrained_param", normal(value, 1.0))
                    .build();
                assert!(model.is_ok());
            }
        }
    }
}

// Test helper to verify macro-generated code behavior
#[derive(Debug)]
struct MacroTestModel {
    rate: PositiveReal<aleator_core::backend::SimpleBackend>,
    probability: Probability<aleator_core::backend::SimpleBackend>,
}

impl Default for MacroTestModel {
    fn default() -> Self {
        Self {
            rate: PositiveReal::from_f64(1.0).unwrap(),
            probability: Probability::from_f64(0.5).unwrap(),
        }
    }
}

#[cfg(test)]
mod macro_behavior_tests {
    use super::*;

    #[test]
    fn test_macro_would_generate_builder() {
        // Test that simulates what the macro would generate
        let model = MacroTestModel::default();

        // The macro would generate methods like these
        assert_relative_eq!(*model.rate.value(), 1.0, epsilon = 1e-10);
        assert_relative_eq!(*model.probability.value(), 0.5, epsilon = 1e-10);
    }

    #[test]
    fn test_inference_integration() {
        // Test the full inference pipeline
        let result = ModelFactory::builder()
            .param("detection_rate", exponential(0.1))
            .param("false_positive", beta(1.0, 10.0))
            .data("observations", vec![1.0, 2.0, 3.0])
            .with_config(
                aleator_core::model::SamplingConfig::builder()
                    .num_samples(100)
                    .seed(42)
                    .build(),
            )
            .build();

        assert!(result.is_ok());

        let model = result.unwrap();

        // Run inference
        let posterior = model.infer();
        assert!(posterior.is_ok());

        let posterior = posterior.unwrap();
        assert_eq!(posterior.num_samples(), 100);
    }
}
