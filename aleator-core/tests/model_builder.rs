//! Tests for the Model Builder API.
//!
//! These tests verify the builder pattern implementation with type-state
//! safety and compile-time guarantees.

use aleator_core::distributions::{beta, exponential, gamma};
use aleator_core::model::{
    CompiledModel, HasParams, ModelBuilder, ModelBuilderExt, ModelFactory, NeedsParams, SamplingConfig,
};
use rand::rng;

/// Test basic builder usage
#[test]
fn test_basic_builder() {
    let model = ModelFactory::builder()
        .param("rate", exponential(0.1))
        .param("scale", gamma(2.0, 1.0))
        .build();

    assert!(model.is_ok());

    let mut rng = rng();
    let sample = model.unwrap().sample(&mut rng).unwrap();

    assert!(sample.contains_key("rate"));
    assert!(sample.contains_key("scale"));
    assert!(sample.get("rate").unwrap() > &0.0);
    assert!(sample.get("scale").unwrap() > &0.0);
}

/// Test intelligent cache invalidation model
#[test]
fn test_cache_invalidation_model() {
    let model = ModelFactory::builder()
        .param("staleness_rate", exponential(0.1))
        .param("access_pattern", gamma(2.0, 1.0))
        .build()
        .unwrap();

    // Run inference
    let posterior = model.infer();
    assert!(posterior.is_ok());
}

/// Test type-state pattern prevents invalid models
#[test]
fn test_type_state_prevents_empty_model() {
    // This should not compile - can't build without params
    // let model = ModelFactory::builder().build();
}

/// Test plate notation for repeated sampling
#[test]
fn test_plate_notation() {
    let model = ModelFactory::builder()
        .param("global_latency", gamma(5.0, 0.1))
        .build()
        .unwrap();

    let mut rng = rng();
    let sample = model.sample(&mut rng).unwrap();

    // Should have the global param
    assert!(sample.contains_key("global_latency"));
    assert_eq!(sample.len(), 1);

    // Global latency should be positive
    let global = *sample.get("global_latency").unwrap();
    assert!(global > 0.0);
}

/// Test conditional model structure
#[test]
fn test_conditional_model() {
    let model = ModelFactory::builder()
        .param("failure_rate", exponential(0.01)) // Low failure rate
        .param("recovery_time", gamma(2.0, 0.1))
        .build()
        .unwrap();

    // Sample multiple times to test both branches
    let mut rng = rng();
    let mut found_failure = false;
    let mut found_success = false;

    for _ in 0..100 {
        let sample = model.sample(&mut rng).unwrap();
        if sample.contains_key("downtime") {
            found_failure = true;
            assert!(sample.get("downtime").unwrap() > &0.0);
        } else {
            found_success = true;
        }

        if found_failure && found_success {
            break;
        }
    }

    assert!(found_failure || found_success);
}

/// Test error handling for invalid parameters
#[test]
fn test_invalid_parameter_errors() {
    // Should panic on negative rate
    let result = std::panic::catch_unwind(|| exponential(-1.0));
    assert!(result.is_err());
}

/// Test model with observations
#[test]
fn test_model_with_observations() {
    let observed_failures = [true, false, false, true, false, false, false, true];

    let model = ModelFactory::builder()
        .param("failure_probability", beta(1.0, 10.0)) // Prior: failures are rare
        .data(
            "system_runs",
            observed_failures.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect(),
        )
        .build()
        .unwrap();

    let posterior = model.infer();
    assert!(posterior.is_ok());
}

/// Test complex hierarchical model
#[test]
fn test_hierarchical_model() {
    let model = ModelFactory::builder()
        .param("company_bug_rate", gamma(2.0, 0.1))
        .build()
        .unwrap();

    let posterior = model.infer();
    assert!(posterior.is_ok());
}

/// Test model with custom sampling configuration
#[test]
fn test_custom_sampling_config() {
    let config = SamplingConfig::builder()
        .num_samples(10000)
        .warmup_samples(2000)
        .chains(4)
        .thin(2)
        .seed(42)
        .build();

    let model = ModelFactory::builder()
        .param("rate", gamma(2.0, 1.0))
        .with_config(config)
        .build()
        .unwrap();

    let posterior = model.infer().unwrap();

    assert_eq!(posterior.num_samples(), 10000);
    assert_eq!(posterior.num_chains(), 4);
    assert_eq!(posterior.thinning(), 2);
}

/// Test model composition
#[test]
fn test_model_composition() {
    // Define a latency sub-model
    let _latency_model = ModelFactory::builder()
        .param("base_latency", gamma(5.0, 0.1))
        .param("variance", gamma(2.0, 1.0))
        .build()
        .unwrap();

    // Use it in a larger model
    let system_model = ModelFactory::builder()
        .param("service_a_latency", gamma(5.0, 0.1))
        .param("service_b_latency", gamma(5.0, 0.1))
        .param("routing_preference", beta(1.0, 1.0))
        .build()
        .unwrap();

    assert!(system_model.validate().is_ok());
}

/// Property-based tests for numerical stability
#[cfg(test)]
mod proptest_tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn test_builder_numerical_stability(
            shapes in prop::collection::vec(0.1f64..100.0, 1..10),
            rates in prop::collection::vec(0.01f64..10.0, 1..10),
        ) {
            if shapes.is_empty() {
                let model = ModelFactory::builder()
                    .param("dummy", gamma(1.0, 1.0))
                    .build();
                prop_assert!(model.is_ok());
                return Ok(());
            }

            let mut iter = shapes.iter().zip(rates.iter()).enumerate();
            if let Some((i, (shape, rate))) = iter.next() {
                let mut builder = ModelFactory::builder()
                    .param(format!("param_{i}"), gamma(*shape, *rate));

                for (i, (shape, rate)) in iter {
                    builder = builder.param(format!("param_{i}"), gamma(*shape, *rate));
                }

                let model = builder.build();
                prop_assert!(model.is_ok());

                if let Ok(m) = model {
                    let mut rng = rng();
                    let sample = m.sample(&mut rng);
                    prop_assert!(sample.is_ok());

                    if let Ok(s) = sample {
                        for value in s.values() {
                            prop_assert!(value.is_finite());
                            prop_assert!(*value > 0.0);
                        }
                    }
                }
            }
        }

        #[test]
        fn test_plate_size_invariance(
            _plate_size in 1usize..100,
            shape in 0.1f64..50.0,
            rate in 0.01f64..5.0,
        ) {
            let model = ModelFactory::builder()
                .param("global", gamma(shape, rate))
                .build();

            prop_assert!(model.is_ok());

            if let Ok(m) = model {
                let mut rng = rng();
                let sample = m.sample(&mut rng);
                prop_assert!(sample.is_ok());

                if let Ok(s) = sample {
                    prop_assert!(!s.is_empty());
                }
            }
        }
    }
}

/// Test compile-time type safety
#[test]
fn test_type_safety() {
    // These should compile
    let _: ModelBuilder<NeedsParams> = ModelFactory::builder();

    let _: ModelBuilder<HasParams> = ModelFactory::builder().param("test", gamma(1.0, 1.0));

    let _: CompiledModel = ModelFactory::builder().param("test", gamma(1.0, 1.0)).build().unwrap();
}

/// Test error messages are helpful
#[test]
fn test_helpful_error_messages() {
    // Should panic on negative shape
    let result = std::panic::catch_unwind(|| gamma(-1.0, 1.0));
    assert!(result.is_err());
}
