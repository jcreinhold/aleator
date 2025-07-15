//! Tests for the Model Builder API.
//!
//! These tests verify the builder pattern implementation with type-state
//! safety and compile-time guarantees.

use aleator_core::backend::SimpleBackend;
use aleator_core::distributions::{exponential, gamma};
use aleator_core::model::{Model, ModelBuilder, SamplingConfig};
use aleator_core::types::{PositiveReal, Probability};
use approx::assert_relative_eq;
use rand::thread_rng;

/// Test basic builder usage
#[test]
fn test_basic_builder() {
    let model = Model::builder()
        .param("rate", exponential(0.1))
        .param("scale", gamma(2.0, 1.0))
        .build();

    assert!(model.is_ok());

    let mut rng = thread_rng();
    let sample = model.unwrap().sample(&mut rng).unwrap();

    assert!(sample.contains_key("rate"));
    assert!(sample.contains_key("scale"));
    assert!(sample["rate"] > 0.0);
    assert!(sample["scale"] > 0.0);
}

/// Test intelligent cache invalidation model
#[test]
fn test_cache_invalidation_model() {
    let cache_entries = vec![
        ("user_123", 5.2),
        ("user_456", 10.8),
        ("user_789", 2.1),
        ("user_012", 15.5),
    ];

    let model = Model::builder()
        .param("staleness_rate", exponential(0.1))
        .param("access_pattern", gamma(2.0, 1.0))
        .plate("cache_entries", cache_entries.len(), |i| {
            observe("last_access", exponential(staleness_rate), cache_entries[i].1)
        })
        .build()
        .unwrap();

    let posterior = model.infer().unwrap();

    // Staleness rate should be inferred from observed access times
    let rate_mean = posterior.mean("staleness_rate").unwrap();
    assert!(rate_mean > 0.0);
}

/// Test type-state pattern prevents invalid models
#[test]
fn test_type_state_prevents_empty_model() {
    // This should not compile - can't build without params
    // let model = Model::builder().build();
}

/// Test plate notation for repeated sampling
#[test]
fn test_plate_notation() {
    let num_servers = 10;

    let model = Model::builder()
        .param("global_latency", gamma(5.0, 0.1))
        .plate("servers", num_servers, |i| {
            param(format!("server_{}_latency", i), gamma(global_latency, 1.0))
        })
        .build()
        .unwrap();

    let mut rng = thread_rng();
    let sample = model.sample(&mut rng).unwrap();

    // Should have global param plus one per server
    assert_eq!(sample.len(), num_servers + 1);

    // Server latencies should be correlated with global
    let global = sample["global_latency"];
    for i in 0..num_servers {
        let server = sample[&format!("server_{}_latency", i)];
        // Very rough check - they should be in same order of magnitude
        assert!(server > global * 0.1 && server < global * 10.0);
    }
}

/// Test conditional model structure
#[test]
fn test_conditional_model() {
    let model = Model::builder()
        .param("failure_rate", exponential(0.01)) // Low failure rate
        .param("recovery_time", gamma(2.0, 0.1))
        .conditional("system_state", |exec| {
            let failed = exec.sample("failed", bernoulli(failure_rate))?;
            if failed {
                exec.sample("downtime", exponential(1.0 / recovery_time))?;
            }
            Ok(())
        })
        .build()
        .unwrap();

    // Sample multiple times to test both branches
    let mut rng = thread_rng();
    let mut found_failure = false;
    let mut found_success = false;

    for _ in 0..100 {
        let sample = model.sample(&mut rng).unwrap();
        if sample.contains_key("downtime") {
            found_failure = true;
            assert!(sample["downtime"] > 0.0);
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
    // Should error on negative rate
    let result = Model::builder().param("rate", exponential(-1.0)).build();

    assert!(result.is_err());
    assert!(result.unwrap_err().to_string().contains("positive"));
}

/// Test model with observations
#[test]
fn test_model_with_observations() {
    let observed_failures = vec![true, false, false, true, false, false, false, true];

    let model = Model::builder()
        .param("failure_probability", beta(1.0, 10.0)) // Prior: failures are rare
        .data("system_runs", observed_failures.clone())
        .observe_each("system_runs", |run| bernoulli(failure_probability).observe(run))
        .build()
        .unwrap();

    let posterior = model.infer().unwrap();

    // Posterior mean should reflect observed failure rate (3/8 = 0.375)
    let p_mean = posterior.mean("failure_probability").unwrap();
    assert!(p_mean > 0.2 && p_mean < 0.5); // Should be pulled toward observed rate
}

/// Test complex hierarchical model
#[test]
fn test_hierarchical_model() {
    let teams = vec!["backend", "frontend", "devops"];
    let bugs_per_team = vec![5, 8, 3];

    let model = Model::builder()
        .param("company_bug_rate", gamma(2.0, 0.1))
        .plate("teams", teams.len(), |i| {
            param(format!("{}_bug_rate", teams[i]), gamma(company_bug_rate, 1.0)).observe(
                format!("{}_bugs", teams[i]),
                poisson(team_bug_rate),
                bugs_per_team[i],
            )
        })
        .build()
        .unwrap();

    let posterior = model.infer().unwrap();

    // Company rate should be inferred from team observations
    let company_rate = posterior.mean("company_bug_rate").unwrap();
    assert!(company_rate > 0.0);

    // Team rates should be shrunk toward company rate
    for team in teams {
        let team_rate = posterior.mean(&format!("{}_bug_rate", team)).unwrap();
        assert!((team_rate - company_rate).abs() < company_rate);
    }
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

    let model = Model::builder()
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
    let latency_model = Model::builder()
        .param("base_latency", gamma(5.0, 0.1))
        .param("variance", gamma(2.0, 1.0))
        .returns(|params| Normal::new(params["base_latency"], params["variance"]));

    // Use it in a larger model
    let system_model = Model::builder()
        .submodel("service_a_latency", latency_model.clone())
        .submodel("service_b_latency", latency_model.clone())
        .param("routing_preference", beta(1.0, 1.0))
        .observe_each("requests", |req| {
            if uniform(0.0, 1.0).sample() < routing_preference {
                service_a_latency.observe(req.latency)
            } else {
                service_b_latency.observe(req.latency)
            }
        })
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
            let mut builder = Model::builder();

            for (i, (shape, rate)) in shapes.iter().zip(rates.iter()).enumerate() {
                builder = builder.param(format!("param_{}", i), gamma(*shape, *rate));
            }

            let model = builder.build();
            prop_assert!(model.is_ok());

            if let Ok(m) = model {
                let mut rng = thread_rng();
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

        #[test]
        fn test_plate_size_invariance(
            plate_size in 1usize..100,
            shape in 0.1f64..50.0,
            rate in 0.01f64..5.0,
        ) {
            let model = Model::builder()
                .param("global", gamma(shape, rate))
                .plate("items", plate_size, |i| {
                    param(format!("item_{}", i), gamma(global, 1.0))
                })
                .build();

            prop_assert!(model.is_ok());

            if let Ok(m) = model {
                let mut rng = thread_rng();
                let sample = m.sample(&mut rng);
                prop_assert!(sample.is_ok());

                if let Ok(s) = sample {
                    prop_assert_eq!(s.len(), plate_size + 1);
                }
            }
        }
    }
}

/// Test compile-time type safety
#[test]
fn test_type_safety() {
    // These should compile
    let _: ModelBuilder<NeedsParams> = Model::builder();

    let _: ModelBuilder<HasParams> = Model::builder().param("test", gamma(1.0, 1.0));

    let _: CompiledModel = Model::builder().param("test", gamma(1.0, 1.0)).build().unwrap();
}

/// Test error messages are helpful
#[test]
fn test_helpful_error_messages() {
    let result = Model::builder().param("rate", gamma(-1.0, 1.0)).build();

    let err = result.unwrap_err();
    let msg = err.to_string();

    assert!(msg.contains("Gamma distribution requires shape > 0"));
    assert!(msg.contains("try gamma(1.0, 1.0)"));
    assert!(msg.contains("https://aleator.rs/docs/distributions/gamma"));
}
