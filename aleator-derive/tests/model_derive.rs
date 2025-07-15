//! Tests for the Model derive macro.
//!
//! These tests verify that the derive macro generates correct code for
//! probabilistic models with parameters, data, and observations.

use aleator_core::backend::SimpleBackend;
use aleator_core::distributions::{beta, exponential, gamma};
use aleator_core::types::{PositiveReal, Probability};
use aleator_derive::Model;

/// Test basic model with simple parameters
#[test]
fn test_basic_model_derive() {
    #[derive(Model, Debug)]
    struct SimpleModel {
        #[param(prior = "beta(1.0, 1.0)")]
        success_rate: Probability<SimpleBackend>,

        #[data]
        trials: Vec<bool>,
    }

    // Verify generated methods exist
    let builder = SimpleModel::builder();
    let _config = builder.with_config(Default::default());

    // Test inference
    let trials = vec![true, false, true, true, false];
    let posterior = SimpleModel::infer(trials.clone()).unwrap();

    assert!(posterior.samples().len() > 0);
    assert!(posterior.mean("success_rate").is_some());
}

/// Test race condition detector model
#[test]
fn test_race_condition_detector() {
    #[derive(Model, Debug)]
    struct RaceConditionDetector {
        #[param(prior = "beta(1.0, 10.0)")]
        race_probability: Probability<SimpleBackend>,

        #[param(prior = "gamma(2.0, 0.01)")]
        lock_hold_time: PositiveReal<SimpleBackend>,

        #[data]
        observed_delays: Vec<f64>,

        #[observations]
        detected_races: usize,
    }

    let delays = vec![150.0, 200.0, 180.0, 250.0, 190.0];
    let detected = 2;

    let posterior = RaceConditionDetector::infer(delays.clone(), detected).unwrap();

    // Verify posterior has correct structure
    assert!(posterior.has_param("race_probability"));
    assert!(posterior.has_param("lock_hold_time"));

    // Check posterior statistics
    let race_prob_mean = posterior.mean("race_probability").unwrap();
    assert!(race_prob_mean > 0.0 && race_prob_mean < 1.0);
}

/// Test model with plates (repeated measurements)
#[test]
fn test_model_with_plates() {
    #[derive(Model, Debug)]
    struct CacheInvalidationModel {
        #[param(prior = "exponential(0.1)")]
        staleness_rate: PositiveReal<SimpleBackend>,

        #[param(prior = "gamma(2.0, 1.0)")]
        access_rate: PositiveReal<SimpleBackend>,

        #[data]
        cache_entries: Vec<CacheEntry>,

        #[plate("entries", "cache_entries.len()")]
        last_access_times: Vec<f64>,
    }

    #[derive(Debug, Clone)]
    struct CacheEntry {
        id: String,
        last_access: f64,
    }

    let entries = vec![
        CacheEntry {
            id: "a".to_string(),
            last_access: 10.5,
        },
        CacheEntry {
            id: "b".to_string(),
            last_access: 5.2,
        },
        CacheEntry {
            id: "c".to_string(),
            last_access: 15.8,
        },
    ];

    let model = CacheInvalidationModel::builder().data(entries).build().unwrap();

    assert!(model.sample().is_ok());
}

/// Test model with multiple observation types
#[test]
fn test_model_with_multiple_observations() {
    #[derive(Model, Debug)]
    struct SystemReliabilityModel {
        #[param(prior = "beta(9.0, 1.0)")] // Prior: ~90% uptime
        uptime_probability: Probability<SimpleBackend>,

        #[param(prior = "gamma(2.0, 0.1)")] // Mean recovery time ~20
        mean_recovery_time: PositiveReal<SimpleBackend>,

        #[data]
        monitoring_period_hours: f64,

        #[observations]
        failures_observed: usize,

        #[observations]
        total_downtime_hours: f64,
    }

    let posterior = SystemReliabilityModel::infer(
        720.0, // 30 days monitoring
        3,     // 3 failures
        12.5,  // 12.5 hours total downtime
    )
    .unwrap();

    // Verify inference ran successfully
    assert!(posterior.samples().len() > 0);

    // Uptime should be high but not perfect given observations
    let uptime_mean = posterior.mean("uptime_probability").unwrap();
    assert!(uptime_mean > 0.7 && uptime_mean < 0.95);
}

/// Test error handling for invalid priors
#[test]
fn test_invalid_prior_error() {
    // This should fail to compile with a helpful error
    // #[derive(Model)]
    // struct InvalidModel {
    //     #[param(prior = "gamma(-1.0, 1.0)")]  // Invalid: negative shape
    //     rate: PositiveReal<SimpleBackend>,
    // }
}

/// Test model composition
#[test]
fn test_composed_models() {
    #[derive(Model, Debug)]
    struct LoadBalancerModel {
        #[param(prior = "beta(2.0, 2.0)")]
        server_a_preference: Probability<SimpleBackend>,

        #[param(prior = "gamma(5.0, 1.0)")]
        server_a_latency: PositiveReal<SimpleBackend>,

        #[param(prior = "gamma(5.0, 1.0)")]
        server_b_latency: PositiveReal<SimpleBackend>,

        #[data]
        requests: Vec<RequestData>,
    }

    #[derive(Debug, Clone)]
    struct RequestData {
        server: String,
        latency_ms: f64,
    }

    let requests = vec![
        RequestData {
            server: "A".to_string(),
            latency_ms: 4.5,
        },
        RequestData {
            server: "B".to_string(),
            latency_ms: 5.2,
        },
        RequestData {
            server: "A".to_string(),
            latency_ms: 4.8,
        },
    ];

    let posterior = LoadBalancerModel::infer(requests).unwrap();
    assert!(posterior.convergence_diagnostics().is_ok());
}

/// Test model with custom sampling configuration
#[test]
fn test_model_with_custom_config() {
    use aleator_core::model::SamplingConfig;

    #[derive(Model, Debug)]
    struct LatencyModel {
        #[param(prior = "gamma(2.0, 0.01)")]
        mean_latency: PositiveReal<SimpleBackend>,

        #[data]
        observed_latencies: Vec<f64>,
    }

    let config = SamplingConfig::builder()
        .num_samples(5000)
        .warmup_samples(1000)
        .chains(4)
        .build();

    let data = vec![95.0, 105.0, 98.0, 102.0, 99.0];
    let posterior = LatencyModel::with_config(config).infer(data).unwrap();

    assert_eq!(posterior.num_samples(), 5000);
    assert_eq!(posterior.num_chains(), 4);
}

/// Test property-based testing for numerical stability
#[cfg(test)]
mod proptest_tests {
    use aleator_core::backend::SimpleBackend;
    use aleator_core::types::{PositiveReal, Probability};
    use aleator_derive::Model;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn test_model_numerical_stability(
            shape in 0.1f64..100.0,
            rate in 0.01f64..10.0,
            num_observations in 1usize..100,
        ) {
            #[derive(Model, Debug)]
            struct TestModel {
                #[param(prior = "gamma(shape, rate)")]
                parameter: PositiveReal<SimpleBackend>,

                #[data]
                observations: Vec<f64>,
            }

            // Generate synthetic observations
            let observations: Vec<f64> = (0..num_observations)
                .map(|i| (i as f64 + 1.0) * 10.0)
                .collect();

            // This should not panic or produce NaN/Inf
            let result = TestModel::infer(observations);

            if let Ok(posterior) = result {
                let mean = posterior.mean("parameter").unwrap();
                prop_assert!(mean.is_finite());
                prop_assert!(mean > 0.0);
            }
        }

        #[test]
        fn test_probability_bounds(
            alpha in 0.1f64..50.0,
            beta in 0.1f64..50.0,
            successes in 0usize..100,
            failures in 0usize..100,
        ) {
            #[derive(Model, Debug)]
            struct BernoulliModel {
                #[param(prior = "beta(alpha, beta)")]
                success_prob: Probability<SimpleBackend>,

                #[observations]
                successes: usize,

                #[observations]
                failures: usize,
            }

            let result = BernoulliModel::infer(successes, failures);

            if let Ok(posterior) = result {
                let samples = posterior.samples();
                for sample in samples.iter() {
                    let p = sample.get("success_prob").unwrap();
                    prop_assert!(*p >= 0.0 && *p <= 1.0);
                }
            }
        }
    }
}
