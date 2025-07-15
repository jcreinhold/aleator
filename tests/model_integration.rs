//! Integration tests showing Model derive macro and Builder API working together.

use aleator_core::backend::SimpleBackend;
use aleator_core::distributions::{beta, exponential, gamma, bernoulli, normal};
use aleator_core::model::{ModelFactory, ModelBuilderExt, SamplingConfig};
use aleator_core::types::{PositiveReal, Probability};
#[cfg(feature = "derive")]
use aleator_derive::Model;

/// Test that derive macro and builder API can be used in the same project
#[test]
fn test_apis_coexist() {
    // Using derive macro
    #[derive(Model, Debug, Default)]
    struct DerivedModel {
        #[param(prior = "beta(1.0, 1.0)")]
        p: Probability<SimpleBackend>,
        
        #[data]
        observations: Vec<bool>,
    }
    
    // Using builder API
    let built_model = ModelFactory::builder()
        .param("rate", exponential(0.1))
        .build()
        .unwrap();
    
    // Both should work
    assert!(built_model.validate().is_ok());
}

/// Test a real-world scenario: Microservice health monitoring
#[test]
fn test_microservice_health_monitoring() {
    // Define a model for service health using derive macro
    #[derive(Model, Debug)]
    struct ServiceHealthModel {
        #[param(prior = "beta(9.0, 1.0)")]  // Prior: 90% healthy
        health_probability: Probability<SimpleBackend>,
        
        #[param(prior = "gamma(2.0, 0.1)")]  // Mean response time ~20ms
        mean_response_time: PositiveReal<SimpleBackend>,
        
        #[data]
        health_checks: Vec<HealthCheck>,
        
        #[observations]
        failed_checks: usize,
    }
    
    #[derive(Debug, Clone)]
    struct HealthCheck {
        timestamp: f64,
        response_time_ms: f64,
        success: bool,
    }
    
    // Simulate health check data
    let checks = vec![
        HealthCheck { timestamp: 1.0, response_time_ms: 18.5, success: true },
        HealthCheck { timestamp: 2.0, response_time_ms: 22.1, success: true },
        HealthCheck { timestamp: 3.0, response_time_ms: 95.0, success: false },
        HealthCheck { timestamp: 4.0, response_time_ms: 19.2, success: true },
    ];
    
    let failed_count = checks.iter().filter(|c| !c.success).count();
    
    // Run inference
    let config = SamplingConfig::builder()
        .num_samples(1000)
        .chains(2)
        .build();
    
    let posterior = ServiceHealthModel::with_config(config)
        .infer(checks, failed_count)
        .unwrap();
    
    // Check results
    assert!(posterior.has_param("health_probability"));
    assert!(posterior.has_param("mean_response_time"));
    
    let health_mean = posterior.mean("health_probability").unwrap();
    assert!(health_mean > 0.5 && health_mean < 0.95); // Should be high but not perfect
}

/// Test dynamic model building for A/B testing
#[test]
fn test_ab_testing_dynamic_model() {
    // Number of variants to test
    let variants = vec!["control", "variant_a", "variant_b"];
    let conversions = vec![120, 135, 128];
    let impressions = vec![1000, 1000, 1000];
    
    // Build model dynamically
    let mut model = ModelFactory::builder()
        .param("global_conversion_rate", beta(1.0, 10.0)); // Weak prior
    
    // Add a parameter for each variant
    for (i, variant) in variants.iter().enumerate() {
        model = model
            .param(format!("{}_rate", variant), beta(1.0, 1.0))
            .observe(
                format!("{}_conversions", variant),
                binomial(impressions[i], variant_rate),
                conversions[i] as f64,
            );
    }
    
    let compiled = model.build().unwrap();
    let posterior = compiled.infer().unwrap();
    
    // Compare conversion rates
    for variant in &variants {
        let rate = posterior.mean(&format!("{}_rate", variant)).unwrap();
        println!("{} conversion rate: {:.2%}", variant, rate);
        assert!(rate > 0.0 && rate < 1.0);
    }
}

/// Test combining derived and built models
#[test]
fn test_hierarchical_model_composition() {
    // Component model using derive
    #[derive(Model, Debug)]
    struct ServerModel {
        #[param(prior = "gamma(5.0, 0.1)")]
        latency: PositiveReal<SimpleBackend>,
        
        #[param(prior = "beta(0.99, 0.01)")]
        uptime: Probability<SimpleBackend>,
    }
    
    // System model using builder that incorporates server models
    let system_model = ModelFactory::builder()
        .param("system_reliability", beta(0.95, 0.05))
        // Simplified: just add server parameters
        .param("server_1_reliability", beta(0.99, 0.01))
        .param("server_2_reliability", beta(0.99, 0.01))
        .param("server_3_reliability", beta(0.99, 0.01))
        .param("load_balancer_efficiency", beta(0.9, 0.1))
        .build()
        .unwrap();
    
    assert!(system_model.validate().is_ok());
}

/// Test model with plates for repeated measurements
#[test]
fn test_sensor_network_model() {
    // Model for a network of temperature sensors
    let num_sensors = 20;
    let num_readings = 100;
    
    let model = ModelFactory::builder()
        .param("true_temperature", normal(20.0, 2.0))
        .param("measurement_noise", gamma(2.0, 1.0))
        .plate("sensors", num_sensors, |s| {
            s.param(format!("sensor_{}_bias", s.index), normal(0.0, 0.5))
        })
        .build()
        .unwrap();
    
    // This would run inference to calibrate sensors
    // let posterior = model.infer().unwrap();
}

/// Test error handling and helpful messages
#[test]
fn test_error_messages() {
    // Invalid prior parameters
    let result = ModelFactory::builder()
        .param("rate", gamma(-1.0, 1.0))
        .build();
    
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(err.to_string().contains("positive"));
    assert!(err.to_string().contains("gamma(1.0, 1.0)"));
}

// Helper function for simulation
fn simulated_reading() -> f64 {
    20.0 + rand::random::<f64>() * 2.0 - 1.0
}