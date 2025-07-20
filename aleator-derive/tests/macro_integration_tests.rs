//! Tests for aleator-derive macros with unified tensor backend
//!
//! These tests ensure that the derive macros work correctly with
//! the new ComputeBackend trait and unified tensor architecture.
//!
//! NOTE: Some tests may fail due to macro not being updated yet
//! for the unified backend. These tests serve as specifications
//! for what should work once the macro is updated.

use aleator_derive::Model;
use aleator_core::backend::{ComputeBackend, NativeBackend};
use aleator_core::distributions::*;
use aleator_core::prelude::*;
use rand::thread_rng;

// This is what we expect to work once the macro is updated
#[derive(Model)]
struct SimpleModel {
    #[param(prior = "normal(0.0, 1.0)")]
    mean: f64,
    
    #[param(prior = "gamma(2.0, 1.0)")]
    precision: f64,
    
    #[data]
    observations: Vec<f64>,
}

#[test]
fn test_simple_model_generation() {
    // Test that the macro generates the expected methods
    
    // Test param_names method
    let param_names = SimpleModel::param_names();
    assert_eq!(param_names, &["mean", "precision"]);
    
    // Test param_priors method
    let priors = SimpleModel::param_priors();
    assert_eq!(priors.get("mean"), Some(&"normal(0.0, 1.0)"));
    assert_eq!(priors.get("precision"), Some(&"gamma(2.0, 1.0)"));
    
    // Test Default implementation
    let _default_model = SimpleModel::default();
}

// Manual test of what the macro should generate
#[test]
fn test_manual_model_implementation() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = thread_rng();
    
    // Manual implementation of what the macro should generate
    struct ManualModel {
        mean: f64,
        precision: f64,
        observations: Vec<f64>,
    }
    
    impl ManualModel {
        fn sample<R: rand::Rng>(backend: &NativeBackend<f64>, rng: &mut R) -> Self {
            let normal_dist = normal(backend, 0.0, 1.0);
            let gamma_dist = gamma(backend, 2.0, 1.0);
            
            Self {
                mean: normal_dist.sample(rng).as_scalar(),
                precision: gamma_dist.sample(rng).as_scalar(),
                observations: Vec::new(),
            }
        }
        
        fn log_prob(&self, backend: &NativeBackend<f64>) -> f64 {
            let normal_dist = normal(backend, 0.0, 1.0);
            let gamma_dist = gamma(backend, 2.0, 1.0);
            
            let mean_tensor = backend.scalar(self.mean);
            let precision_tensor = backend.scalar(self.precision);
            
            let mean_log_prob = normal_dist.log_prob(&mean_tensor);
            let precision_log_prob = gamma_dist.log_prob(&precision_tensor);
            
            mean_log_prob.as_scalar() + precision_log_prob.as_scalar()
        }
    }
    
    // Test the manual implementation
    let model = ManualModel::sample(&backend, &mut rng);
    assert!(model.mean.is_finite());
    assert!(model.precision > 0.0);
    
    let log_prob = model.log_prob(&backend);
    assert!(log_prob.is_finite());
}

#[derive(Model)]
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

#[test]
fn test_complex_model_metadata() {
    // Test metadata methods work for complex models
    let param_names = BayesianLinearRegression::param_names();
    assert_eq!(param_names, &["intercept", "slope", "noise"]);
    
    let priors = BayesianLinearRegression::param_priors();
    assert_eq!(priors.get("intercept"), Some(&"normal(0.0, 10.0)"));
    assert_eq!(priors.get("slope"), Some(&"normal(0.0, 10.0)"));
    assert_eq!(priors.get("noise"), Some(&"gamma(1.0, 1.0)"));
    
    // Data fields should not appear in parameter lists
    assert!(!param_names.contains(&"x_data"));
    assert!(!param_names.contains(&"y_data"));
}

#[test]
fn test_manual_complex_model() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = thread_rng();
    
    // Manual implementation of complex model
    struct ManualLinearRegression {
        intercept: f64,
        slope: f64,
        noise: f64,
        x_data: Vec<f64>,
        y_data: Vec<f64>,
    }
    
    impl ManualLinearRegression {
        fn sample<R: rand::Rng>(backend: &NativeBackend<f64>, rng: &mut R) -> Self {
            let normal_wide = normal(backend, 0.0, 10.0);
            let gamma_dist = gamma(backend, 1.0, 1.0);
            
            Self {
                intercept: normal_wide.sample(rng).as_scalar(),
                slope: normal_wide.sample(rng).as_scalar(),
                noise: gamma_dist.sample(rng).as_scalar(),
                x_data: vec![1.0, 2.0, 3.0, 4.0],
                y_data: vec![3.1, 4.9, 7.2, 9.0],
            }
        }
        
        fn log_prob(&self, backend: &NativeBackend<f64>) -> f64 {
            let normal_wide = normal(backend, 0.0, 10.0);
            let gamma_dist = gamma(backend, 1.0, 1.0);
            
            let intercept_tensor = backend.scalar(self.intercept);
            let slope_tensor = backend.scalar(self.slope);
            let noise_tensor = backend.scalar(self.noise);
            
            let intercept_log_prob = normal_wide.log_prob(&intercept_tensor);
            let slope_log_prob = normal_wide.log_prob(&slope_tensor);
            let noise_log_prob = gamma_dist.log_prob(&noise_tensor);
            
            // Add likelihood for observations
            let mut total_log_prob = intercept_log_prob.as_scalar() 
                + slope_log_prob.as_scalar() 
                + noise_log_prob.as_scalar();
            
            for (x, y) in self.x_data.iter().zip(&self.y_data) {
                let predicted = self.intercept + self.slope * x;
                let likelihood = normal(backend, predicted, self.noise);
                let y_tensor = backend.scalar(*y);
                total_log_prob += likelihood.log_prob(&y_tensor).as_scalar();
            }
            
            total_log_prob
        }
    }
    
    // Test manual implementation
    let model = ManualLinearRegression::sample(&backend, &mut rng);
    assert!(model.intercept.is_finite());
    assert!(model.slope.is_finite());
    assert!(model.noise > 0.0);
    
    let log_prob = model.log_prob(&backend);
    assert!(log_prob.is_finite());
}

#[derive(Model)]
struct HierarchicalModel {
    #[param(prior = "normal(0.0, 5.0)")]
    global_mean: f64,
    
    #[param(prior = "gamma(1.0, 1.0)")]
    global_precision: f64,
    
    #[data]
    group_observations: Vec<Vec<f64>>,
}

#[test]
fn test_hierarchical_model_metadata() {
    let param_names = HierarchicalModel::param_names();
    assert_eq!(param_names, &["global_mean", "global_precision"]);
    
    let priors = HierarchicalModel::param_priors();
    assert_eq!(priors.get("global_mean"), Some(&"normal(0.0, 5.0)"));
    assert_eq!(priors.get("global_precision"), Some(&"gamma(1.0, 1.0)"));
}

#[test]
fn test_model_default_implementation() {
    // Test that Default is generated correctly
    let simple_default = SimpleModel::default();
    assert_eq!(simple_default.mean, 0.0);
    assert_eq!(simple_default.precision, 0.0);
    assert!(simple_default.observations.is_empty());
    
    let linear_default = BayesianLinearRegression::default();
    assert_eq!(linear_default.intercept, 0.0);
    assert_eq!(linear_default.slope, 0.0);
    assert_eq!(linear_default.noise, 0.0);
    assert!(linear_default.x_data.is_empty());
    assert!(linear_default.y_data.is_empty());
}

// Test edge cases and error conditions
#[test]
fn test_model_with_extreme_parameters() {
    // Test models with edge case parameter values
    let backend = NativeBackend::<f64>::new();
    let mut rng = thread_rng();
    
    struct ExtremeModel {
        tiny_variance: f64,
        large_mean: f64,
    }
    
    impl ExtremeModel {
        fn sample<R: rand::Rng>(backend: &NativeBackend<f64>, rng: &mut R) -> Self {
            let tiny_normal = normal(backend, 0.0, 1e-6);
            let large_normal = normal(backend, 1e6, 1e3);
            
            Self {
                tiny_variance: tiny_normal.sample(rng).as_scalar(),
                large_mean: large_normal.sample(rng).as_scalar(),
            }
        }
        
        fn log_prob(&self, backend: &NativeBackend<f64>) -> f64 {
            let tiny_normal = normal(backend, 0.0, 1e-6);
            let large_normal = normal(backend, 1e6, 1e3);
            
            let tiny_tensor = backend.scalar(self.tiny_variance);
            let large_tensor = backend.scalar(self.large_mean);
            
            tiny_normal.log_prob(&tiny_tensor).as_scalar() +
            large_normal.log_prob(&large_tensor).as_scalar()
        }
    }
    
    let model = ExtremeModel::sample(&backend, &mut rng);
    assert!(model.tiny_variance.abs() < 1e-3); // Should be very small
    assert!(model.large_mean.abs() > 1e3); // Should be large
    
    let log_prob = model.log_prob(&backend);
    assert!(log_prob.is_finite());
}

#[test]
fn test_distribution_consistency_in_models() {
    let backend = NativeBackend::<f64>::new();
    
    // Test that the same distribution specification gives same results
    struct ConsistentModel {
        param1: f64,
        param2: f64,
    }
    
    impl ConsistentModel {
        fn create_normal_dist(backend: &NativeBackend<f64>) -> Normal<NativeBackend<f64>> {
            normal(backend, 5.0, 2.0)
        }
        
        fn log_prob(&self, backend: &NativeBackend<f64>) -> f64 {
            let dist1 = Self::create_normal_dist(backend);
            let dist2 = Self::create_normal_dist(backend);
            
            let param1_tensor = backend.scalar(self.param1);
            let param2_tensor = backend.scalar(self.param2);
            
            let log_prob1 = dist1.log_prob(&param1_tensor);
            let log_prob2 = dist2.log_prob(&param2_tensor);
            
            log_prob1.as_scalar() + log_prob2.as_scalar()
        }
    }
    
    let model = ConsistentModel {
        param1: 5.0,
        param2: 5.0,
    };
    
    let log_prob = model.log_prob(&backend);
    assert!(log_prob.is_finite());
    
    // Both parameters have same value and same distribution, so should be symmetric
    let log_prob_components = {
        let dist = ConsistentModel::create_normal_dist(&backend);
        let param_tensor = backend.scalar(5.0);
        dist.log_prob(&param_tensor).as_scalar()
    };
    
    // Total should be twice the individual component
    assert!((log_prob - 2.0 * log_prob_components).abs() < 1e-10);
}

// Test that the macro handles various syntax patterns
#[test]
fn test_macro_syntax_variations() {
    // Different ways to specify the same distribution should work
    
    #[derive(Model)]
    #[allow(dead_code)]
    struct SyntaxTest1 {
        #[param(prior = "normal(0.0, 1.0)")]
        param1: f64,
    }
    
    #[derive(Model)]
    #[allow(dead_code)]
    struct SyntaxTest2 {
        #[param(prior = "beta(2.0, 3.0)")]
        param1: f64,
    }
    
    #[derive(Model)]
    #[allow(dead_code)]
    struct SyntaxTest3 {
        #[param(prior = "uniform(0.0, 1.0)")]
        param1: f64,
    }
    
    // These should all compile without error
    let _names1 = SyntaxTest1::param_names();
    let _names2 = SyntaxTest2::param_names();
    let _names3 = SyntaxTest3::param_names();
}