//! Integration tests for the forward sampling API using the mathematical framework.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_forward::{ForwardConfig, ForwardError, forward, sample_prior};
use aleator_model::{Context, ContextError, Program};
use approx::assert_abs_diff_eq;

// Simple model that samples from a normal distribution
#[derive(Clone)]
struct NormalModel {
    mean: f64,
    std: f64,
}

impl Program<f64> for NormalModel {
    type Output = f64;

    fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
        use aleator_distributions::Normal;

        // Now we can create and use distributions with f64
        let dist = Normal::new(self.mean, self.std);
        ctx.sample(&dist)
    }
}

#[test]
fn test_forward_simple_model() {
    let model = NormalModel { mean: 5.0, std: 2.0 };
    let config = ForwardConfig::new(1000).with_seed(42);
    let result = forward(model, config).unwrap();

    assert_eq!(result.samples.len(), 1000);

    // Check mean is approximately correct (should be close to 5.0)
    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert_abs_diff_eq!(mean, 5.0, epsilon = 0.3);

    // Check standard deviation is approximately correct
    let variance: f64 = result.samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / result.samples.len() as f64;
    let std = variance.sqrt();
    assert_abs_diff_eq!(std, 2.0, epsilon = 0.3);
}

// Model with observations
struct ObservedModel;

impl Program<f64> for ObservedModel {
    type Output = f64;

    fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
        use aleator_distributions::{Bernoulli, Beta};

        // Sample parameter from Beta prior
        let theta = ctx.sample(&Beta::new(2.0, 2.0))?;

        // Observe some data
        ctx.observe(&Bernoulli::new(theta), 1.0)?; // true
        ctx.observe(&Bernoulli::new(theta), 1.0)?; // true
        ctx.observe(&Bernoulli::new(theta), 0.0)?; // false

        Ok(theta)
    }
}

#[test]
fn test_forward_with_observations() {
    let model = ObservedModel;
    let config = ForwardConfig::new(100);
    let result = forward(model, config).unwrap();

    assert_eq!(result.samples.len(), 100);

    // All samples should be in [0, 1] for beta distribution
    for &sample in &result.samples {
        assert!((0.0..=1.0).contains(&sample));
    }
}

// Simple uniform model
struct UniformModel;

impl Program<f64> for UniformModel {
    type Output = f64;

    fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
        use aleator_distributions::Uniform;

        let dist = Uniform::new(0.0, 1.0);
        ctx.sample(&dist)
    }
}

#[test]
fn test_forward_default_config() {
    let model = UniformModel;
    let result = forward(model, ForwardConfig::default()).unwrap();

    // Default is 1000 samples
    assert_eq!(result.samples.len(), 1000);
}

// Failing model for error testing
struct FailingModel;

impl Program<f64> for FailingModel {
    type Output = f64;

    fn run<C: Context<Float = f64>>(&self, _ctx: &mut C) -> Result<f64, ContextError> {
        Err(ContextError::Custom("Test error".to_string()))
    }
}

#[test]
fn test_forward_error_propagation() {
    let model = FailingModel;
    let config = ForwardConfig::new(10);
    let result = forward(model, config);

    assert!(result.is_err());
    match result.unwrap_err() {
        ForwardError::ProgramExecution(err) => {
            assert_eq!(err.context, "Failed to run forward sampling");
        }
        _ => panic!("Expected ProgramExecution error"),
    }
}

#[test]
fn test_forward_deterministic_seeding() {
    let model = NormalModel { mean: 0.0, std: 1.0 };
    let config = ForwardConfig::new(100).with_seed(999);

    let result1 = forward(model.clone(), config).unwrap();
    let result2 = forward(model, config).unwrap();

    // Results should be identical with same seed
    assert_eq!(result1.samples.len(), result2.samples.len());
    for (s1, s2) in result1.samples.iter().zip(result2.samples.iter()) {
        assert!((s1 - s2).abs() <= f64::EPSILON);
    }
}

// Hierarchical model
struct HierarchicalModel;

impl Program<f64> for HierarchicalModel {
    type Output = f64;

    fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
        use aleator_distributions::Normal;

        // Hierarchical model: sample group mean, then individual values
        let mu_group = ctx.sample_named("mu_group", &Normal::new(0.0, 10.0))?;
        let sigma_group = ctx.sample_named("sigma_group", &Normal::new(1.0, 0.5))?;

        // Sample individual value from group distribution
        let x = ctx.sample(&Normal::new(mu_group, sigma_group.abs()))?;

        Ok(x)
    }
}

#[test]
fn test_forward_hierarchical_model() {
    let model = HierarchicalModel;
    let config = ForwardConfig::new(500).with_seed(123);
    let result = forward(model, config).unwrap();

    assert_eq!(result.samples.len(), 500);

    // All samples should be finite
    for &sample in &result.samples {
        assert!(sample.is_finite());
    }
}

#[test]
fn test_forward_performance_metrics() {
    let model = NormalModel { mean: 0.0, std: 1.0 };
    let config = ForwardConfig::new(10_000);
    let result = forward(model, config).unwrap();

    // Should have performance metrics
    assert!(result.elapsed_secs > 0.0);
    assert!(result.diagnostics.samples_per_sec > 0.0);

    // For simple models, should achieve good throughput
    assert!(result.diagnostics.samples_per_sec > 100_000.0);
}

#[test]
fn test_sample_prior_convenience() {
    let model = NormalModel { mean: 5.0, std: 1.0 };
    let sample = sample_prior(model).unwrap();

    assert!(sample.is_finite());
    // Should be roughly around 5.0, but allow for natural variation
    assert!(
        (sample - 5.0).abs() < 5.0,
        "Sample {sample} too far from expected mean 5.0"
    );
}

// Conditional model testing branching logic
struct ConditionalModel;

impl Program<f64> for ConditionalModel {
    type Output = f64;

    fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
        use aleator_distributions::{Bernoulli, Normal, Uniform};

        // Sample a binary switch
        let switch = ctx.sample(&Bernoulli::new(0.7))?;

        // Conditional sampling based on switch
        let value = if switch > 0.5 {
            // If true, sample from Normal
            ctx.sample(&Normal::new(1.0, 0.5))?
        } else {
            // If false, sample from Uniform
            ctx.sample(&Uniform::new(-1.0, 0.0))?
        };

        Ok(value)
    }
}

#[test]
fn test_conditional_sampling() {
    let model = ConditionalModel;
    let config = ForwardConfig::new(1000).with_seed(42);
    let result = forward(model, config).unwrap();

    // With 70% probability we sample from Normal(1.0, 0.5)
    // With 30% probability we sample from Uniform(-1.0, 0.0)
    // So mean should be around 0.7 * 1.0 + 0.3 * (-0.5) = 0.55
    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert_abs_diff_eq!(mean, 0.55, epsilon = 0.1);

    // Check that we have values from both branches
    let positive_count = result.samples.iter().filter(|&&x| x > 0.0).count();
    let negative_count = result.samples.iter().filter(|&&x| x < 0.0).count();
    assert!(positive_count > 500); // Should be around 700
    assert!(negative_count > 200); // Should be around 300
}

struct InterventionModel;

impl Program<f64> for InterventionModel {
    type Output = f64;

    fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
        use aleator_distributions::Normal;

        // Sample mu from wide prior
        let mu = ctx.sample_named("mu", &Normal::new(0.0, 10.0))?;

        // Sample x conditioned on mu
        let x = ctx.sample_named("x", &Normal::new(mu, 1.0))?;

        Ok(x)
    }
}

#[test]
fn test_basic_forward_sampling() {
    let model = InterventionModel;
    let config = ForwardConfig::new(100).with_seed(42);
    let result = forward(model, config).unwrap();

    // x is sampled from Normal(mu, 1) where mu ~ Normal(0, 10)
    // This creates a hierarchical model with higher variance
    let mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert!(mean.abs() < 3.0, "Mean {mean} should be close to 0.0");

    // Variance should be larger due to hierarchical structure
    let variance: f64 = result.samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / result.samples.len() as f64;
    assert!(variance > 1.0, "Variance should be > 1 due to hierarchical structure");
}
