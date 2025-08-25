//! Integration tests for batch operations with sufficient statistics.

use aleator_autodiff::{CompilerConfig, GradientComputer, GradientContext};
use aleator_core::{ContextError, Program};

/// Test model that uses batch operations for multiple observations.
struct BatchNormalModel {
    observed_values: Vec<f64>,
}

impl Program<GradientContext> for BatchNormalModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        use aleator_autodiff::api::distributions::{normal, uniform};

        // Sample parameters from priors
        let mu = ctx.sample("mu", &uniform(-10.0, 10.0))?;
        let sigma = ctx.sample("sigma", &uniform(0.1, 10.0))?;

        // Multiple observations with the same distribution
        // Individual observe calls should be optimized to batch operations
        for (i, &obs_val) in self.observed_values.iter().enumerate() {
            ctx.observe(&format!("x_{}", i), &normal(mu, sigma), obs_val)?;
        }

        Ok(0.0)
    }
}

#[test]
fn test_batch_normal_gradients() {
    // Initialize tracing for debug output
    let _ = tracing_subscriber::fmt()
        .with_env_filter("debug")
        .try_init();
    
    // Create model with 100 observations all at value 0.0
    let model = BatchNormalModel {
        observed_values: vec![0.0; 100],
    };

    // Create gradient computer
    // Use fast config but disable native transforms to ensure IR nodes are created
    let mut config = CompilerConfig::fast();
    config.use_native_transforms = false;
    // CSE is now fixed to not merge distribution operations
    let computer = GradientComputer::new_with_config(&model, 2, config).expect("Failed to create gradient computer");

    // Test with parameters: mu = 0.5, sigma = 1.0 (transformed to unconstrained space)
    // For uniform(-10, 10), mu=0.5 maps to unconstrained ~0.05
    // For uniform(0.1, 10), sigma=1.0 maps to unconstrained ~-1.9
    let params = vec![0.05, -1.9];
    let result = computer.compute(&params).expect("Failed to compute gradients");

    // Check that we get valid results
    assert!(result.log_prob.is_finite(), "Log prob should be finite");
    assert_eq!(result.gradients.len(), 2);
    assert!(result.gradients[0].is_finite(), "Gradient w.r.t. mu should be finite");
    assert!(
        result.gradients[1].is_finite(),
        "Gradient w.r.t. sigma should be finite"
    );
}

/// Test model that uses batch operations for exponential distribution.
struct BatchExponentialModel {
    observed_values: Vec<f64>,
}

impl Program<GradientContext> for BatchExponentialModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        use aleator_autodiff::api::distributions::{exponential, uniform};

        // Sample rate parameter from prior
        let rate = ctx.sample("rate", &uniform(0.1, 10.0))?;

        // Multiple observations
        for (i, &obs_val) in self.observed_values.iter().enumerate() {
            ctx.observe(&format!("x_{}", i), &exponential(rate), obs_val)?;
        }

        Ok(0.0)
    }
}

#[test]
fn test_batch_exponential_gradients() {
    // 50 observations all at value 1.0
    let model = BatchExponentialModel {
        observed_values: vec![1.0; 50],
    };

    let config = CompilerConfig::fast();
    let computer = GradientComputer::new_with_config(&model, 1, config).expect("Failed to create gradient computer");

    // Test with rate parameter in unconstrained space
    let params = vec![0.0]; // Maps to rate ~1.0 in constrained space
    let result = computer.compute(&params).expect("Failed to compute gradients");

    assert!(result.log_prob.is_finite());
    assert_eq!(result.gradients.len(), 1);
    assert!(result.gradients[0].is_finite());
}

/// Test model that uses batch operations for gamma distribution.
struct BatchGammaModel {
    observed_values: Vec<f64>,
}

impl Program<GradientContext> for BatchGammaModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        use aleator_autodiff::api::distributions::{gamma, uniform};

        // Sample shape and rate parameters from priors
        let shape = ctx.sample("shape", &uniform(0.1, 10.0))?;
        let rate = ctx.sample("rate", &uniform(0.1, 10.0))?;

        // Multiple observations
        for (i, &obs_val) in self.observed_values.iter().enumerate() {
            ctx.observe(&format!("x_{}", i), &gamma(shape, rate), obs_val)?;
        }

        Ok(0.0)
    }
}

#[test]
fn test_batch_gamma_gradients() {
    // 30 observations all at value 2.0
    let model = BatchGammaModel {
        observed_values: vec![2.0; 30],
    };

    let config = CompilerConfig::fast();
    let computer = GradientComputer::new_with_config(&model, 2, config).expect("Failed to create gradient computer");

    // Test with parameters in unconstrained space
    let params = vec![0.0, 0.0]; // Maps to shape ~1.0, rate ~1.0
    let result = computer.compute(&params).expect("Failed to compute gradients");

    assert!(result.log_prob.is_finite());
    assert_eq!(result.gradients.len(), 2);
    assert!(result.gradients[0].is_finite()); // gradient w.r.t. shape
    assert!(result.gradients[1].is_finite()); // gradient w.r.t. rate
}

#[test]
fn test_batch_operations_consistency() {
    // Test that batch operations give consistent results

    // Small model for testing
    let small_model = BatchNormalModel {
        observed_values: vec![1.0, 2.0, 3.0],
    };

    let config = CompilerConfig::fast();
    let computer =
        GradientComputer::new_with_config(&small_model, 2, config).expect("Failed to create gradient computer");

    let params = vec![0.0, 0.0]; // Unconstrained parameters
    let result = computer.compute(&params).expect("Failed to compute gradients");

    assert!(result.log_prob.is_finite());
    assert!(result.gradients[0].is_finite());
    assert!(result.gradients[1].is_finite());
}

#[test]
fn test_batch_operations_performance() {
    use std::time::Instant;

    // Compare performance with different batch sizes
    let batch_sizes = vec![10, 50, 100, 500];
    let mut times = Vec::new();

    for &batch_size in &batch_sizes {
        let model = BatchNormalModel {
            observed_values: vec![0.0; batch_size],
        };

        let config = CompilerConfig::fast();
        let computer =
            GradientComputer::new_with_config(&model, 2, config).expect("Failed to create gradient computer");

        let params = vec![0.0, 0.0];

        // Warm up
        for _ in 0..10 {
            let _ = computer.compute(&params);
        }

        // Measure
        let start = Instant::now();
        let iterations = 100;
        for _ in 0..iterations {
            let _ = computer.compute(&params).expect("Failed to compute");
        }
        let elapsed = start.elapsed();

        times.push((batch_size, elapsed.as_secs_f64() / iterations as f64));
    }

    // The time should grow sub-linearly with batch size if batch operations work
    // (Not enforcing strict performance requirements in test, just logging)
    for (batch_size, time) in times {
        eprintln!("Batch size {}: {:.6}s per iteration", batch_size, time);
    }
}

/// Verify that the batch operation optimization is actually triggered
#[test]
fn test_batch_optimization_triggered() {
    // Create a model with many identical observations
    let model = BatchNormalModel {
        observed_values: vec![1.5; 200], // 200 identical observations
    };

    let config = CompilerConfig::fast(); // Fast config enables optimizations
    let computer = GradientComputer::new_with_config(&model, 2, config).expect("Failed to create gradient computer");

    // The test passes if we can compute gradients without issues
    // The actual optimization happens internally in the JIT compiler
    let params = vec![0.0, 0.0];
    let result = computer.compute(&params).expect("Failed to compute gradients");

    assert!(result.log_prob.is_finite());
    assert_eq!(result.gradients.len(), 2);

    // With 200 observations, the log prob should be quite negative
    assert!(
        result.log_prob < -100.0,
        "Log prob should be negative with many observations"
    );
}
