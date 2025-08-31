# aleator-forward

Forward sampling implementation for prior predictive sampling and simple Monte Carlo estimation.

## What This Crate Does

Forward sampling is the simplest inference method: repeatedly run your probabilistic program, sampling from prior distributions. This gives you samples from the prior predictive distribution, useful for:

- Prior predictive checks (do your priors make sense?)
- Simple Monte Carlo estimation
- Generating synthetic data
- Testing probabilistic programs

Unlike MCMC methods, forward sampling doesn't condition on observations - it just samples from the priors.

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-forward = "0.1"
```

Basic usage:

```rust
use aleator_forward::{ForwardSampling, ForwardSamplingConfig};
use aleator_core::{Context, auto};
use aleator_core::distributions::normal;

// Define a simple model
fn model(ctx: &mut Context) -> Result<f64> {
    let mu = ctx.sample(auto(), &normal(0.0, 10.0))?;
    let sigma = ctx.sample(auto(), &normal(1.0, 0.5))?;
    let value = ctx.sample(auto(), &normal(mu, sigma.abs()))?;
    Ok(value)
}

// Run forward sampling
let config = ForwardSamplingConfig::new(10_000);
let sampler = ForwardSampling::new(model, config)?;
let result = sampler.run()?;

println!("Generated {} samples", result.samples.len());
println!("Mean: {:.2}", result.mean());
println!("Std: {:.2}", result.std());
```

## Configuration

Control the sampling process:

```rust
use aleator_forward::ForwardSamplingConfig;

let config = ForwardSamplingConfig::new(10_000)
    .with_seed(Some(42))        // Reproducible sampling
    .with_parallel(true)        // Use multiple threads
    .with_num_threads(4);       // Specific thread count
```

## Working with Results

The result provides convenient analysis methods:

```rust
let result = sampler.run()?;

// Basic statistics
println!("Mean: {}", result.mean());
println!("Variance: {}", result.variance());
println!("Std deviation: {}", result.std());

// Quantiles
println!("Median: {}", result.median());
println!("95% CI: [{}, {}]", result.quantile(0.025), result.quantile(0.975));

// Access raw samples
for sample in &result.samples {
    // Process each sample
}

// Diagnostics
println!("Samples per second: {:.0}", result.diagnostics.samples_per_second);
```

## Prior Predictive Checks

Check if your priors produce reasonable data:

```rust
use aleator_forward::{ForwardSampling, ForwardSamplingConfig};
use aleator_core::{Context, auto};
use aleator_core::distributions::{beta, normal};

fn height_model(ctx: &mut Context) -> Result<f64> {
    // Prior for average height (in cm)
    let mean_height = ctx.sample(auto(), &normal(170.0, 20.0))?;

    // Prior for variation
    let std_height = ctx.sample(auto(), &normal(10.0, 5.0))?;

    // Sample a height
    ctx.sample(auto(), &normal(mean_height, std_height.abs()))
}

// Generate prior predictive samples
let config = ForwardSamplingConfig::new(1000);
let sampler = ForwardSampling::new(height_model, config)?;
let result = sampler.run()?;

// Check if priors are reasonable
let unreasonable = result.samples.iter()
    .filter(|&&h| h < 100.0 || h > 250.0)
    .count();

if unreasonable > 0 {
    println!("Warning: {}/{} samples outside reasonable range",
             unreasonable, result.samples.len());
    println!("Consider tightening priors");
}
```

## Monte Carlo Estimation

Estimate expectations via sampling:

```rust
use aleator_forward::{ForwardSampling, ForwardSamplingConfig};

// Estimate P(A > B) where A ~ Normal(5, 2), B ~ Normal(3, 1)
fn comparison_model(ctx: &mut Context) -> Result<f64> {
    let a = ctx.sample(auto(), &normal(5.0, 2.0))?;
    let b = ctx.sample(auto(), &normal(3.0, 1.0))?;
    Ok(if a > b { 1.0 } else { 0.0 })
}

let config = ForwardSamplingConfig::new(100_000);
let sampler = ForwardSampling::new(comparison_model, config)?;
let result = sampler.run()?;

let prob_a_greater = result.mean();  // Mean of 0/1 values = probability
println!("P(A > B) ≈ {:.3}", prob_a_greater);
```

## Performance

Forward sampling achieves high throughput for simple models:

- ~11M samples/second for basic models
- Linear scaling with model complexity
- Parallel execution for independent samples

The implementation optimizes for:

- Minimal allocation per sample
- Efficient RNG usage
- Cache-friendly memory access

## Comparison with Other Methods

### When to Use Forward Sampling

- **Prior predictive checks** - Understanding your priors
- **Simple expectations** - When you don't need to condition on data
- **Model testing** - Quick validation of model logic
- **Synthetic data generation** - Creating datasets

### When to Use MCMC Instead

- **Posterior inference** - When you have observations to condition on
- **Complex dependencies** - When parameters are highly correlated
- **Rare events** - When you need importance weighting

## Implementation Details

The crate provides a self-contained implementation with:

- `ForwardSamplingContext` - Lightweight context for tracking samples
- `ForwardSamplingConfig` - Configuration options
- `ForwardSamplingResult` - Results with built-in statistics
- `ForwardSamplingDiagnostics` - Performance metrics

The design follows the "vertical slice" architecture where this crate is completely independent of other inference methods.

## Error Handling

The sampler handles various error conditions:

```rust
use aleator_forward::ForwardSamplingError;

match sampler.run() {
    Ok(result) => println!("Success: {} samples", result.samples.len()),
    Err(ForwardSamplingError::InvalidConfiguration(msg)) => {
        println!("Configuration error: {}", msg);
    }
    Err(ForwardSamplingError::ExecutionFailed { sample_index, .. }) => {
        println!("Failed at sample {}", sample_index);
    }
    Err(e) => println!("Other error: {}", e),
}
```

## See Also

- [aleator-mcmc](../aleator-mcmc) - For posterior inference with MCMC
- [aleator-smc](../aleator-smc) - For sequential/online inference
- [aleator-distributions](../aleator-distributions) - Core distribution types
