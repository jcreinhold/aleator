# aleator-smc

Sequential Monte Carlo (particle filter) implementation for time series and state-space models.

## What This Crate Provides

SMC is a family of algorithms for sequential Bayesian inference. This implementation provides:

- Bootstrap particle filter with multiple resampling strategies
- Support for dynamic and variable-dimension models
- Memory-efficient particle storage
- Marginal likelihood estimation
- Online/streaming inference capabilities

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-smc = "0.1"
```

Basic state-space model:

```rust
use aleator_smc::{SMC, SMCConfig};
use aleator_core::{Context, distributions::*};

// Define a simple tracking model
let smc = SMC::new();

let result = smc.run(
    |ctx, obs, prev_state, t| {
        // State transition
        let state = if t == 0 {
            ctx.sample(auto(), &normal(0.0, 1.0))?  // Initial state
        } else {
            let prev = prev_state.unwrap();
            ctx.sample(auto(), &normal(0.99 * prev, 0.1))?  // AR(1) dynamics
        };

        // Observation model
        ctx.observe(auto(), &normal(state, 0.5), *obs)?;

        Ok(state)
    },
    &observations,
    &SMCConfig::default().particles(1000)
)?;

// Analyze results
println!("Final state estimate: {:.3}", result.final_state_mean());
println!("Log marginal likelihood: {:.3}", result.log_marginal_likelihood);
```

## How SMC Works

### Particle Representation

SMC approximates the posterior distribution using weighted particles:

```
π(x₀:t | y₁:t) ≈ Σᵢ wᵢ δ(x - xᵢ)
```

Where:

- `xᵢ` are particle states
- `wᵢ` are normalized weights
- `δ` is the Dirac delta function

### Bootstrap Filter Algorithm

At each time step:

1. **Predict**: Sample new states from transition model
2. **Update**: Weight particles by observation likelihood
3. **Resample**: (Optional) Resample when effective sample size is low

The bootstrap filter uses the transition model as the proposal distribution, simplifying implementation while maintaining good performance for many models.

## Configuration

### Basic Configuration

```rust
let config = SMCConfig::default()
    .particles(1000)           // Number of particles
    .resampling_threshold(0.5)  // ESS threshold (fraction of N)
    .seed(Some(42));            // Reproducible results
```

### Resampling Strategies

Choose the resampling algorithm:

```rust
use aleator_smc::ResamplingStrategy;

let config = SMCConfig::default()
    .resampling_strategy(ResamplingStrategy::Systematic);  // Default

// Available strategies:
// - Systematic: Low variance, O(N) time
// - Stratified: Independent within strata
// - Multinomial: Baseline method
// - Residual: Preserves high-weight particles
```

## Model Types

### Fixed-Dimension Models

Standard state-space models with constant dimension:

```rust
fn tracking_model(
    ctx: &mut Context,
    observation: &f64,
    prev_state: Option<&Vec<f64>>,
    t: usize,
) -> Result<Vec<f64>> {
    let state = if t == 0 {
        // Initial state distribution
        vec![
            ctx.sample("x", &normal(0.0, 1.0))?,
            ctx.sample("v", &normal(0.0, 0.1))?,
        ]
    } else {
        let prev = prev_state.unwrap();
        // State transition
        vec![
            ctx.sample("x", &normal(prev[0] + prev[1], 0.1))?,
            ctx.sample("v", &normal(prev[1], 0.01))?,
        ]
    };

    // Observation model
    ctx.observe("obs", &normal(state[0], 0.5), *observation)?;

    Ok(state)
}
```

### Variable-Dimension Models

Models where state dimension changes over time:

```rust
fn multi_target_tracking(
    ctx: &mut Context,
    detections: &Vec<Detection>,
    prev_targets: Option<&Vec<Target>>,
    t: usize,
) -> Result<Vec<Target>> {
    let mut targets = Vec::new();

    for (i, detection) in detections.iter().enumerate() {
        // Each target has position and velocity
        let position = ctx.sample(auto_indexed(i), &normal(detection.position, 1.0))?;

        let velocity = if let Some(prev) = prev_targets.and_then(|p| p.get(i)) {
            // Existing target
            ctx.sample(auto_indexed(i + 1000), &normal(prev.velocity, 0.1))?
        } else {
            // New target
            ctx.sample(auto_indexed(i + 1000), &normal(0.0, 0.5))?
        };

        targets.push(Target { position, velocity });
    }

    Ok(targets)
}
```

## Working with Results

The `SMCResult` provides comprehensive analysis:

```rust
// State estimates
let final_mean = result.final_state_mean();
let final_std = result.final_state_std();

// Particle cloud at each time
for (t, particles) in result.particle_history.iter().enumerate() {
    println!("Time {}: mean={:.3}, ESS={:.1}",
             t, particles.mean(), particles.ess());
}

// Model evidence
let log_ml = result.log_marginal_likelihood;
println!("Log marginal likelihood: {:.3}", log_ml);

// Resampling statistics
for step in &result.resampling_history {
    if step.resampled {
        println!("Resampled at t={}, ESS before={:.1}",
                 step.time, step.ess_before);
    }
}
```

## Streaming Inference

For real-time applications:

```rust
use aleator_smc::StreamingSMC;

let mut smc = StreamingSMC::new(config)?;

// Process observations as they arrive
for (t, observation) in sensor_stream.enumerate() {
    let step = smc.step(model, &observation)?;

    // Access current state estimate
    let state_estimate = step.weighted_mean();

    // Check particle degeneracy
    if step.ess < 0.3 * config.particles as f64 {
        println!("Warning: Low ESS at time {}", t);
    }

    // Early stopping if needed
    if converged(&state_estimate) {
        break;
    }
}

// Final results
let result = smc.finalize();
```

## Performance Optimizations

### Memory Layout

The implementation uses cache-friendly data structures:

- **Structure-of-Arrays**: Weights stored contiguously for vectorization
- **Compact traces**: 16 bytes per random variable (80% reduction)
- **In-place resampling**: Minimizes allocations

### Numerical Stability

All computations use log-space arithmetic:

```rust
// Weight normalization in log space
let log_sum = log_sum_exp(&log_weights);
for w in &mut log_weights {
    *w -= log_sum;
}

// ESS without exponentials
let ess = effective_sample_size_log(&log_weights);
```

### Parallel Particle Updates

Enable parallel execution for independent particles:

```rust
let config = SMCConfig::default()
    .particles(10000)
    .parallel(true)
    .num_threads(8);
```

## Effective Sample Size (ESS)

ESS measures particle diversity:

```
ESS = 1 / Σᵢ wᵢ²
```

Interpretation:

- ESS ≈ N: Weights nearly uniform (good)
- ESS << N: Few particles dominate (degenerate)
- Resampling triggered when ESS < τN (typically τ = 0.5)

## Marginal Likelihood

SMC provides unbiased estimates of the marginal likelihood:

```
p(y₁:T) = p(y₁) ∏ₜ p(yₜ | y₁:t-1)
```

This is useful for:

- Model comparison
- Parameter learning
- Online change detection

## Common Applications

### Tracking

```rust
// Kalman filter approximation for nonlinear systems
let result = smc.run(
    |ctx, obs, prev, t| {
        // Nonlinear dynamics
        let state = f(prev, ctx)?;
        // Nonlinear observation
        let predicted = h(state);
        ctx.observe("y", &normal(predicted, R), obs)?;
        Ok(state)
    },
    &observations,
    &config
)?;
```

### Time Series Analysis

```rust
// Stochastic volatility model
let result = smc.run(
    |ctx, return_val, prev_vol, t| {
        // Volatility evolution
        let log_vol = if t == 0 {
            ctx.sample("log_vol", &normal(0.0, 1.0))?
        } else {
            ctx.sample("log_vol", &normal(0.95 * prev_vol.unwrap(), 0.1))?
        };

        // Observed returns
        let vol = log_vol.exp();
        ctx.observe("return", &normal(0.0, vol), *return_val)?;

        Ok(log_vol)
    },
    &returns,
    &config
)?;
```

### Online Learning

```rust
// Adaptive parameter estimation
let mut param_estimate = initial_guess;

for (t, data) in stream.enumerate() {
    let step = smc.step(
        |ctx, obs, prev, t| {
            // Use current parameter estimate
            model_with_params(ctx, obs, prev, t, param_estimate)
        },
        &data
    )?;

    // Update parameter estimate
    param_estimate = update_params(param_estimate, &step);
}
```

## Diagnostics

Monitor algorithm health:

```rust
// Check for degeneracy
if result.min_ess() < 0.1 * config.particles as f64 {
    println!("Severe degeneracy detected");
}

// Resampling frequency
let resample_rate = result.resampling_history.iter()
    .filter(|s| s.resampled)
    .count() as f64 / result.num_steps() as f64;

if resample_rate > 0.9 {
    println!("Consider increasing particles or adjusting model");
}
```

## See Also

- [aleator-mcmc](../aleator-mcmc) - MCMC methods
- [aleator-distributions](../aleator-distributions) - Core distributions
- [Examples](examples/) - Complete SMC examples
