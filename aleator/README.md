# aleator

The execution layer for probabilistic programming - contexts, traces, and inference.

## Purpose

This crate brings probability distributions to life through execution contexts and inference algorithms. It's where your probabilistic programs actually run.

## Core Components

### 🎯 Execution Context

The heart of any probabilistic program:

```rust
use aleator::{Context, normal, beta};

let mut ctx = Context::new();

// Sample from distributions
let temperature = ctx.sample("temp", &normal(20.0, 2.0))?;
let is_raining = ctx.sample("rain", &bernoulli(0.3))?;

// Condition on observations
ctx.observe("sensor", &normal(temperature, 0.1), 19.8)?;

// Get the execution trace
let trace = ctx.trace()?;
println!("Log probability: {}", trace.log_prob());
```

### 🔄 Inference Algorithms

Production-ready inference with clean APIs:

```rust
use aleator::inference::{metropolis_hastings, MHConfig};

// Define your model
fn coin_flip_model(ctx: &mut Context) -> Result<f64, ContextError> {
    let bias = ctx.sample("bias", &beta(1.0, 1.0))?;

    // Observe some flips
    for i in 0..10 {
        ctx.observe(("flip", i), &bernoulli(bias), 1.0)?;
    }

    Ok(bias)
}

// Run MCMC inference
let config = MHConfig::new()
    .with_samples(10_000)
    .with_warmup(1_000)
    .with_chains(4);

let result = metropolis_hastings(coin_flip_model, config)?;
println!("Posterior mean: {:.3}", result.mean("bias"));
```

### 📊 Forward Sampling

When you need samples from the prior:

```rust
use aleator::inference::{forward_sampling, InferenceConfig};

let samples = forward_sampling(
    |ctx| ctx.sample("x", &normal(0.0, 1.0)),
    &InferenceConfig::new(10_000)
)?;
```

## Key Features

### Efficient Trace Management

- Copy-on-write updates for performance
- Hierarchical addressing for complex models
- Fast trace replay for inference

### Parallel MCMC Chains

```rust
let config = MHConfig::new()
    .with_chains(8)  // Run 8 chains in parallel
    .with_samples(10_000);

let result = metropolis_hastings(model, config)?;

// Automatic convergence diagnostics
println!("R-hat: {:.3}", result.rhat("param"));
println!("ESS: {:.0}", result.ess("param"));
```

### Trace Replay

Deterministic execution for debugging and testing:

```rust
// First run
let mut ctx1 = Context::new();
model(&mut ctx1)?;
let trace1 = ctx1.trace()?;

// Replay with same random choices
let mut ctx2 = Context::new();
ctx2.set_replay_trace(trace1);
model(&mut ctx2)?;
// Same results!
```

## Design Philosophy

1. **Separation of Concerns**: Execution (this crate) vs Mathematics (aleator-core)
2. **Performance First**: Zero-cost abstractions where possible
3. **Inference Ready**: Built from the ground up for MCMC and other algorithms
4. **Debugging Friendly**: Clear traces, deterministic replay, good error messages

## Examples

### Hierarchical Model

```rust
use aleator::{gamma, normal, Context};

fn hierarchical_model(ctx: &mut Context) -> Result<(), ContextError> {
    // Global parameters
    let global_mean = ctx.sample("global_mean", &normal(0.0, 10.0))?;
    let global_precision = ctx.sample("global_precision", &gamma(1.0, 1.0))?;

    // Group-level parameters
    for group in 0..5 {
        let group_mean = ctx.sample(
            ("group_mean", group),
            &normal(global_mean, 1.0 / global_precision.sqrt()),
        )?;

        // Observations
        for obs in 0..20 {
            ctx.observe(
                ("obs", group, obs),
                &normal(group_mean, 1.0),
                data[group][obs],
            )?;
        }
    }

    Ok(())
}
```

### Custom Inference

```rust
use aleator::trace::ExecutionTrace;
use aleator::Context;

struct MyCustomSampler;

impl MyCustomSampler {
    fn step(&self, current: &ExecutionTrace) -> ExecutionTrace {
        // Your custom MCMC logic here
    }
}
```

## Performance Considerations

- **Address Caching**: Use static addresses when possible
- **Trace Cloning**: Minimal overhead with Arc-based sharing
- **Parallel Chains**: Near-linear speedup with multiple cores

## Dependencies

Core dependencies:

- `aleator-core` - Distribution implementations
- `fastrand` - Fast, simple RNG
- `rayon` - Parallel chain execution

The crate is designed to compile quickly and have minimal dependencies.
