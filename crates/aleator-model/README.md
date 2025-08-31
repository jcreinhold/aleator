# aleator-model

Core traits connecting probabilistic models with inference algorithms.

## What This Crate Provides

This crate defines the fundamental abstractions that enable Aleator's vertical slice architecture. It provides the `Program` trait for models, the `Context` trait for inference algorithms, and the minimal contract between them. These simple interfaces hide the complex mechanics of different inference methods.

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-model = "0.1"
```

Define a probabilistic model:

```rust
use aleator_model::{Context, ContextError, Program};
use aleator_distributions::{normal, Distribution};
use aleator_address::auto;

// Models are just functions
let model = |ctx: &mut impl Context| -> Result<f64, ContextError> {
    // Sample parameters
    let mu = ctx.sample(auto(), &normal(0.0, 10.0))?;
    let sigma = ctx.sample(auto(), &gamma(2.0, 2.0))?;

    // Condition on observations
    for &obs in &data {
        ctx.observe(auto(), &normal(mu, sigma), obs)?;
    }

    Ok(mu)
};

// Any inference algorithm can run this model
let result = mcmc.sample(model, config)?;
let result = smc.run(model, observations)?;
let result = forward.sample(model)?;
```

## Core Traits

### Program

The `Program` trait represents a probabilistic model:

```rust
pub trait Program<Ctx> {
    type Output;

    fn run(&self, ctx: &mut Ctx) -> Result<Self::Output, ContextError>;
}
```

Closures automatically implement `Program`, enabling the ergonomic function syntax.

### Context

The `Context` trait provides the interface for probabilistic operations:

```rust
pub trait Context {
    // Sample from a distribution
    fn sample<A, D>(&mut self, address: A, distribution: &D) -> Result<f64, ContextError>
    where
        A: IntoAddress,
        D: Distribution;

    // Observe data (condition on a value)
    fn observe<A, D>(
        &mut self,
        address: A,
        distribution: &D,
        value: f64,
    ) -> Result<(), ContextError>
    where
        A: IntoAddress,
        D: Distribution;

    // Add custom log probability
    fn factor<A>(&mut self, address: A, log_prob: f64) -> Result<(), ContextError>
    where
        A: IntoAddress;
}
```

Each inference algorithm implements this trait differently, hiding their internal complexity.

## Model Patterns

### Simple Parameter Estimation

```rust
let model = |ctx: &mut impl Context| -> Result<f64, ContextError> {
    // Prior
    let theta = ctx.sample("theta", &beta(1.0, 1.0))?;

    // Likelihood
    for (i, &flip) in flips.iter().enumerate() {
        let value = if flip { 1.0 } else { 0.0 };
        ctx.observe(auto_indexed(i), &bernoulli(theta), value)?;
    }

    Ok(theta)
};
```

### Hierarchical Models

```rust
let model = |ctx: &mut impl Context| -> Result<Vec<f64>, ContextError> {
    // Hyperparameters
    let global_mean = ctx.sample("global_mean", &normal(0.0, 10.0))?;
    let global_std = ctx.sample("global_std", &gamma(2.0, 2.0))?;

    // Group parameters
    let mut group_means = Vec::new();
    for i in 0..n_groups {
        let mean = ctx.sample(
            auto_indexed(i),
            &normal(global_mean, global_std)
        )?;
        group_means.push(mean);

        // Observations for this group
        for j in 0..n_obs_per_group {
            ctx.observe(
                auto_indexed(i * n_obs_per_group + j),
                &normal(mean, 1.0),
                data[i][j]
            )?;
        }
    }

    Ok(group_means)
};
```

### Custom Factors

Use `factor` for potentials not expressible as standard distributions:

```rust
let model = |ctx: &mut impl Context| -> Result<f64, ContextError> {
    let x = ctx.sample("x", &normal(0.0, 1.0))?;
    let y = ctx.sample("y", &normal(0.0, 1.0))?;

    // Custom constraint: prefer x and y to be similar
    let similarity = -(x - y).powi(2);
    ctx.factor("similarity", similarity)?;

    // Custom likelihood
    let custom_log_lik = compute_complex_likelihood(x, y, &data);
    ctx.factor("custom_likelihood", custom_log_lik)?;

    Ok(x)
};
```

## Context Implementations

Different algorithms provide different Context implementations:

### MCMC Context

Tracks parameter values and accumulates log probability:

```rust
// MCMC proposes new values and evaluates probability
ctx.sample("mu", &normal(0.0, 1.0))  // Returns proposed value
ctx.observe("obs", &dist, data)      // Adds to log probability
```

### SMC Context

Manages particle-specific random variables:

```rust
// Each particle has its own trajectory
ctx.sample("state", &dist)           // Particle-specific sample
ctx.observe("obs", &dist, data)      // Updates particle weight
```

### Forward Context

Samples from priors without conditioning:

```rust
// Forward sampling ignores observations
ctx.sample("param", &dist)           // Samples from prior
ctx.observe("obs", &dist, data)      // No effect (prior sampling)
```

## Design Philosophy

### Vertical Slice Architecture

Each inference algorithm owns its entire implementation:

```rust
// MCMC has MCMCContext
impl Context for MCMCContext { ... }

// SMC has SMCContext
impl Context for SMCContext { ... }

// No shared mutable state between algorithms
```

### Deep Module Pattern

Simple interfaces hide complexity:

```rust
// User sees simple trait
ctx.sample(address, &dist)?

// Implementation handles:
// - Proposal generation (MCMC)
// - Particle management (SMC)
// - Trace building (Forward)
// - Gradient tracking (NUTS)
```

### Minimal Surface Area

The traits contain only essential methods. No configuration, no options, no complex types. Configuration happens at the algorithm level, not in the shared interface.

## Error Handling

All methods return `Result<_, ContextError>`:

```rust
pub enum ContextError {
    InvalidDistribution(String),
    InvalidAddress(String),
    SamplingError(String),
    Custom(Box<dyn Error>),
}
```

This allows graceful handling of:

- Invalid distribution parameters
- Numerical issues
- Algorithm-specific errors

## Why These Abstractions?

### Why Program Trait?

Enables generic algorithms:

```rust
fn sample<P>(program: P, config: Config) -> Result<Samples>
where
    P: Program<MCMCContext>,
```

### Why Context Trait?

Allows models to work with any algorithm:

```rust
fn my_model(ctx: &mut impl Context) -> Result<f64, ContextError> {
    // Works with MCMC, SMC, Forward, NUTS, etc.
}
```

### Why Only f64?

Keeps the interface simple. Algorithms that need other types can wrap or transform values internally.

## See Also

- [aleator-mcmc](../aleator-mcmc) - MCMC implementation of Context
- [aleator-smc](../aleator-smc) - SMC implementation of Context
- [aleator-forward](../aleator-forward) - Forward sampling Context
- [aleator-address](../aleator-address) - Address types used by Context
