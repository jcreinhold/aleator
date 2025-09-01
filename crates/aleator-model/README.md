# aleator-model

Core traits connecting probabilistic models with inference algorithms.

## What This Crate Provides

This crate defines the fundamental abstractions that enable Aleator's modular architecture. It provides the `Program` trait for models, the `Context` trait for inference algorithms, and the minimal contract between them. These simple interfaces hide the complex mechanics of different inference methods while enabling automatic address generation for deterministic execution.

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-model = "0.1"
```

Define a probabilistic model:

```rust
use aleator_model::{Context, ContextError, Program};
use aleator_distributions::{normal, beta, bernoulli};

// Models are just functions that take a mutable Context
let model = |ctx: &mut impl Context| -> Result<f64, ContextError> {
    // Sample parameters (addresses generated automatically)
    let p = ctx.sample(&beta(1.0, 1.0))?;
    
    // Observe data
    ctx.observe(&bernoulli(p), 1.0)?;
    ctx.observe(&bernoulli(p), 0.0)?;
    ctx.observe(&bernoulli(p), 1.0)?;

    Ok(p)
};

// Any inference algorithm can run this model
let result = mcmc(model, config)?;
let result = smc(model, observations)?;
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

Closures automatically implement `Program`, enabling the ergonomic function syntax shown above.

### Context

The `Context` trait provides the interface for probabilistic operations:

```rust
pub trait Context {
    type Output;

    // Core sampling and observation methods (automatic addressing)
    fn sample<D>(&mut self, distribution: &D) -> Result<Self::Output, ContextError>
    where D: Distribution;

    fn observe<D>(&mut self, distribution: &D, value: f64) -> Result<(), ContextError>
    where D: Distribution;

    // Named variants for macro-generated code
    fn sample_named<D>(&mut self, name: &'static str, distribution: &D) -> Result<Self::Output, ContextError>
    where D: Distribution;

    fn observe_named<D>(&mut self, name: &'static str, distribution: &D, value: f64) -> Result<(), ContextError>
    where D: Distribution;

    // Custom log probability contributions
    fn factor(&mut self, log_prob: f64) -> Result<(), ContextError>;
}
```

Each inference algorithm implements this trait differently:
- **MCMC**: Returns sampled or proposed values, accumulates log probability  
- **SMC**: Returns particle-specific values, updates particle weights
- **Forward**: Returns samples from priors, ignores observations

## Model Patterns

### Simple Parameter Estimation

```rust
let model = |ctx: &mut impl Context| -> Result<f64, ContextError> {
    // Prior
    let theta = ctx.sample(&beta(2.0, 2.0))?;

    // Likelihood - observing coin flips
    for &flip in &[1.0, 0.0, 1.0, 1.0, 0.0] {
        ctx.observe(&bernoulli(theta), flip)?;
    }

    Ok(theta)
};
```

### Hierarchical Models

```rust
let model = |ctx: &mut impl Context| -> Result<Vec<f64>, ContextError> {
    // Hyperparameters
    let global_mean = ctx.sample(&normal(0.0, 10.0))?;
    let global_std = ctx.sample(&gamma(2.0, 2.0))?;

    // Group parameters
    let mut group_means = Vec::new();
    for group_data in &data_by_group {
        // Sample group mean from hierarchical prior
        let mean = ctx.sample(&normal(global_mean, global_std))?;
        group_means.push(mean);

        // Observations for this group
        for &obs in group_data {
            ctx.observe(&normal(mean, 1.0), obs)?;
        }
    }

    Ok(group_means)
};
```

### Named Parameters (with #[model] macro)

```rust
use aleator_macros::model;

#[model] 
fn beta_bernoulli(ctx: &mut impl Context) -> Result<(), ContextError> {
    let p = ctx.sample(&beta(1.0, 1.0))?;  // Automatically named "p"
    ctx.observe(&bernoulli(p), 1.0)?;
    Ok(())
}

// Access results by parameter name
let result = mcmc(beta_bernoulli, config)?;
let p_samples = result.parameter("p")?;  // Available with named parameters
```

### Custom Factors

Use `factor` for potentials not expressible as standard distributions:

```rust
let model = |ctx: &mut impl Context| -> Result<f64, ContextError> {
    let x = ctx.sample(&normal(0.0, 1.0))?;
    let y = ctx.sample(&normal(0.0, 1.0))?;

    // Custom constraint: prefer x and y to be similar
    let similarity_penalty = -(x - y).powi(2);
    ctx.factor(similarity_penalty)?;

    // Custom likelihood from complex computation
    let custom_log_lik = compute_complex_likelihood(x, y, &data);
    ctx.factor(custom_log_lik)?;

    Ok(x)
};
```

## Address Generation System

The Context trait uses automatic address generation:

- **No manual addresses needed**: Each `sample()` and `observe()` call gets a unique address based on execution order and distribution type
- **Deterministic replay**: Same model execution produces identical addresses  
- **Parallel-safe**: Each context owns its address counter, no global state

```rust
// This model always produces the same addresses:
let model = |ctx: &mut impl Context| -> Result<f64, ContextError> {
    let x = ctx.sample(&normal(0.0, 1.0))?;     // Address: S:Normal:1
    let y = ctx.sample(&beta(1.0, 1.0))?;       // Address: S:Beta:1  
    ctx.observe(&normal(x, 1.0), 2.0)?;         // Address: O:Normal:1
    ctx.observe(&normal(y, 1.0), 3.0)?;         // Address: O:Normal:2
    Ok(x)
};
```

## Context Implementations

Different algorithms provide different Context implementations:

### MCMC Context

Tracks parameter values and accumulates log probability for Metropolis-Hastings:

```rust
// MCMCContext implements Context with:
impl Context for MCMCContext {
    type Output = f64;
    
    fn sample<D>(&mut self, dist: &D) -> Result<f64, ContextError> {
        // Returns proposed value or current trace value
        // Adds to parameter trace for proposal evaluation
    }
    
    fn observe<D>(&mut self, dist: &D, value: f64) -> Result<(), ContextError> {
        // Computes log_prob and adds to total
        // Does not store in parameter trace (separate worlds design)
    }
}
```

### SMC Context

Manages particle-specific random variables:

```rust
// Each particle has its own trajectory through model execution
ctx.sample(&dist)           // Returns particle-specific sample
ctx.observe(&dist, data)    // Updates this particle's weight
```

### Forward Context  

Samples from priors without conditioning:

```rust
// Forward sampling ignores observations
ctx.sample(&dist)           // Samples from prior/generative model
ctx.observe(&dist, data)    // No effect (prior predictive sampling)
```

## Error Handling

All Context methods return `Result<_, ContextError>`:

```rust
#[derive(Debug)]
pub enum ContextError {
    Distribution(String),          // Error from distribution operation
    InvalidAddress(String),        // Address-related errors (rare with auto-addressing)
    Custom(String),               // Custom error from user code
    InvalidState(String),         // Context in invalid state
    AddressNotFound(String),      // Address not found in trace
    TraceUpdateFailed(String),    // Failed to update trace
    NonFiniteValue(&'static str), // NaN or infinite values
    DuplicateName(String),        // Duplicate parameter name (named variants)
}
```

### Error Handling Patterns

```rust
let model = |ctx: &mut impl Context| -> Result<f64, ContextError> {
    // Distribution errors handled automatically
    let x = ctx.sample(&normal(0.0, 1.0))?;
    
    // Custom validation
    if !x.is_finite() {
        return Err(ContextError::custom("Non-finite sample"));
    }
    
    // Factor validation  
    let log_factor = compute_factor(x);
    if !log_factor.is_finite() {
        return Err(ContextError::NonFiniteValue("factor"));
    }
    ctx.factor(log_factor)?;
    
    Ok(x)
};
```

## Design Philosophy

### Minimal Interface Principle

The traits contain only essential methods. No configuration, no options, no complex types:

- **Context**: Just sample, observe, factor
- **Program**: Just run  
- **Errors**: Simple enum covering essential cases

Configuration happens at the algorithm level, not in the shared interface.

### Automatic Address Management

Users never see or specify addresses:

```rust
// Users write this:
let x = ctx.sample(&normal(0.0, 1.0))?;

// Context automatically handles:
// - Address generation based on (SiteType::Sample, type_id=0, counter)
// - Deterministic replay for MCMC
// - Parallel execution safety
// - Type dispatch optimization
```

### Vertical Slice Architecture

Each inference algorithm owns its entire implementation:

```rust
// MCMC has MCMCContext, no shared state
impl Context for MCMCContext { ... }

// SMC has SMCContext, completely independent  
impl Context for SMCContext { ... }

// Each algorithm optimizes internally without coordination
```

### Type Safety with Simplicity

- **Output type**: Generic `Context::Output` allows algorithms to return appropriate types (f64 for MCMC, particle indices for SMC)
- **Input constraint**: Always `f64` for values, keeps interface simple
- **Distribution generic**: Works with any type implementing `Distribution` trait

## Advanced Usage

### Batch Operations (Algorithm-Specific)

Some contexts provide optimized batch methods:

```rust
// Available on MCMCContext specifically
ctx.observe_many(&normal(mu, sigma), &observations)?;  // Vectorized computation
```

### Manual Error Construction  

```rust
// For custom validation in models
if some_invalid_condition {
    return Err(ContextError::custom("Detailed error message"));
}

// For address-related errors (rare)
if address_issue {
    return Err(ContextError::invalid_address("Address description"));
}
```

### Thread Safety

Context implementations are designed for single-threaded use within each chain/particle, but the traits enable parallel execution:

- **MCMC**: Multiple `MCMCContext` instances for parallel chains
- **SMC**: One context per particle, parallel resampling  
- **Forward**: Independent contexts for parallel sampling

## See Also

- [aleator-mcmc](../aleator-mcmc) - MCMC implementation of Context
- [aleator-smc](../aleator-smc) - SMC implementation of Context  
- [aleator-forward](../aleator-forward) - Forward sampling Context
- [aleator-address](../aleator-address) - Internal addressing system (users don't interact with this directly)
- [aleator-macros](../aleator-macros) - `#[model]` macro for named parameters