# aleator-model

Float-constrained mathematical foundation for probabilistic programming with counterfactual inference.

## Overview

This crate implements the complete R/I/P/G mathematical framework from Aleator's semantic requirements:

- **R**: `Name → Float` - Persistent randomness mapping
- **I**: `Name ⇀ Float` - Interventions mapping (partial function)
- **P**: `(R, I) → ℝ` - Probability density function
- **G**: `(R, I, Name) → ℝ` - Gradient mapping (optional)

The implementation provides both standard probabilistic programming capabilities and advanced counterfactual inference using Pearl's do-operator, all while maintaining mathematical rigor and high performance.

## Design Philosophy

### Float-Only Values

All random variables are constrained to float types (f32, f64), eliminating type erasure complexity while maintaining full mathematical expressiveness. Even discrete outcomes work naturally: booleans as 0.0/1.0, categorical as indices.

### Dual-Access Pattern

Values are accessible by both semantic name (for mathematical operations) and address (for performance-critical MCMC replay). This enables both correctness and efficiency without compromise.

### Compositional Architecture

Core functionality is implemented through focused modules and extension traits, providing advanced capabilities without cluttering the basic interface.

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-model = "0.1"
```

### Basic Probabilistic Programming

```rust
use aleator_model::{StandardContext, Context};
use aleator_distributions::Normal;

let mut ctx = StandardContext::no_gradients();

// Sample from distributions
let x = ctx.sample_named("x", &Normal::new(0.0, 1.0))?;

// Observe data
ctx.observe(&Normal::new(x, 0.5), 1.2)?;

// Get log probability
println!("Log probability: {}", ctx.log_probability());
```

### Counterfactual Reasoning

```rust
use aleator_model::{StandardContext, Context, Interventional};
use aleator_distributions::Bernoulli;

let mut ctx = StandardContext::no_gradients();

// Factual world: treatment affects outcome
let treatment = ctx.sample_named("treatment", &Bernoulli::new(0.5))?;
let outcome_prob = if treatment > 0.5 { 0.8 } else { 0.3 };
let outcome = ctx.sample_named("outcome", &Bernoulli::new(outcome_prob))?;

// Counterfactual: what if no treatment?
let mut cf_ctx = ctx.fork_counterfactual();
cf_ctx.intervene("treatment", 0.0); // do(treatment = false)

// Query counterfactual outcome...
```

## Core Architecture

```text
┌─────────────────┐    ┌─────────────────┐
│    Context      │    │ GradientCap.    │
│   (Core Trait)  │    │   (Optional)    │
└─────┬───────────┘    └─────────┬───────┘
      │                          │
      ▼                          ▼
┌─────────────────────────────────────────┐
│           ExecutionContext              │
│  ┌─────────────┐  ┌─────────────────┐   │
│  │ Randomness  │  │  Interventions  │   │
│  │     (R)     │  │       (I)       │   │
│  └─────────────┘  └─────────────────┘   │
│  ┌─────────────────────────────────────┐│
│  │     Address System (Performance)    ││
│  └─────────────────────────────────────┘│
└─────────────────────────────────────────┘
          ▲                    ▲
          │                    │
┌─────────────────┐  ┌─────────────────┐
│ Interventional  │  │   Gradients     │
│ (Extension)     │  │ (Extension)     │
└─────────────────┘  └─────────────────┘
```

## Module Structure

The crate is organized into focused modules following the semantic requirements:

- **[`context::traits`]**: Core trait definitions (`Context`, `GradientCapability`)
- **[`context::storage`]**: R and I mapping implementations (`Randomness`, `Interventions`)
- **[`context::gradient`]**: Gradient capability implementations (`NoGradients`)
- **[`context::execution`]**: Main context implementation (`ExecutionContext`)
- **[`context::extensions`]**: Extension traits (`Interventional`, `Gradients`)

## Context Types

### StandardContext

The most common context type for f64-based modeling without gradients:

```rust
use aleator_model::StandardContext;

let mut ctx = StandardContext::no_gradients();
// Use for MCMC, SMC, and forward sampling
```

### CompactContext

Memory-efficient f32-based context for resource-constrained environments:

```rust
use aleator_model::CompactContext;

let ctx = CompactContext::no_gradients();
// Smaller memory footprint, slightly reduced precision
```

### Custom Contexts

For advanced use cases requiring specific gradient implementations:

```rust
use aleator_model::{ExecutionContext, NoGradients};

let ctx = ExecutionContext::<f64, NoGradients<f64>>::no_gradients();
// Full control over float type and gradient capability
```

## Core Traits

### Context

The fundamental trait for probabilistic operations:

```rust
pub trait Context {
    type Float: Float + Send + Sync + 'static;

    // Basic sampling with automatic addressing
    fn sample<D>(&mut self, distribution: &D) -> Result<Self::Float, ContextError>;

    // Named sampling for semantic operations
    fn sample_named<D>(&mut self, name: &'static str, distribution: &D)
        -> Result<Self::Float, ContextError>;

    // Conditioning on observed data
    fn observe<D>(&mut self, distribution: &D, value: Self::Float)
        -> Result<(), ContextError>;

    // Custom log probability factors
    fn factor(&mut self, log_prob: Self::Float) -> Result<(), ContextError>;

    // Get accumulated log probability
    fn log_probability(&self) -> Self::Float;
}
```

### Extension Traits

Optional capabilities provided through extension traits:

#### Interventional

Enables Pearl's do-operator and counterfactual inference:

```rust
use aleator_model::Interventional;

// Apply intervention
ctx.intervene("variable", 42.0);

// Create counterfactual context
let cf_ctx = ctx.fork_counterfactual();

// Query interventions
if ctx.is_intervened("variable") {
    ctx.remove_intervention("variable");
}
```

#### Gradients

Provides access to gradient information for gradient-based inference:

```rust
use aleator_model::Gradients;

// Get specific gradient
let grad = ctx.gradient("parameter");

// Get all gradients
let all_grads = ctx.all_gradients();
```

## Mathematical Properties

The implementation satisfies five key mathematical properties:

1. **Randomness Persistence**: `R(name)` remains fixed once sampled
2. **Intervention Priority**: `I(name)` overrides `R(name)` when present
3. **Probability Factorization**: `P` accumulates correctly across operations
4. **Gradient Computability**: `G(R, I, name)` available for continuous variables
5. **Counterfactual Consistency**: Fork preserves R while resetting I and P

### Example: Testing Property Compliance

```rust
use aleator_model::{StandardContext, Context, Interventional};
use aleator_distributions::Normal;

let mut ctx = StandardContext::no_gradients();

// Property 1: Randomness Persistence
let value1 = ctx.sample_named("param", &Normal::new(0.0, 1.0))?;
let value2 = ctx.sample_named("param", &Normal::new(100.0, 10.0))?;
assert_eq!(value1, value2); // Same name = same value

// Property 2: Intervention Priority
ctx.intervene("param", 42.0);
assert_eq!(ctx.get_value("param"), Some(42.0)); // Intervention overrides

// Property 5: Counterfactual Consistency
let cf_ctx = ctx.fork_counterfactual();
assert_eq!(cf_ctx.get_value("param"), Some(value1)); // R preserved
assert_eq!(cf_ctx.log_probability(), 0.0); // P reset
```

## Performance Characteristics

The implementation is optimized for high-performance inference:

- **Zero-cost gradients**: When disabled, gradient infrastructure has no runtime overhead
- **Efficient replay**: Address-based storage enables fast MCMC chain execution
- **Cache-friendly**: Data structures optimized for common access patterns
- **Minimal allocations**: Float-only values avoid boxing and dynamic dispatch

## Advanced Usage

### Hierarchical Models

```rust
let mut ctx = StandardContext::no_gradients();

// Hyperparameters
let global_mean = ctx.sample_named("global_mean", &Normal::new(0.0, 10.0))?;
let global_std = ctx.sample_named("global_std", &Gamma::new(2.0, 2.0))?;

// Group-specific parameters
let mut group_means = Vec::new();
for (i, group_data) in data_by_group.iter().enumerate() {
    let group_name = format!("group_mean_{i}");
    let group_mean = ctx.sample_named(
        Box::leak(group_name.into_boxed_str()),
        &Normal::new(global_mean, global_std)
    )?;
    group_means.push(group_mean);

    // Observe group data
    for &obs in group_data {
        ctx.observe(&Normal::new(group_mean, 1.0), obs)?;
    }
}
```

### Custom Factors and Constraints

```rust
let mut ctx = StandardContext::no_gradients();

let x = ctx.sample_named("x", &Normal::new(0.0, 1.0))?;
let y = ctx.sample_named("y", &Normal::new(0.0, 1.0))?;

// Custom constraint: x + y should be positive
if x + y > 0.0 {
    ctx.factor(0.0)?; // No penalty
} else {
    ctx.factor(-100.0)?; // Strong penalty
}

// Custom likelihood from complex computation
let custom_likelihood = compute_complex_likelihood(x, y, &data);
ctx.factor(custom_likelihood)?;
```

### Discrete Modeling

```rust
use aleator_distributions::{Bernoulli, Categorical};

let mut ctx = StandardContext::no_gradients();

// Boolean as float (0.0 or 1.0)
let success = ctx.sample_named("success", &Bernoulli::new(0.7))?;

// Categorical as index (0.0, 1.0, 2.0, ...)
let category_weights = vec![0.3, 0.5, 0.2];
let category = ctx.sample_named("category", &Categorical::new(&category_weights)?)?;

// Use in computations
let outcome = if success > 0.5 {
    category * 2.0 + 1.0
} else {
    category
};
```

## Error Handling

All operations return `Result<_, ContextError>` for comprehensive error handling:

```rust
use aleator_model::ContextError;

match ctx.sample_named("param", &Normal::new(0.0, 1.0)) {
    Ok(value) => println!("Sampled: {value}"),
    Err(ContextError::Distribution(msg)) => println!("Distribution error: {msg}"),
    Err(ContextError::Custom(msg)) => println!("Custom error: {msg}"),
    Err(e) => println!("Other error: {e:?}"),
}
```

## Integration with Inference Algorithms

The Context trait is implemented by various inference algorithms:

- **aleator-mcmc**: Metropolis-Hastings with adaptive step sizes
- **aleator-nuts**: No-U-Turn Sampler for gradient-based sampling
- **aleator-smc**: Sequential Monte Carlo with particle filtering
- **aleator-forward**: Prior sampling and forward simulation

Each algorithm provides its own Context implementation optimized for its specific needs while maintaining the same user-facing interface.

## Thread Safety

Context instances are designed for single-threaded use within each inference chain, but enable parallel execution patterns:

- **Parallel chains**: Multiple independent contexts for MCMC
- **Parallel particles**: One context per particle in SMC
- **Batch processing**: Independent contexts for embarrassingly parallel workloads

## See Also

- [Semantic Requirements](../../docs/design/semantic-requirements.md) - Mathematical foundation
- [aleator-mcmc](../aleator-mcmc) - MCMC implementation
- [aleator-nuts](../aleator-nuts) - Gradient-based MCMC
- [aleator-smc](../aleator-smc) - Sequential Monte Carlo
- [aleator-distributions](../aleator-distributions) - Probability distributions
- [aleator-address](../aleator-address) - Internal addressing system
