# Aleator Architecture

## Overview

Aleator is a probabilistic programming library for Rust that enables software engineers to solve real-world problems involving uncertainty. This document describes the core architecture and design decisions.

## Core Principles

1. **Scalar-First Design**: Direct f64 operations throughout - no backends, no tensors, just fast floating-point math
2. **Simple Made Easy**: Following Rich Hickey's philosophy, we maintain simple abstractions that do one thing well
3. **Type Safety**: Mathematical constraints enforced at compile time
4. **Zero-Cost Abstractions**: Performance-critical paths with minimal overhead

## Architecture Components

### Distribution Trait

All probability distributions implement a simple, focused interface:

```rust
pub trait Distribution: Send + Sync {
    fn sample(&self, rng: &mut fastrand::Rng) -> f64;
    fn log_prob(&self, value: f64) -> f64;
}
```

Key design decisions:
- Direct f64 operations for maximum performance
- `fastrand::Rng` for fast, simple random number generation
- No generic parameters or associated types - simplicity wins

### Context-Based Execution

The `Context` manages program execution and trace recording:

```rust
pub struct Context {
    trace: ExecutionTrace,
    rng: fastrand::Rng,
    replay_trace: Option<ExecutionTrace>,
}
```

Key features:
- Hierarchical addressing for nested models using tuples
- Thread-safe execution with `Send + Sync` bounds
- Trace replay for deterministic testing and debugging

### Execution Traces

Traces record the execution of probabilistic programs:

```rust
pub struct ExecutionTrace {
    samples: HashMap<Address, Sample>,
    observations: HashMap<Address, Observation>,
    log_prob: f64,
}
```

This enables:
- MCMC algorithms to propose new parameter values
- Debugging and analysis of program execution
- Efficient trace updates during inference

### Address System

Aleator uses a flexible addressing system for model parameters:

```rust
// Static addresses for performance
ctx.sample("bias", &beta(2.0, 5.0))?;

// Indexed addresses for loops
for i in 0..10 {
    ctx.observe(("observation", i), &normal(mu, sigma), data[i])?;
}

// Hierarchical addresses for complex models
ctx.sample(("group", group_id, "mean"), &normal(0.0, 1.0))?;
```

### Inference Algorithms

Current production-ready algorithms:

- **Forward Sampling**: Direct sampling from priors (~11.3M samples/sec for simple models)
- **Metropolis-Hastings**: General-purpose MCMC with parallel chains and R̂ diagnostics
- **NUTS (No-U-Turn Sampler)**: Gradient-based HMC with automatic trajectory length
- **Sequential Monte Carlo**: Particle filtering for dynamic models

Each algorithm works with the same `Context` API, allowing easy switching between inference methods.

### Automatic Differentiation

The `aleator-autodiff` crate provides JIT-compiled automatic differentiation:

- **Cranelift JIT backend**: Native code generation for maximum performance
- **Batch operations**: Sum and Product for handling 1000+ parameters
- **Tree balancing**: Prevents stack overflow with deep expression trees
- **10-100x speedup** over traditional tape-based autodiff

## Performance Architecture

### Sampling Algorithms

State-of-the-art algorithms optimized for modern CPUs:

- **Ziggurat** for normal distribution (8ns per sample)
- **Marsaglia-Tsang** for gamma distribution
- **Efficient Bernoulli** using integer comparison
- **Binary search** for categorical distributions

### Memory Layout

- **Copy-on-write traces** for efficient MCMC updates
- **Arc-based sharing** to minimize allocations
- **Small string optimization** for addresses

### Parallel Execution

MCMC chains run in parallel using `rayon`:

```rust
let chains: Vec<ChainResult> = (0..num_chains)
    .into_par_iter()
    .map(|chain_id| run_chain(model, config))
    .collect();
```

## Extension Points

### Custom Distributions

Adding new distributions is straightforward:

```rust
struct MyDistribution {/* parameters */}

impl Distribution for MyDistribution {
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Your sampling algorithm
    }

    fn log_prob(&self, value: f64) -> f64 {
        // Your log probability calculation
    }
}
```

### Custom Inference Algorithms

New algorithms work with the existing `Context` API:

```rust
fn my_algorithm<F>(model: F, config: MyConfig) -> Result<Samples>
where
    F: Fn(&mut Context) -> Result<(), ContextError>,
{
    // Your inference algorithm
}
```

## Design Trade-offs

### What We Optimize For

1. **Performance**: Direct f64 operations are 10-100x faster than tensor abstractions
2. **Simplicity**: No generics where concrete types work better
3. **Ergonomics**: Natural API that matches how engineers think
4. **Correctness**: Type safety and comprehensive testing

### What We Don't Support

1. **Tensor Operations**: Use PyTorch/Tensorflow for deep learning
2. **Automatic Differentiation**: Not needed for our target use cases
3. **GPU Acceleration**: CPU performance is sufficient for scalar operations
4. **Arbitrary Precision**: f64 is appropriate for engineering applications

## Future Architecture

The architecture is designed to remain stable. Future additions will focus on:

1. **More distributions**: Student-t, Dirichlet, etc.
2. **More inference algorithms**: SMC, ABC, etc.
3. **Better diagnostics**: Convergence metrics, effective sample size
4. **Performance optimizations**: SIMD, better cache usage

The core API and architecture will remain unchanged, ensuring backward compatibility.
