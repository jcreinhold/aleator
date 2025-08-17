# aleator-core

Foundation library providing probability distributions and core abstractions for the Aleator probabilistic programming framework.

## What This Crate Provides

Core mathematical components that all other Aleator crates build on:

- Probability distributions (Normal, Beta, Gamma, Bernoulli, etc.)
- The `Distribution` trait defining sampling and log probability
- Factory functions for creating distributions
- Address system for tracking random variables
- Context and Program traits for probabilistic programs
- Fast RNG utilities

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-core = "0.1"
```

Basic usage:

```rust
use aleator_core::distributions::{normal, Distribution};
use aleator_core::sampling::new_rng;

let dist = normal(0.0, 1.0);
let mut rng = new_rng();

// Sample from the distribution
let value = dist.sample(&mut rng);

// Calculate log probability
let log_p = dist.log_prob(value);
```

## Core Abstractions

### The Distribution Trait

All distributions implement this simple interface:

```rust
pub trait Distribution: Send + Sync {
    fn sample(&self, rng: &mut fastrand::Rng) -> f64;
    fn log_prob(&self, value: f64) -> f64;
}
```

This design choice - using f64 directly rather than generic types - keeps the API simple and matches how most engineers think about probability.

### Available Distributions

**Continuous:**

- `normal(mean, std_dev)` - Normal/Gaussian distribution
- `uniform(min, max)` - Uniform over an interval
- `beta(alpha, beta)` - Beta distribution
- `gamma(shape, rate)` - Gamma distribution
- `exponential(rate)` - Exponential distribution

**Discrete:**

- `bernoulli(p)` - Binary outcomes with probability p
- `categorical(weights)` - Discrete distribution over categories
- `poisson(lambda)` - Poisson distribution

### Factory Functions

Create distributions with intuitive factory functions:

```rust
use aleator_core::distributions::*;

let n = normal(0.0, 1.0);        // mean=0, std=1
let b = beta(2.0, 5.0);          // alpha=2, beta=5
let c = categorical(&[0.3, 0.7]); // 30%/70% probability
```

## Context and Program Traits

The crate defines the minimal interface between probabilistic programs and inference algorithms:

```rust
pub trait Context {
    fn sample(&mut self, address: Address, dist: &dyn Distribution) -> Result<f64>;
    fn observe(&mut self, address: Address, dist: &dyn Distribution, value: f64) -> Result<()>;
}

pub trait Program<C: Context> {
    type Output;
    fn run(&self, context: &mut C) -> Result<Self::Output>;
}
```

Different inference algorithms provide their own Context implementations while programs remain algorithm-agnostic.

## Address System

Track random variables in probabilistic programs:

```rust
use aleator_core::address::{auto, Address};

// Compile-time unique addresses (<1ns)
let addr1 = auto();
let addr2 = auto();

// Runtime string addresses for dynamic models
let addr3 = Address::from("parameter_1");
```

The `auto()` function generates unique addresses at compile time with zero runtime cost - preferred for static model structure.

## Examples

### Sampling from Distributions

```rust
use aleator_core::distributions::{beta, gamma, normal, Distribution};
use aleator_core::sampling::new_rng;

let mut rng = new_rng();

// Sample from various distributions
let beta_sample = beta(2.0, 5.0).sample(&mut rng);
let gamma_sample = gamma(2.0, 1.0).sample(&mut rng);
let normal_sample = normal(10.0, 2.0).sample(&mut rng);

// Calculate log probabilities
let log_p = normal(10.0, 2.0).log_prob(11.5);
println!("Log P(X=11.5): {}", log_p);
```

### Building a Simple Model

```rust
use aleator_core::address::auto;
use aleator_core::distributions::{bernoulli, beta};
use aleator_core::{Context, Program};

struct CoinModel {
    flips: Vec<bool>,
}

impl<C: Context> Program<C> for CoinModel {
    type Output = f64;

    fn run(&self, ctx: &mut C) -> Result<f64> {
        // Prior on coin bias
        let bias = ctx.sample(auto(), &beta(1.0, 1.0))?;

        // Observe flips
        for &flip in &self.flips {
            let value = if flip { 1.0 } else { 0.0 };
            ctx.observe(auto(), &bernoulli(bias), value)?;
        }

        Ok(bias)
    }
}
```

### Custom Distribution

Implement the `Distribution` trait for custom distributions:

```rust
use aleator_core::distributions::Distribution;

struct Laplace {
    location: f64,
    scale: f64,
}

impl Distribution for Laplace {
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        let u = rng.f64() - 0.5;
        self.location - self.scale * u.signum() * (1.0 - 2.0 * u.abs()).ln()
    }

    fn log_prob(&self, x: f64) -> f64 {
        -((x - self.location).abs() / self.scale) - self.scale.ln() - std::f64::consts::LN_2
    }
}
```

## Performance Characteristics

The crate prioritizes speed through:

- **Direct f64 operations** - No abstraction overhead
- **Optimized algorithms** - Ziggurat for normal, Marsaglia-Tsang for gamma
- **Zero allocations** - Distributions are simple structs
- **Fast RNG** - Using fastrand for 3ns per f64

Benchmark results on typical hardware:

- Normal sampling: ~8ns per sample
- Beta sampling: ~15ns per sample
- Address creation with `auto()`: <1ns

## Design Decisions

### Scalar-First Design

All operations work with f64 values directly. This choice:

- Matches how engineers think about probability
- Avoids complex type systems
- Enables maximum performance
- Simplifies the API

### No External Math Libraries

The crate includes its own implementations of special functions (gamma, digamma, beta) to:

- Reduce dependencies
- Control precision/performance trade-offs
- Enable `no_std` support

### Minimal Dependencies

Only three runtime dependencies:

- `fastrand` - Fast, simple RNG
- `libm` - Math functions for no_std
- `thiserror` - Error handling

## Relationship to Other Crates

This crate provides the foundation that other aleator crates build on:

- `aleator` - Re-exports and integrates everything
- `aleator-mcmc` - Uses distributions and Context trait
- `aleator-nuts` - Builds on Program trait
- All inference algorithms use these core types

## See Also

- [aleator](../aleator) - Main user-facing crate
- [aleator-mcmc](../aleator-mcmc) - Metropolis-Hastings MCMC
- [API Documentation](https://docs.rs/aleator-core) - Full API reference
