# aleator

Main entry point for the Aleator probabilistic programming library. This crate re-exports functionality from specialized crates and provides a unified API.

## What This Crate Does

The `aleator` crate serves as a facade that:

- Re-exports distributions and core types from `aleator-core`
- Re-exports inference algorithms from specialized crates (`aleator-mcmc`, `aleator-nuts`, `aleator-smc`)
- Provides a unified prelude module for common imports
- Maintains backward compatibility through re-exports

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator = "0.1"
```

Basic usage:

```rust
use aleator::prelude::*;

// Sample from distributions
let mut ctx = Context::new();
let value = ctx.sample(auto(), &normal(0.0, 1.0))?;

// Calculate log probability
let log_p = normal(0.0, 1.0).log_prob(value);
```

## Re-exported Modules

### From aleator-core

```rust
use aleator::prelude::*;

// Distributions
let n = normal(0.0, 1.0);
let b = beta(2.0, 5.0);
let g = gamma(2.0, 1.0);

// Context and addresses
let mut ctx = Context::new();
let addr = auto();  // Compile-time unique address
```

### From aleator-mcmc

```rust
use aleator::metropolis_hastings::{MetropolisHastings, MHConfig};

let config = MHConfig::default()
    .with_chains(4)
    .with_warmup(1000)
    .with_samples(5000);

let sampler = MetropolisHastings::new(model, config)?;
let result = sampler.run()?;
```

### From aleator-forward

```rust
use aleator::forward_sampling::{ForwardSampling, ForwardSamplingConfig};

let config = ForwardSamplingConfig::new(10_000);
let sampler = ForwardSampling::new(model, config)?;
let result = sampler.run()?;
```

### From aleator-smc

```rust
use aleator::smc::{SMC, SMCConfig};

let config = SMCConfig::new(1000);  // 1000 particles
let smc = SMC::new(initial_model, transition_model, config)?;
let result = smc.run(observations)?;
```

## Complete Example: Coin Bias Estimation

```rust
use aleator::prelude::*;
use aleator::metropolis_hastings::{MetropolisHastings, MHConfig};

// Define the model
fn coin_model(ctx: &mut Context, flips: &[bool]) -> Result<f64> {
    // Prior: uniform belief about bias
    let bias = ctx.sample(auto(), &beta(1.0, 1.0))?;

    // Likelihood: observe the flips
    for &flip in flips {
        let value = if flip { 1.0 } else { 0.0 };
        ctx.observe(auto(), &bernoulli(bias), value)?;
    }

    Ok(bias)
}

// Run inference
fn estimate_bias(flips: &[bool]) -> Result<f64> {
    let model = |ctx: &mut Context| coin_model(ctx, flips);

    let config = MHConfig::default()
        .with_chains(4)
        .with_warmup(1000)
        .with_samples(5000);

    let sampler = MetropolisHastings::new(model, config)?;
    let result = sampler.run()?;

    Ok(result.mean())
}

// Use it
let flips = vec![true, true, false, true, true, false, true];
let estimated_bias = estimate_bias(&flips)?;
println!("Estimated coin bias: {:.3}", estimated_bias);
```

## Module Organization

The crate re-exports are organized by functionality:

### Core Types (always available)

- `prelude` - Common imports for most use cases
- `distributions` - All distribution types and factory functions
- `Context`, `Program`, `Address` - Core traits and types

### Inference Algorithms (feature-gated)

- `metropolis_hastings` - Metropolis-Hastings MCMC
- `nuts` - No-U-Turn Sampler (when `nuts` feature enabled)
- `smc` - Sequential Monte Carlo
- `forward_sampling` - Prior sampling

### Utilities

- `diagnostics` - Convergence diagnostics (R̂, ESS)
- `error` - Unified error types

## Feature Flags

```toml
[dependencies]
aleator = { version = "0.1", features = ["nuts", "parallel"] }
```

Available features:

- `nuts` - Enable NUTS sampler (requires autodiff)
- `parallel` - Enable parallel chain execution
- `simd` - Enable SIMD optimizations (auto-detected by default)

## Design Rationale

This crate exists to provide a single entry point while keeping the implementation modular. Each algorithm lives in its own crate, which:

- Reduces compile times (only compile what you use)
- Allows independent versioning of algorithms
- Keeps dependencies isolated
- Makes the codebase easier to understand

Users import `aleator` and get access to everything through a clean, unified API.

## Performance Notes

Since this is primarily a re-export crate, performance characteristics depend on the underlying implementations:

- Distribution operations: See `aleator-core`
- MCMC performance: See `aleator-mcmc`
- Linear algebra: See `aleator-linalg`

The re-export layer adds zero runtime overhead - it's purely a compile-time organization.

## API Stability

This crate maintains a stable API by re-exporting from versioned dependencies. Breaking changes in algorithm crates can be absorbed here through compatibility layers, protecting downstream users from churn.

## See Also

- [aleator-core](../aleator-core) - Core distributions and traits
- [aleator-mcmc](../aleator-mcmc) - Metropolis-Hastings implementation
- [aleator-nuts](../aleator-nuts) - NUTS sampler
- [aleator-py](../aleator-py) - Python bindings
