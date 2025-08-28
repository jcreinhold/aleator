# Aleator

A probabilistic programming library for Rust. Direct operations on f64 values, no tensor backends, just fast statistical computing.

## What It Does

Aleator helps you work with probability distributions and statistical inference. You can:

- Sample from probability distributions
- Calculate log probabilities
- Run Markov Chain Monte Carlo (MCMC) inference
- Perform Sequential Monte Carlo (SMC) for dynamic models
- Build Bayesian models with clean Rust code

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator = "0.1"
```

Basic usage:

```rust
use aleator::prelude::*;

// Sample from a distribution
let mut ctx = Context::new();
let value = ctx.sample(auto(), &normal(0.0, 1.0))?;

// Calculate log probability
let log_p = normal(0.0, 1.0).log_prob(value);
```

## Core Examples

### Coin Bias Estimation

Estimate the bias of a coin from observed flips:

```rust
use aleator::prelude::*;

fn estimate_coin_bias(ctx: &mut Context, flips: &[bool]) -> Result<f64> {
    // Prior belief: uniform over possible biases
    let bias = ctx.sample(auto(), &beta(1.0, 1.0))?;

    // Observe each flip
    for &flip in flips {
        let value = if flip { 1.0 } else { 0.0 };
        ctx.observe(auto(), &bernoulli(bias), value)?;
    }

    Ok(bias)
}
```

### Anomaly Detection

Check if a value is unusual given historical data:

```rust
use aleator::prelude::*;
use aleator_core::distributions::Distribution;

fn is_anomalous(value: f64, history: &[f64]) -> bool {
    // Calculate mean and standard deviation
    let mean = history.iter().sum::<f64>() / history.len() as f64;
    let variance = history.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / history.len() as f64;
    let std = variance.sqrt();

    // Check if value is unlikely under normal distribution
    let log_prob = normal(mean, std).log_prob(value);
    log_prob < -6.0 // Less than ~0.25% probability
}
```

### MCMC Inference

Run Metropolis-Hastings to sample from a posterior:

```rust
use aleator::metropolis_hastings::{MetropolisHastings, MHConfig};
use aleator::prelude::*;

// Define a model
fn model(ctx: &mut Context) -> Result<f64> {
    let mu = ctx.sample(auto(), &normal(0.0, 10.0))?;
    let sigma = ctx.sample(auto(), &gamma(2.0, 2.0))?;

    // Observe some data
    ctx.observe(auto(), &normal(mu, sigma), 1.5)?;
    ctx.observe(auto(), &normal(mu, sigma), 2.0)?;
    ctx.observe(auto(), &normal(mu, sigma), 1.8)?;

    Ok(mu)
}

// Run inference
let config = MHConfig::default()
    .with_chains(4)
    .with_warmup(1000)
    .with_samples(5000);

let sampler = MetropolisHastings::new(model, config)?;
let result = sampler.run()?;

// Analyze results
println!("Mean: {:.2}", result.mean());
println!("R-hat: {:.3}", result.rhat());
```

## Workspace Structure

The project is organized as a Rust workspace with specialized crates:

### Core Components

- **aleator** - Main crate that re-exports everything
- **aleator-core** - Distributions, traits, and fundamental types
- **aleator-derive** - Procedural macros for model definitions

### Inference Algorithms

- **aleator-mcmc** - Metropolis-Hastings MCMC
- **aleator-nuts** - No-U-Turn Sampler (NUTS) for efficient HMC
- **aleator-smc** - Sequential Monte Carlo for dynamic models
- **aleator-forward** - Simple forward sampling from priors

### Support Libraries

- **aleator-linalg** - Linear algebra operations optimized for small problems
- **aleator-simd** - SIMD-accelerated math functions
- **aleator-diagnostics** - Convergence diagnostics (R̂, ESS)
- **aleator-autodiff** - JIT-compiled automatic differentiation with Cranelift backend

### Language Bindings

- **aleator-py** - Python bindings via PyO3

## Python Usage

Install with pip:

```bash
pip install aleator
```

Use from Python:

```python
import aleator

# Create a context for sampling
ctx = aleator.Context()

# Sample from distributions
x = ctx.sample("x", aleator.normal(0, 1))
y = ctx.sample("y", aleator.beta(2, 5))


# Run MCMC
def model(ctx):
    mu = ctx.sample("mu", aleator.normal(0, 10))
    sigma = ctx.sample("sigma", aleator.gamma(2, 2))

    # Observe data
    ctx.observe("obs1", aleator.normal(mu, sigma), 1.5)
    ctx.observe("obs2", aleator.normal(mu, sigma), 2.0)

    return mu


config = aleator.MCMCConfig(chains=4, warmup=1000, samples=5000)
sampler = aleator.MetropolisHastings(model, step_size=0.1)
result = sampler.sample(config)

print(f"Posterior mean: {result.mean():.2f}")
```

## Performance

Aleator prioritizes simplicity and speed through direct f64 operations:

- **Address generation**: <1ns with `auto()` (compile-time unique)
- **Distribution creation**: ~2ns (optimized storage)
- **Forward sampling**: ~11M samples/second for simple models
- **Memory optimization**: Stack allocation for ≤32 parameters
- **Gradient computation**: JIT-compiled for 10-100x speedup over tape-based autodiff
- **Large models**: Batch operations handle 1000+ parameters without stack overflow

Run benchmarks:

```bash
# Quick benchmarks (5 second measurements)
cargo bench --bench bench_mcmc_quick

# Full benchmarks (30-60 second measurements)
cargo bench --bench bench_mcmc_micro
```

## Model Definition with Macros

The derive macro simplifies model specification:

```rust
use aleator_derive::Model;
use aleator::prelude::*;

#[derive(Model)]
struct LinearRegression {
    #[param(prior = "normal(0.0, 10.0)")]
    intercept: f64,

    #[param(prior = "normal(0.0, 5.0)")]
    slope: f64,

    #[param(prior = "gamma(2.0, 2.0)")]
    noise: f64,

    #[data]
    x_values: Vec<f64>,

    #[data]
    y_values: Vec<f64>,
}

// The macro generates sample() and log_prob() methods
let mut rng = new_rng();
let prior_sample = LinearRegression::sample(&mut rng);
let log_p = prior_sample.log_prob();
```

## Custom Distributions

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

## Development

Build and test:

```bash
# Run all tests
cargo test --workspace

# Check code with clippy
cargo clippy --workspace --all-targets

# Format code
cargo fmt

# Build documentation
cargo doc --workspace --open
```

For Python bindings development:

```bash
cd crates/aleator-py
uv run maturin develop  # Build and install locally
uv run pytest          # Run Python tests
```

## License

Licensed under either Apache 2.0 or MIT at your option.

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.
