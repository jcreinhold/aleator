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
let mut ctx = StandardContext::new();
let value = ctx.sample(&normal(0.0, 1.0))?;

// Calculate log probability
let log_p = normal(0.0, 1.0).log_prob(value);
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
