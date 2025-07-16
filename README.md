# Aleator: Probabilistic Programming in Rust

Aleator is a probabilistic programming language (PPL) crate inspired by Pyro, designed for Rust developers who need to work with uncertainty in their applications.

## Features

- **Simple API** for probabilistic modeling
- **Trace-based execution** enabling inference algorithms
- **Built-in distributions**: Normal, Uniform, Gamma, Beta, Bernoulli, Categorical
- **Extensible backend** prepared for future autodiff integration
- **Type-safe** mathematical constraints

## Installation

```toml
[dependencies]
aleator = "0.1"
```

## Quick Start

```rust
use aleator::inference::{infer, InferenceConfig};
use aleator::{normal, Context, Scalar, SimpleScalar};

// Model daily temperature with uncertainty
let config = InferenceConfig::new(1000);
let samples = infer(|ctx: &mut Context<SimpleScalar>| {
    let temp = ctx.sample("temperature", &normal(20.0, 5.0))?;
    Ok(temp.to_f64())
}, config).unwrap();

println!("Average temperature: {:.1}°C",
    samples.samples.iter().sum::<f64>() / 1000.0);
```

## Core Concepts

### Distributions

Create distributions using factory functions:

```rust
use aleator::{normal, uniform, gamma, beta, bernoulli, categorical};

let temperature = normal(20.0, 5.0);      // mean=20°C, std=5°C
let probability = uniform(0.0, 1.0);      // uniform between 0 and 1
let rate = gamma(2.0, 1.0);              // shape=2, rate=1
let coin = bernoulli(0.5);              // fair coin flip
```

### Probabilistic Programs

Define models as functions that use an executor:

```rust
use aleator::{bernoulli, normal, Context, Scalar, SimpleScalar};
use aleator::context::ContextError;

fn weather_model(ctx: &mut Context<SimpleScalar>) -> Result<f64, ContextError> {
    // Sample weather type (sunny=1, cloudy=0)
    let sunny = ctx.sample("weather", &bernoulli(0.7))?;

    // Temperature depends on weather
    let temp = if sunny.to_f64() == 1.0 {
        ctx.sample("temp", &normal(25.0, 3.0))? // warm and stable
    } else {
        ctx.sample("temp", &normal(18.0, 5.0))? // cool and variable
    };

    Ok(temp.to_f64())
}
```

### Conditioning on Observations

Use observations to perform Bayesian inference:

```rust
use aleator::inference::{infer, InferenceConfig};
use aleator::{normal, Context, Scalar, SimpleScalar};

let config = InferenceConfig::new(1000);
let posterior = infer(|ctx: &mut Context<SimpleScalar>| {
    // Prior belief: average skill is 100
    let skill = ctx.sample("skill", &normal(100.0, 15.0))?;

    // Observe actual performance
    ctx.observe("game1", &normal(skill.to_f64(), 10.0), 118.0)?;
    ctx.observe("game2", &normal(skill.to_f64(), 10.0), 124.0)?;

    Ok(skill.to_f64())  // Return posterior samples
}, config).unwrap();
```

## Architecture

Aleator is organized as a workspace with three crates:

- **aleator**: High-level API for probabilistic programming
- **aleator-core**: Core distributions and computation backend
- **aleator-derive**: Procedural macros for model definition

The design separates concerns while maintaining simplicity:

```mermaid
graph TD
    A["aleator<br/>User-facing API"]
    B["aleator-core<br/>Distributions & Backend"]
    C["aleator-derive<br/>Macro support"]

    A --> B
    B --> C

    style A fill:#e1f5fe
    style B fill:#f3e5f5
    style C fill:#fff3e0
```

## Examples

### A/B Testing

```rust
use aleator::inference::{infer, InferenceConfig};
use aleator::{beta, normal, Context, Scalar, SimpleScalar};

let config = InferenceConfig::new(1000);
let samples = infer(|ctx: &mut Context<SimpleScalar>| {
    // Priors for conversion rates
    let rate_a = ctx.sample("rate_a", &beta(1.0, 1.0))?;
    let rate_b = ctx.sample("rate_b", &beta(1.0, 1.0))?;

    // Observed summary statistics (approximation)
    // A: 45/1000 = 0.045, B: 58/1000 = 0.058
    ctx.observe("obs_a", &normal(rate_a.to_f64(), 0.01), 0.045)?;
    ctx.observe("obs_b", &normal(rate_b.to_f64(), 0.01), 0.058)?;

    Ok(rate_b.to_f64() - rate_a.to_f64())  // Difference in rates
}, config).unwrap();

let better_count = samples.samples.iter()
    .filter(|diff| **diff > 0.0)
    .count();
println!("P(B > A) = {:.1}%", 100.0 * better_count as f64 / 1000.0);
```

## Roadmap

- **v0.2**: NUTS sampler with finite difference gradients
- **v0.3**: Burn integration for autodiff-powered HMC/NUTS
- **v0.4**: Variational inference (ADVI)
- **v0.5**: Deep probabilistic models

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

## Contributing

Contributions are welcome! Please read our [contributing guidelines](CONTRIBUTING.md) first.

## Acknowledgments

Inspired by [Pyro](https://pyro.ai/) and the broader probabilistic programming community.
