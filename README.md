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
use aleator::Context;
use aleator_core::backend::{NativeBackend, TensorOps};
use aleator_core::distributions::normal;

// Model daily temperature with uncertainty
let config = InferenceConfig::new(1000);
let samples = infer(|ctx: &mut Context<NativeBackend>| {
    let backend = NativeBackend::new();
    let temp = ctx.sample("temperature", &normal(&backend, 20.0, 5.0))?;
    Ok(temp.as_scalar())
}, config).unwrap();

println!("Average temperature: {:.1}°C",
    samples.samples.iter().sum::<f64>() / 1000.0);
```

## Core Concepts

### Distributions

Create distributions using factory functions:

```rust
use aleator_core::backend::{NativeBackend, TensorOps};
use aleator_core::distributions::{normal, uniform, gamma, beta, bernoulli, categorical};

let backend = NativeBackend::<f64>::new();
let temperature = normal(&backend, 20.0, 5.0);      // mean=20°C, std=5°C
let probability = uniform(&backend, 0.0, 1.0);      // uniform between 0 and 1
let rate = gamma(&backend, 2.0, 1.0);              // shape=2, rate=1
let coin = bernoulli(&backend, 0.5);              // fair coin flip
```

### Probabilistic Programs

Define models as functions that use an executor:

```rust
use aleator::context::ContextError;
use aleator::Context;
use aleator_core::backend::{NativeBackend, TensorOps};
use aleator_core::distributions::{bernoulli, normal};

fn weather_model(ctx: &mut Context<NativeBackend>) -> Result<f64, ContextError> {
    let backend = NativeBackend::<f64>::new();
    
    // Sample weather type (sunny=1, cloudy=0)
    let sunny = ctx.sample("weather", &bernoulli(&backend, 0.7))?;

    // Temperature depends on weather
    let temp = if sunny.as_scalar() == 1.0 {
        ctx.sample("temp", &normal(&backend, 25.0, 3.0))? // warm and stable
    } else {
        ctx.sample("temp", &normal(&backend, 18.0, 5.0))? // cool and variable
    };

    Ok(temp.as_scalar())
}
```

### Conditioning on Observations

Use observations to perform Bayesian inference:

```rust
use aleator::inference::{infer, InferenceConfig};
use aleator::Context;
use aleator_core::backend::{NativeBackend, TensorOps};
use aleator_core::distributions::normal;

let config = InferenceConfig::new(1000);
let posterior = infer(|ctx: &mut Context<NativeBackend>| {
    let backend = NativeBackend::new();
    // Prior belief: average skill is 100
    let skill = ctx.sample("skill", &normal(&backend, 100.0, 15.0))?;

    // Observe actual performance
    ctx.observe("game1", &normal(&backend, skill.as_scalar(), 10.0), backend.scalar(118.0))?;
    ctx.observe("game2", &normal(&backend, skill.as_scalar(), 10.0), backend.scalar(124.0))?;

    Ok(skill.as_scalar())  // Return posterior samples
}, config).unwrap();
```

## Documentation

### Quick Start

- **[Getting Started](docs/TUTORIALS.md)**: Learn through hands-on examples
- **[Core Concepts](docs/CONCEPTS.md)**: Quick reference guide

### In-Depth Guides

- **[About Probabilistic Programming](docs/about-probabilistic-programming.md)**: Why write programs that express uncertainty?
- **[About Bayesian Inference](docs/about-bayesian-inference.md)**: The detective story of data
- **[About Uncertainty Quantification](docs/about-uncertainty-quantification.md)**: Knowing what you don't know

### Technical Reference

- **[Architecture](docs/ARCHITECTURE.md)**: Technical design and implementation
- **[Inference Guide](docs/INFERENCE.md)**: Algorithm details and trade-offs

## Examples

Work through our progressive tutorials:

1. **Weather Prediction** (`tutorial_01`): Your first probabilistic program
2. **Uncertainty Modeling** (`tutorial_03`): Real-world measurement uncertainty
3. **Linear Predictions** (`tutorial_04`): Bayesian linear regression

Run examples with:

```bash
cargo run --example tutorial_01_weather_prediction
```

### Real-World Example: A/B Testing

```rust
use aleator::inference::{infer, InferenceConfig};
use aleator::Context;
use aleator_core::backend::{NativeBackend, TensorOps};
use aleator_core::distributions::{beta, normal};

let config = InferenceConfig::new(1000);
let samples = infer(|ctx: &mut Context<NativeBackend>| {
    let backend = NativeBackend::new();
    // Priors for conversion rates
    let rate_a = ctx.sample("rate_a", &beta(&backend, 1.0, 1.0))?;
    let rate_b = ctx.sample("rate_b", &beta(&backend, 1.0, 1.0))?;

    // Observed summary statistics (approximation)
    // A: 45/1000 = 0.045, B: 58/1000 = 0.058
    ctx.observe("obs_a", &normal(&backend, rate_a.as_scalar(), 0.01), backend.scalar(0.045))?;
    ctx.observe("obs_b", &normal(&backend, rate_b.as_scalar(), 0.01), backend.scalar(0.058))?;

    Ok(rate_b.as_scalar() - rate_a.as_scalar())  // Difference in rates
}, config).unwrap();

let better_count = samples.samples.iter()
    .filter(|diff| **diff > 0.0)
    .count();
println!("P(B > A) = {:.1}%", 100.0 * better_count as f64 / 1000.0);
```

## Architecture

Aleator is organized as a workspace with focused crates:

- **aleator**: High-level API and inference algorithms
- **aleator-core**: Core distributions and computation backend
- **aleator-derive**: Procedural macros for model definition
- **aleator-py**: Python bindings (optional)

See [ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed design documentation.

## Roadmap

- **v0.2**: NUTS sampler with finite difference gradients
- **v0.3**: Burn integration for autodiff-powered HMC/NUTS
- **v0.4**: Variational inference (ADVI)
- **v0.5**: Deep probabilistic models

## License

Licensed under the MIT license.

## Contributing

Contributions are welcome! Please read our [contributing guidelines](CONTRIBUTING.md) first.

## Acknowledgments

Inspired by [Pyro](https://pyro.ai/) and the broader probabilistic programming community.
