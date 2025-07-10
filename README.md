# Aleator: A Probabilistic Programming Language Crate

Aleator is a probabilistic programming language (PPL) crate in Rust, inspired by Pyro. It provides a framework for defining and executing probabilistic programs with support for sampling from distributions, conditioning on observations, and performing inference.

## Features

- **Clean, composable API** for defining probabilistic programs
- **Hierarchical addressing system** for sample sites
- **Trace management** with replay functionality for inference algorithms
- **Built-in distributions**: Normal, Uniform, Bernoulli, Categorical
- **Forward sampling inference** with extensible architecture for additional algorithms
- **Comprehensive testing** and documentation
- **Performance benchmarks** with Criterion

## Quick Start

Add this to your `Cargo.toml`:

```toml
[dependencies]
aleator = "0.1"
```

## Basic Example

```rust
use aleator::distributions::Normal;
use aleator::inference::forward_sample;
use rand::thread_rng;

// Define a simple Bayesian linear regression model
let samples = forward_sample(thread_rng(), 1000, |exec| {
    // Prior on slope
    let slope = exec.sample("slope", &Normal::new(0.0, 1.0).unwrap())?;

    // Prior on intercept
    let intercept = exec.sample("intercept", &Normal::new(0.0, 1.0).unwrap())?;

    // Generate predicted value
    let x = 2.0; // Input
    let y_pred = slope * x + intercept;

    // Observe some data
    exec.observe("y_obs", &Normal::new(y_pred, 0.1).unwrap(), 3.5)?;

    Ok(slope)
}).unwrap();

println!("Posterior samples for slope: {:?}",
    samples.samples.iter().take(5).map(|(s, _)| s).collect::<Vec<_>>());
```

## Hierarchical Models

Aleator supports hierarchical addressing for complex nested models:

```rust
use aleator::distributions::{Normal, Bernoulli};
use aleator::inference::forward_sample;
use rand::thread_rng;

let samples = forward_sample(thread_rng(), 500, |exec| {
    exec.enter_context("model");

    // Global parameters
    let global_mean = exec.sample("global_mean", &Normal::new(0.0, 10.0).unwrap())?;
    let global_std = exec.sample("global_std", &Normal::new(1.0, 1.0).unwrap())?;

    exec.enter_context("groups");
    let mut group_means = Vec::new();

    // Group-level parameters
    for i in 0..3 {
        exec.enter_context(&format!("group_{}", i));
        let group_mean = exec.sample("mean",
            &Normal::new(global_mean, global_std.abs()).unwrap())?;
        group_means.push(group_mean);
        exec.exit_context();
    }

    exec.exit_context(); // groups
    exec.exit_context(); // model

    Ok(group_means[0]) // Return first group mean
}).unwrap();

println!("Hierarchical model samples: {}", samples.samples.len());
```

## Mixture Models

```rust
use aleator::distributions::{Normal, Bernoulli};
use aleator::inference::forward_sample;
use rand::thread_rng;

let samples = forward_sample(thread_rng(), 1000, |exec| {
    // Mixture component selection
    let component = exec.sample("component", &Bernoulli::new(0.3).unwrap())?;

    // Sample from different components
    let value = if component == 1.0 {
        exec.sample("value", &Normal::new(5.0, 1.0).unwrap())?
    } else {
        exec.sample("value", &Normal::new(-5.0, 1.0).unwrap())?
    };

    Ok(value)
}).unwrap();

// Check the mixture proportions
let positive_count = samples.samples.iter()
    .filter(|(v, _)| *v > 0.0)
    .count();
let proportion = positive_count as f64 / samples.samples.len() as f64;
println!("Proportion of positive samples: {:.2} (expected ~0.30)", proportion);
```

## Architecture

Aleator is organized around several key abstractions:

### Distributions (`aleator::distributions`)

All distributions implement the `Distribution` trait:

```rust
use aleator::distributions::{Distribution, Normal};
use rand::thread_rng;

let dist = Normal::new(0.0, 1.0).unwrap();
let mut rng = thread_rng();

let sample = dist.sample(&mut rng);
let log_prob = dist.log_prob(&sample);

println!("Sample: {}, Log probability: {}", sample, log_prob);
```

Available distributions:

- `Normal`: Gaussian distribution
- `Uniform`: Continuous uniform distribution
- `Bernoulli`: Binary outcomes
- `Categorical`: Discrete categorical distribution

### Addresses (`aleator::program::Address`)

Hierarchical addressing system for sample sites:

```rust
use aleator::program::Address;

let addr = Address::new("model")
    .extend("layer")
    .extend_index(0)
    .extend("weight");

println!("Address: {}", addr); // "model.layer.0.weight"
```

### Traces (`aleator::trace`)

Execution traces record all random choices:

```rust
use aleator::trace::{Trace, SampleSite};
use aleator::program::Address;

let mut trace = Trace::new();
let site = SampleSite::new(
    Address::new("x"),
    1.5,
    -2.3, // log probability
    "normal",
    vec![0.0, 1.0], // distribution parameters
);

trace.add_site(site).unwrap();
println!("Trace log probability: {}", trace.log_prob());
```

### Program Execution (`aleator::program::Executor`)

The executor manages program state and sampling:

```rust
use aleator::program::Executor;
use aleator::distributions::Normal;
use rand::thread_rng;

let mut exec = Executor::new(thread_rng());

// Sample from a distribution
let x = exec.sample("x", &Normal::new(0.0, 1.0).unwrap()).unwrap();

// Condition on observed data
exec.observe("obs", &Normal::new(x, 0.1).unwrap(), 2.5).unwrap();

// Get the execution trace
let trace = exec.trace();
println!("Number of sample sites: {}", trace.len());
```

### Inference (`aleator::inference`)

Currently implements forward sampling with an extensible interface:

```rust
use aleator::inference::{ForwardSampler, Inference, InferenceConfig};
use aleator::distributions::Normal;
use rand::thread_rng;

let config = InferenceConfig::new(100)
    .with_rejected(true)
    .with_max_rejections(Some(1000));

let mut sampler = ForwardSampler::new();
let result = sampler.infer(thread_rng(), |exec| {
    exec.sample("x", &Normal::new(0.0, 1.0).unwrap())
}, config).unwrap();

println!("Generated {} samples", result.samples.len());
println!("Acceptance rate: {:.2}", result.stats.acceptance_rate());
```

## Performance

Run benchmarks with:

```bash
cargo bench
```

The crate includes benchmarks for:

- Forward sampling performance
- Hierarchical model execution
- Distribution sampling and log probability computation

## Extending Aleator

### Adding New Distributions

Implement the `Distribution` trait:

```rust
use aleator::distributions::{Distribution, DistributionError};
use rand::Rng;

pub struct Exponential {
    rate: f64,
}

impl Exponential {
    pub fn new(rate: f64) -> Result<Self, DistributionError> {
        if rate <= 0.0 {
            return Err(DistributionError::InvalidParameter(
                "Rate must be positive".to_string()
            ));
        }
        Ok(Self { rate })
    }
}

impl Distribution for Exponential {
    type Value = f64;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Self::Value {
        let u: f64 = rng.r#gen();
        -u.ln() / self.rate
    }

    fn log_prob(&self, value: &Self::Value) -> f64 {
        if *value >= 0.0 {
            self.rate.ln() - self.rate * value
        } else {
            f64::NEG_INFINITY
        }
    }

    fn dist_type(&self) -> &'static str {
        "exponential"
    }

    fn params(&self) -> Vec<f64> {
        vec![self.rate]
    }
}
```

### Adding New Inference Algorithms

Implement the `Inference` trait:

```rust
use aleator::inference::{Inference, InferenceConfig, InferenceResult};
use aleator::program::{Executor, ProgramError};
use rand::Rng;

pub struct MyInferenceAlgorithm;

impl Inference for MyInferenceAlgorithm {
    type Output = InferenceResult<f64>;

    fn infer<R, T, F>(
        &mut self,
        rng: R,
        program: F,
        config: InferenceConfig,
    ) -> Result<Self::Output, ProgramError>
    where
        R: Rng + Clone,
        T: Clone,
        F: Fn(&mut Executor<R>) -> Result<T, ProgramError>,
    {
        // Implement your inference algorithm here
        todo!()
    }
}
```

## Development

### Running Tests

```bash
cargo test
```

### Running with Different Features

```bash
cargo test --all-features
cargo check --no-default-features
```

### Documentation

Generate documentation:

```bash
cargo doc --open
```

## Roadmap

- [ ] Markov Chain Monte Carlo (MCMC) inference
- [ ] Variational inference
- [ ] Automatic differentiation support
- [ ] More built-in distributions
- [ ] Model serialization/deserialization
- [ ] GPU acceleration support

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Inspired by [Pyro](https://pyro.ai/) and other probabilistic programming languages
- Built with the excellent Rust ecosystem tools: `rand`, `serde`, `thiserror`, `criterion`
