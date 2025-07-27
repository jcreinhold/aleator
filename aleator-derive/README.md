# aleator-derive

Derive macros for declarative probabilistic models in Aleator.

## Purpose

This crate provides the `Model` derive macro that makes probabilistic programming accessible to software engineers. Instead of manually writing sampling and log probability code, you declare your model structure and let the macro handle the boilerplate.

## Example

```rust
use aleator_derive::Model;
use aleator_core::sampling::new_rng;

#[derive(Model)]
struct CoinFlipExperiment {
    #[param(prior = "beta(1.0, 1.0)")]
    bias: f64,

    #[param(prior = "gamma(2.0, 1.0)")]
    observation_noise: f64,

    #[data]
    flips: Vec<bool>,
}

// Generated methods - clean and simple
let mut rng = new_rng();
let model = CoinFlipExperiment::sample(&mut rng);
let log_prob = model.log_prob();

// Introspection
assert_eq!(CoinFlipExperiment::param_names(), &["bias", "observation_noise"]);
```

## Attributes

### `#[param(prior = "distribution")]`

Marks a field as a model parameter with a prior distribution. The distribution string uses Aleator's factory function syntax.

Supported distributions:

- `normal(mean, std)`
- `beta(alpha, beta)`
- `gamma(shape, rate)`
- `uniform(low, high)`
- `exponential(rate)`
- `bernoulli(p)`
- `categorical(weights)`

### `#[data]`

Marks a field as observed data. Data fields are not sampled but can be used in the model's likelihood.

## Generated Methods

The macro generates:

- `sample(&mut rng) -> Self` - Sample from prior distributions
- `log_prob(&self) -> f64` - Compute total log probability
- `param_names() -> &'static [&'static str]` - Get parameter names
- `param_priors() -> HashMap<&'static str, &'static str>` - Get prior specifications
- `Default` implementation (if not already derived)

## Design Philosophy

**Declarative over Imperative**: Describe what your model is, not how to compute it.

**Zero Magic**: The generated code is straightforward Rust that you could have written by hand.

**Type Safe**: All distributions are validated at compile time.

## Use Cases

Perfect for:

- A/B test analysis
- Sensor calibration
- Anomaly detection
- Capacity planning
- Any problem with uncertain parameters

Not designed for:

- Deep learning models
- High-dimensional state spaces
- Models requiring custom samplers

## Performance

The macro generates direct calls to Aleator's optimized distributions. No overhead beyond what you'd write manually.
