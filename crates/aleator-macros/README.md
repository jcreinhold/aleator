# aleator-derive

Procedural macros for defining probabilistic models with minimal boilerplate.

## What This Crate Provides

The `Model` derive macro generates sampling and log probability methods from a declarative model specification. Instead of manually implementing these methods, you annotate struct fields with their prior distributions.

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-derive = "0.1"
```

Define a model:

```rust
use aleator_derive::Model;
use aleator_core::sampling::new_rng;

#[derive(Model)]
struct CoinFlips {
    #[param(prior = "beta(1.0, 1.0)")]
    bias: f64,

    #[data]
    observations: Vec<bool>,
}

// The macro generates these methods
let mut rng = new_rng();
let prior_sample = CoinFlips::sample(&mut rng);
let log_p = prior_sample.log_prob();
```

## Field Attributes

### Parameters: `#[param(prior = "...")]`

Marks a field as a model parameter with a prior distribution:

```rust
#[param(prior = "normal(0.0, 1.0)")]
mean: f64,

#[param(prior = "gamma(2.0, 2.0)")]
precision: f64,
```

Supported distributions:

- `normal(mean, std_dev)` - Normal/Gaussian
- `beta(alpha, beta)` - Beta distribution
- `gamma(shape, rate)` - Gamma distribution
- `uniform(min, max)` - Uniform distribution
- `exponential(rate)` - Exponential distribution
- `bernoulli(p)` - Bernoulli (binary)
- `categorical(weights)` - Discrete categorical

### Data: `#[data]`

Marks a field as observed data that won't be sampled:

```rust
#[data]
measurements: Vec<f64>,

#[data]
categories: Vec<usize>,
```

## Generated Methods

The macro generates the following methods:

```rust
impl YourModel {
    // Sample from prior distributions
    fn sample(rng: &mut fastrand::Rng) -> Self;

    // Compute log probability of current values
    fn log_prob(&self) -> f64;

    // Get parameter names for diagnostics
    fn param_names() -> &'static [&'static str];

    // Get prior specifications
    fn param_priors() -> HashMap<&'static str, &'static str>;
}
```

## Complete Example

Linear regression with uncertain parameters:

```rust
use aleator_derive::Model;
use aleator_core::sampling::new_rng;

#[derive(Model)]
struct LinearRegression {
    #[param(prior = "normal(0.0, 10.0)")]
    intercept: f64,

    #[param(prior = "normal(0.0, 5.0)")]
    slope: f64,

    #[param(prior = "gamma(2.0, 2.0)")]
    noise_std: f64,

    #[data]
    x_values: Vec<f64>,

    #[data]
    y_values: Vec<f64>,
}

// Sample from prior
let mut rng = new_rng();
let model = LinearRegression::sample(&mut rng);

println!("Sampled intercept: {}", model.intercept);
println!("Sampled slope: {}", model.slope);
println!("Log probability: {}", model.log_prob());

// Use with MCMC
impl LinearRegression {
    fn likelihood(&self) -> f64 {
        // Custom likelihood using data fields
        self.x_values.iter().zip(&self.y_values)
            .map(|(x, y)| {
                let predicted = self.intercept + self.slope * x;
                normal(predicted, self.noise_std).log_prob(*y)
            })
            .sum()
    }
}
```

## How It Works

The macro parses your struct definition and generates:

1. **Sample method**: Calls the appropriate distribution's `sample()` for each parameter
2. **Log probability**: Sums log probabilities from all parameter priors
3. **Metadata**: Extracts field names and prior specifications for diagnostics

The generated code is straightforward Rust with no hidden complexity:

```rust
// What the macro generates (simplified)
impl YourModel {
    fn sample(rng: &mut fastrand::Rng) -> Self {
        Self {
            param1: normal(0.0, 1.0).sample(rng),
            param2: gamma(2.0, 2.0).sample(rng),
            data: Vec::new(), // Data fields get default values
        }
    }

    fn log_prob(&self) -> f64 {
        normal(0.0, 1.0).log_prob(self.param1) + gamma(2.0, 2.0).log_prob(self.param2)
    }
}
```

## Design Decisions

### Why Strings for Distributions?

Using strings like `"normal(0.0, 1.0)"` instead of types allows:

- Natural mathematical notation
- Easy parsing of parameters
- No need for const generics or complex type parameters
- Clear error messages at compile time

### Compile-Time Validation

The macro validates:

- Distribution names are recognized
- Parameter counts are correct
- Field types are compatible (must be `f64`)

Errors appear at compile time with helpful messages.

### No Runtime Overhead

The generated code directly calls distribution functions. There's no parsing at runtime, no dynamic dispatch, and no allocation beyond what manual code would require.

## Limitations

- Only supports `f64` parameters (the common case)
- Prior specifications must be literals (not variables)
- No conditional priors or hierarchical specifications
- Data fields must implement `Default`

For complex models with dynamic structure, implement the `Program` trait directly.

## See Also

- [aleator-distributions](../aleator-distributions) - Distribution implementations
- [aleator-mcmc](../aleator-mcmc) - Use derived models with MCMC
- [Examples](examples/) - More usage patterns
