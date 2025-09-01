# aleator-distributions

Probability distributions with factory functions and fast scalar sampling for Aleator probabilistic programming.

## What This Crate Provides

This crate implements probability distributions needed for probabilistic programming. Each distribution supports sampling, log probability computation, and provides a simple factory function interface. All operations work directly with `f64` values - no tensors, no backends, just fast scalar math.

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-distributions = "0.1"
```

Use distributions via factory functions:

```rust
use aleator_distributions::{normal, beta, categorical, Distribution};
use aleator_distributions::sampling::new_rng;

let mut rng = new_rng();

// Continuous distributions
let norm = normal(0.0, 1.0);
let sample = norm.sample(&mut rng);
let log_p = norm.log_prob(0.5);

// Discrete distributions  
let cat = categorical(&[0.2, 0.3, 0.5]);
let outcome = cat.sample(&mut rng);
```

## Available Distributions

### Continuous

- `normal(mean, std)` - Normal/Gaussian distribution
- `uniform(min, max)` - Uniform on [min, max)
- `beta(alpha, beta)` - Beta distribution on [0, 1]
- `gamma(shape, rate)` - Gamma distribution (shape-rate parameterization)
- `cauchy(location, scale)` - Cauchy distribution
- `student_t(df)` - Student's t-distribution  
- `laplace(location, scale)` - Laplace distribution
- `lognormal(mu, sigma)` - Log-normal distribution
- `weibull(shape, scale)` - Weibull distribution
- `half_cauchy(scale)` - Half-Cauchy (positive support)
- `inverse_gamma(shape, rate)` - Inverse gamma
- `chi_square(df)` - Chi-square distribution  
- `f_distribution(df1, df2)` - F-distribution
- `logistic(location, scale)` - Logistic distribution

### Discrete

- `bernoulli(p)` - Binary outcomes (returns 0.0 or 1.0)
- `binomial(n, p)` - Number of successes in n trials
- `categorical(weights)` - Discrete categories (returns index as f64)
- `discrete_uniform(min, max)` - Uniform on integers
- `geometric(p)` - Number of failures before success
- `negative_binomial(r, p)` - Number of failures before r successes

### Specialized Constructors

- `standard_normal()` - N(0, 1)
- `standard_uniform()` - U(0, 1)
- `exponential(rate)` - Exponential distribution (special case of Gamma)
- `fair_coin()` - Bernoulli(0.5)
- `uniform_categorical(n)` - Uniform over n categories

## Core Traits

### Distribution

All distributions implement the `Distribution` trait:

```rust
pub trait Distribution: Send + Sync {
    type Value;
    type Params: Copy + Send + Sync;

    fn sample(&self, rng: &mut fastrand::Rng) -> Self::Value;
    fn log_prob(&self, value: Self::Value) -> Self::Value;
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError>;
    fn type_name(&self) -> &'static str;
    
    // Optional bulk sampling method
    fn sample_n(&self, rng: &mut fastrand::Rng, n: usize) -> Vec<Self::Value> {
        (0..n).map(|_| self.sample(rng)).collect()
    }
}
```

### DiscreteDistribution

Discrete distributions also implement:

```rust
pub trait DiscreteDistribution: Distribution {
    fn support(&self) -> Vec<Self::Value>;
    fn support_size(&self) -> usize;
    fn has_tractable_support(&self) -> bool; // true if support_size() <= 10
}
```

## Sampling Utilities

The crate provides RNG management helpers:

```rust
use aleator_distributions::sampling::{new_rng, new_rng_seeded};

// Default RNG (uses system entropy)
let mut rng = new_rng();

// Seeded RNG for reproducibility
let mut rng = new_rng_seeded(42);

// Additional utilities
use aleator_distributions::sampling::{thread_rng, seeded_rng, fork_rng};
let mut rng1 = thread_rng();
let mut rng2 = seeded_rng(123);
let rng3 = fork_rng(&rng1); // Independent stream from existing RNG
```

## Factory Functions

Factory functions provide the cleanest API:

```rust
// Mathematical notation style
let prior = normal(0.0, 10.0);
let likelihood = gamma(2.0, 2.0);

// Works well for model definition
let model_params = vec![
    normal(-2.0, 1.0),
    normal(2.0, 1.0),
];
```

## Distribution Information

Each distribution provides metadata via `dist_info()`:

```rust
use aleator_distributions::{normal, Distribution};

let dist = normal(0.0, 1.0);
let info = dist.dist_info().unwrap();

println!("Type: {}", info.type_name);        // "Normal"  
println!("Type ID: {}", info.type_id);       // Numeric ID for fast dispatch
```

### Type IDs for Performance

Distributions have numeric type IDs for efficient dispatch:

```rust
use aleator_distributions::type_ids;

// Fast integer comparison instead of string matching
match dist.dist_info().unwrap().type_id {
    type_ids::NORMAL => { /* handle normal */ }
    type_ids::BETA => { /* handle beta */ }
    _ => { /* handle other */ }
}
```

## Error Handling

### Construction Errors

Factory functions panic with clear messages for invalid parameters:

```rust
// These panic with descriptive errors
let bad = normal(0.0, -1.0);    // "Standard deviation must be positive, got -1"
let bad = beta(-1.0, 1.0);      // "Alpha parameter must be positive"  
let bad = categorical(&[]);      // "Categorical needs at least one weight"
```

### Try Constructors

For fallible contexts, use `try_new` methods:

```rust
use aleator_distributions::Normal;

match Normal::try_new(0.0, -1.0) {
    Ok(dist) => { /* use distribution */ }
    Err(e) => { /* handle error */ }
}
```

## Performance Characteristics

Optimized for scalar operations in probabilistic programming contexts:

- **Normal sampling**: ~3-5ns per sample (ziggurat algorithm)
- **Gamma sampling**: ~8-12ns per sample  
- **Categorical sampling**: ~5-8ns per sample
- **Beta sampling**: ~12-15ns per sample

Log probability computation:

- **Normal log_prob**: ~2-3ns (precomputed constants)
- **Gamma log_prob**: ~5-8ns
- **Categorical log_prob**: ~1-2ns
- **Beta log_prob**: ~6-10ns

## Memory Efficiency

All distributions are stack-allocated with minimal overhead:

- **Normal**: 32 bytes (includes precomputed values)
- **Beta**: 16 bytes
- **Categorical**: 16 bytes + weight storage
- **Gamma**: 16 bytes

## Design Principles

### Scalar-First Architecture

Works directly with `f64` values, avoiding tensor overhead:

```rust
// Direct scalar operations
let value: f64 = dist.sample(&mut rng);
let log_p: f64 = dist.log_prob(value);

// No tensor abstractions
// No backend configuration  
// No shape management
```

### Factory Functions Over Builders

Factory functions mirror mathematical notation:

```rust
// Clean mathematical notation
let model = normal(0.0, 1.0);

// Avoid verbose builders
// let model = NormalBuilder::new().mean(0.0).std(1.0).build()?;
```

### Panic for Construction Invariants

Distribution parameters are typically constants, so construction errors are programming bugs:

```rust
// These catch errors early with clear messages
let dist = normal(0.0, 1.0);   // OK
let dist = normal(0.0, 0.0);   // Panics: "Standard deviation must be positive"
```

### Performance Over Generality

Optimized for the 80% use case of scalar probabilistic programming:
- Direct `f64` operations
- Precomputed constants where beneficial
- Minimal indirection and allocation

## Integration with Aleator

Distributions integrate seamlessly with Aleator contexts:

```rust
use aleator_model::Context;
use aleator_distributions::{normal, beta};

// In probabilistic models
fn model(ctx: &mut impl Context) -> Result<(), ContextError> {
    let p = ctx.sample(&beta(1.0, 1.0))?;
    let obs = ctx.sample(&normal(0.0, 1.0))?;
    ctx.observe(&normal(p, 1.0), obs)?;
    Ok(())
}
```

The addressing system automatically handles distribution type IDs for efficient MCMC replay.

## Numerical Stability

Implementations use numerically stable algorithms where needed:

- **Normal**: Standard Box-Muller and ziggurat methods
- **Gamma**: Acceptance-rejection for shape < 1, squeeze acceptance for shape >= 1
- **Beta**: Kumaraswamy approximation and acceptance-rejection
- **Categorical**: Stable normalization and alias method for large categories

## See Also

- [aleator-model](../aleator-model) - Context trait for using distributions in models
- [aleator-math](../aleator-math) - Special functions and numerical utilities
- [aleator-mcmc](../aleator-mcmc) - MCMC sampling using these distributions
- [aleator-address](../aleator-address) - Internal type ID system for efficient dispatch