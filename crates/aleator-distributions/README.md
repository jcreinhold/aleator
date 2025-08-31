# aleator-distributions

Probability distributions with factory functions and fast sampling.

## What This Crate Provides

This crate implements all standard probability distributions needed for probabilistic programming. Each distribution supports sampling, log probability computation, and provides a simple factory function interface. All operations work directly with `f64` values - no tensors, no backends.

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
let cat = categorical(vec![0.2, 0.3, 0.5]);
let outcome = cat.sample(&mut rng);
```

## Available Distributions

### Continuous

- `normal(mean, std)` - Normal/Gaussian
- `uniform(min, max)` - Uniform on [min, max)
- `beta(alpha, beta)` - Beta distribution
- `gamma(shape, rate)` - Gamma distribution
- `cauchy(location, scale)` - Cauchy distribution
- `student_t(df, loc, scale)` - Student's t-distribution
- `laplace(location, scale)` - Laplace distribution
- `log_normal(mean, std)` - Log-normal distribution
- `weibull(shape, scale)` - Weibull distribution
- `half_cauchy(scale)` - Half-Cauchy (positive support)
- `inverse_gamma(shape, scale)` - Inverse gamma
- `chi_square(df)` - Chi-square distribution
- `f_distribution(df1, df2)` - F-distribution
- `logistic(location, scale)` - Logistic distribution

### Discrete

- `bernoulli(p)` - Binary outcomes
- `binomial(n, p)` - Number of successes in n trials
- `categorical(weights)` - Discrete categories
- `discrete_uniform(min, max)` - Uniform on integers
- `geometric(p)` - Number of failures before success
- `negative_binomial(r, p)` - Number of failures before r successes

## Core Traits

### Distribution

All distributions implement the `Distribution` trait:

```rust
pub trait Distribution {
    fn sample(&self, rng: &mut fastrand::Rng) -> f64;
    fn log_prob(&self, value: f64) -> f64;
}
```

### DiscreteDistribution

Discrete distributions also implement:

```rust
pub trait DiscreteDistribution: Distribution {
    fn pmf(&self, k: usize) -> f64;
    fn cdf(&self, k: usize) -> f64;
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

// Thread-local RNG for parallel sampling
thread_local! {
    static RNG: RefCell<fastrand::Rng> = RefCell::new(new_rng());
}
```

## Factory Functions

Factory functions are the primary API:

```rust
// Clean, readable model code
let prior = normal(0.0, 10.0);
let likelihood = gamma(2.0, 2.0);

// No need for builders or type parameters
let mixture = vec![
    normal(-2.0, 1.0),
    normal(2.0, 1.0),
];
```

Compare to builder pattern:

```rust
// What we avoid:
let dist = NormalBuilder::new()
    .mean(0.0)
    .std(10.0)
    .build()?;
```

## Performance

Sampling benchmarks (M5 Pro):

- Normal: ~3ns per sample
- Gamma: ~8ns per sample  
- Categorical: ~5ns per sample
- Beta: ~12ns per sample

Log probability benchmarks:

- Normal: ~2ns
- Gamma: ~6ns
- Categorical: ~1ns
- Beta: ~8ns

## Numerical Stability

All implementations use numerically stable algorithms:

```rust
// Log probability for Normal uses log1p for small values
let log_p = -0.5 * z * z - log_sqrt_2pi - std.ln();

// Categorical uses log-sum-exp for normalization
let log_sum = log_sum_exp(&log_weights);

// Gamma uses Marsaglia-Tsang for shape >= 1
let sample = marsaglia_tsang(shape, rng);
```

## Distribution Information

Each distribution provides metadata:

```rust
use aleator_distributions::{DistributionInfo, normal};

let dist = normal(0.0, 1.0);
let info = dist.info();

println!("Type: {}", info.type_name);        // "Normal"
println!("Params: {:?}", info.parameters);   // {"mean": 0.0, "std": 1.0}
println!("Support: {:?}", info.support);     // Unbounded
```

## Error Handling

Invalid parameters panic with clear messages:

```rust
// These panic with descriptive errors
let bad = normal(0.0, -1.0);    // "Normal std must be positive"
let bad = beta(-1.0, 1.0);      // "Beta alpha must be positive"
let bad = categorical(vec![]);   // "Categorical needs at least one weight"
```

This follows Rust conventions - construction invariants are enforced via panic, while sampling errors return `Result` types when used through contexts.

## Design Decisions

### Why Factory Functions?

Factory functions provide the cleanest API for mathematical code. They mirror mathematical notation (`normal(0, 1)`) and eliminate boilerplate.

### Why Direct f64?

Working directly with scalars avoids abstraction overhead. Aleator models operate on individual parameters, not tensors. This keeps the implementation simple and fast.

### Why Panic on Invalid Parameters?

Distribution parameters are typically literals or computed once. Panicking on invalid construction catches errors early with clear messages, following the pattern of `Vec::with_capacity` and similar APIs.

## See Also

- [aleator-model](../aleator-model) - Uses distributions in probabilistic programs
- [aleator-math](../aleator-math) - Special functions used by distributions
- [Examples](examples/) - Distribution usage patterns
