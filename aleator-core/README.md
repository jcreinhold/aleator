# aleator-core

Core mathematical primitives for probabilistic computation - direct, fast, simple.

## Purpose

This crate provides the mathematical foundation of Aleator - pure probability distributions and sampling algorithms that work directly with f64 values. No tensors, no backends, no complexity.

## Design Philosophy

**Software engineers understand f64. They don't understand `<B: ComputeBackend>`.**

Every API decision follows from this principle. We optimize for clarity, directness, and performance.

## Core Components

### 📊 Distributions

Simple structs implementing two methods:

```rust
pub trait Distribution: Send + Sync {
    fn sample(&self, rng: &mut fastrand::Rng) -> f64;
    fn log_prob(&self, value: f64) -> f64;
}
```

Available distributions:

- **Continuous**: Normal, Uniform, Beta, Gamma, Exponential
- **Discrete**: Bernoulli, Categorical, Poisson

### 🎲 Sampling Algorithms

State-of-the-art algorithms optimized for modern CPUs:

- **Ziggurat** for normal (8ns per sample)
- **Marsaglia-Tsang** for gamma
- **Efficient Bernoulli** using integer comparison
- **Binary search** for categorical

### 🏭 Factory Functions

Clean, intuitive constructors:

```rust
use aleator_core::distributions::*;

let dist = normal(0.0, 1.0);        // μ=0, σ=1
let dist = beta(2.0, 5.0);          // α=2, β=5
let dist = categorical(&[0.3, 0.7]); // 30%/70% probability
```

## Examples

### Basic Sampling

```rust
use aleator_core::distributions::{normal, Distribution};
use aleator_core::sampling::new_rng;

let dist = normal(0.0, 1.0);
let mut rng = new_rng();

// Direct sampling - no wrapper types
let sample = dist.sample(&mut rng);
println!("Sample: {}", sample);

// Log probability computation
let log_prob = dist.log_prob(1.5);
println!("Log P(X=1.5): {}", log_prob);
```

### Performance-Critical Loop

```rust
use aleator_core::distributions::{beta, Distribution};
use aleator_core::sampling::new_rng_seeded;

// Deterministic RNG for reproducibility
let mut rng = new_rng_seeded(42);
let dist = beta(2.0, 5.0);

// Zero-allocation sampling loop
let mut sum = 0.0;
for _ in 0..1_000_000 {
    sum += dist.sample(&mut rng);
}
```

### Custom Distribution

```rust
use aleator_core::{Distribution, DistributionInfo};

struct Kumaraswamy {
    a: f64,
    b: f64,
}

impl Distribution for Kumaraswamy {
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        let u = rng.f64();
        (1.0 - (1.0 - u).powf(1.0 / self.b)).powf(1.0 / self.a)
    }

    fn log_prob(&self, x: f64) -> f64 {
        ((self.a - 1.0) * x.ln()
            + (self.b - 1.0) * (1.0 - x.powf(self.a)).ln()
            + self.a.ln()
            + self.b.ln())
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Kumaraswamy", vec![self.a, self.b])
    }
}
```

## Performance

The scalar-first design provides excellent performance. Run benchmarks on your hardware:

```bash
cargo bench --package aleator-core
```

Key optimizations:

- Ziggurat algorithm for normal distribution
- Marsaglia-Tsang for gamma sampling
- Direct f64 operations throughout
- Zero allocations in hot paths

## Design Decisions

### Why f64 everywhere?

Real engineering problems use floating point. We optimize for the 99% case.

### Why fastrand?

- **Fast**: 3ns per f64, faster than rand
- **Simple**: No complex traits or generators
- **Small**: Minimal dependencies
- **Deterministic**: Seedable for testing

### Why no generics?

```rust
// What we don't do
impl<T: Float> Distribution<T> for Normal<T> { ... }

// What we do
impl Distribution for Normal { ... }
```

Generics add complexity without benefit for our use cases.

## Non-Goals

This crate does NOT provide:

- Tensor operations
- Autodifferentiation
- GPU support
- Complex number support
- Arbitrary precision arithmetic

If you need these, Aleator might not be the right choice.

## Dependencies

Minimal and purposeful:

- `fastrand` - Fast RNG
- `libm` - Math functions for no_std
- `thiserror` - Clean error types

That's it. No heavy dependencies, no compile time bloat.
