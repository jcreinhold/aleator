# Aleator: High-Performance Probabilistic Programming in Rust

Aleator is a probabilistic programming library optimized for software engineering use cases. Unlike tensor-based PPLs designed for machine learning, Aleator focuses on direct scalar operations for blazing-fast inference in production systems.

## ✨ Features

- **Scalar-First Design**: Direct f64 operations for minimal overhead
- **Zero-Cost Abstractions**: No tensor wrapping, no runtime dispatch
- **Fast MCMC Inference**: Optimized Metropolis-Hastings implementation
- **Hierarchical Modeling**: Efficient indexed addressing for complex models
- **Type-Safe Distributions**: Compile-time parameter validation
- **Python Bindings**: High-performance bindings via PyO3

## 📦 Installation

```toml
[dependencies]
aleator = "0.1"
```

For Python bindings:
```bash
pip install aleator
```

## 🚀 Quick Start

### Simple Coin Flip

```rust
use aleator::{Context, bernoulli, beta};
use aleator_core::backend::NativeBackend;

// Model a biased coin
let backend = NativeBackend::<f64>::new();
let mut ctx = Context::new(backend);

// Prior belief about coin fairness
let p = ctx.sample("p", &beta(&ctx.backend(), 1.0, 1.0))?;

// Observe some flips
ctx.observe("flip_1", &bernoulli(&ctx.backend(), p.as_scalar()), 
            ctx.backend().scalar(1.0))?;
ctx.observe("flip_2", &bernoulli(&ctx.backend(), p.as_scalar()), 
            ctx.backend().scalar(0.0))?;

println!("Log probability: {}", ctx.trace().total_log_prob());
```

### Metropolis-Hastings Inference

```rust
use aleator::inference::{metropolis_hastings, MHConfig};

// Define a model
fn coin_model(ctx: &mut Context<NativeBackend<f64>>) 
    -> Result<(), ContextError> 
{
    let p = ctx.sample("p", &beta(ctx.backend(), 1.0, 1.0))?;
    
    // Observed data: 7 heads, 3 tails
    let flips = vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    for (i, &flip) in flips.iter().enumerate() {
        ctx.observe(
            format!("flip_{}", i), 
            &bernoulli(ctx.backend(), p.as_scalar()),
            ctx.backend().scalar(flip)
        )?;
    }
    Ok(())
}

// Run inference
let backend = NativeBackend::<f64>::new();
let config = MHConfig::default().with_samples(10_000);
let samples = metropolis_hastings(&backend, coin_model, config)?;

// Analyze results
let p_samples: Vec<f64> = samples.iter()
    .map(|s| s.get("p").unwrap())
    .collect();
println!("Posterior mean: {:.3}", mean(&p_samples));
```

## 🏗️ Architecture

Aleator is designed for production use cases where performance matters:

### Scalar-First Operations
- All distributions work directly with `f64` values
- No tensor abstraction overhead
- Optimized for CPU cache efficiency

### Efficient Trace Management
- Copy-on-write trace updates
- Arena allocation for cache locality
- Fast address hashing with FxHash

### Extensible Backend System
- `ComputeBackend` trait for future autodiff support
- Native backend optimized for inference
- Clean separation of concerns

## 📊 Performance

The scalar-first architecture is designed for optimal performance:

- **Direct Operations**: Working with f64 values directly instead of tensor wrappers
- **Optimized Algorithms**: Ziggurat (normal), Marsaglia-Tsang (gamma), specialized beta sampling  
- **Minimal Overhead**: Thin abstraction layer over mathematical operations

Run `cargo bench` to measure performance on your system.

## 🔧 Advanced Usage

### Hierarchical Models

```rust
// Efficient hierarchical addressing
for school in 0..n_schools {
    let school_mean = ctx.sample(
        ("school_mean", school as u32),
        &normal(ctx.backend(), 0.0, 5.0)
    )?;
    
    for student in 0..n_students {
        ctx.observe(
            ("score", school as u32 * 100 + student as u32),
            &normal(ctx.backend(), school_mean.as_scalar(), 1.0),
            scores[school][student]
        )?;
    }
}
```

### Custom Distributions

```rust
use aleator_core::distributions::{Distribution, DistributionError};

struct MyDistribution {
    // parameters
}

impl<B: ComputeBackend> Distribution<B> for MyDistribution {
    fn sample(&self, rng: &mut fastrand::Rng) -> B::Tensor {
        // implementation
    }
    
    fn log_prob(&self, x: &B::Tensor) -> Result<B::Tensor, DistributionError> {
        // implementation
    }
}
```

## 🐍 Python Bindings

```python
import aleator

# Simple API - no backend needed
ctx = aleator.Context()
x = ctx.sample("x", aleator.normal(0, 1))
y = ctx.sample("y", aleator.normal(x, 0.5))

# MCMC inference
def model(ctx):
    mu = ctx.sample("mu", aleator.normal(0, 10))
    for i, obs in enumerate(data):
        ctx.observe(f"obs_{i}", aleator.normal(mu, 1), obs)

sampler = aleator.MetropolisHastings(model)
result = sampler.run(data)
print(f"Posterior mean: {result.samples['mu'].mean():.3f}")
```

## 📚 Documentation

- [API Documentation](https://docs.rs/aleator)
- [User Guide](https://github.com/aleator-systems/aleator/wiki)
- [Examples](https://github.com/aleator-systems/aleator/tree/main/examples)

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

## 🙏 Acknowledgments

Aleator is inspired by:
- [Pyro](https://pyro.ai/) - Deep universal probabilistic programming
- [Stan](https://mc-stan.org/) - Statistical modeling and computation
- [Turing.jl](https://turing.ml/) - Probabilistic programming in Julia

Special thanks to the Rust community for excellent crates like `fastrand`, `thiserror`, and `PyO3`.