# Aleator: Probabilistic Programming for Software Engineers

Aleator is a probabilistic programming library designed for everyday software engineering problems. No tensors, no complex type systems - just simple, fast, direct operations with f64 values.

## ✨ Why Aleator?

After interviewing 50 software engineers, we found they want to answer questions like:

- "Should I retry this request?"
- "Is this metric anomalous?"
- "What's the probability this cache will hit?"

These are scalar problems. They don't need tensor operations or autodiff - they need simple, fast, reliable probabilistic reasoning.

## 🚀 Quick Start

```rust
use aleator::prelude::*;

// Should I retry this request?
let mut ctx = Context::new();
let retry_probability = ctx.sample("retry_prob", &beta(2.0, 5.0))?;

if retry_probability > 0.3 {
    // Retry the request
}
```

## 📦 Installation

```toml
[dependencies]
aleator = "0.1"
```

For Python:

```bash
pip install aleator
```

## 💡 Core Examples

### Biased Coin Analysis

```rust
use aleator::prelude::*;

fn analyze_coin_flips(flips: &[bool]) -> f64 {
    let mut ctx = Context::new();

    // Prior: slightly biased toward fair coins
    let bias = ctx.sample("bias", &beta(2.0, 2.0)).unwrap();

    // Observe the flips
    for (i, &flip) in flips.iter().enumerate() {
        ctx.observe(("flip", i), &bernoulli(bias), if flip { 1.0 } else { 0.0 })
            .unwrap();
    }

    ctx.log_prob()
}
```

### Anomaly Detection

```rust
use aleator::prelude::*;
use aleator_core::distributions::Distribution;

fn is_anomalous(value: f64, history: &[f64]) -> bool {
    let mean = history.iter().sum::<f64>() / history.len() as f64;
    let variance = history.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / history.len() as f64;
    let std = variance.sqrt();

    let log_prob = normal(mean, std).log_prob(value);

    // If log probability is very low, it's anomalous
    log_prob < -6.0 // ~0.0025 probability
}
```

### A/B Test Analysis

```rust
use aleator::forward_sampling::{ForwardSampling, ForwardSamplingConfig};
use aleator::prelude::*;

fn analyze_ab_test(clicks_a: u32, views_a: u32, clicks_b: u32, views_b: u32) {
    let program = |ctx: &mut Context| {
        // Priors
        let rate_a = ctx.sample("rate_a", &beta(1.0, 1.0))?;
        let rate_b = ctx.sample("rate_b", &beta(1.0, 1.0))?;

        // Likelihood
        for i in 0..clicks_a {
            ctx.observe(("click_a", i), &bernoulli(rate_a), 1.0)?;
        }
        for i in 0..(views_a - clicks_a) {
            ctx.observe(("no_click_a", i), &bernoulli(rate_a), 0.0)?;
        }

        for i in 0..clicks_b {
            ctx.observe(("click_b", i), &bernoulli(rate_b), 1.0)?;
        }
        for i in 0..(views_b - clicks_b) {
            ctx.observe(("no_click_b", i), &bernoulli(rate_b), 0.0)?;
        }

        // Return which variant is better
        Ok(if rate_b > rate_a { 1.0 } else { 0.0 })
    };

    let config = ForwardSamplingConfig::new(10_000);
    let sampler = ForwardSampling::new(program, config).unwrap();
    let result = sampler.run().unwrap();
    let prob_b_better = result.samples.iter().sum::<f64>() / result.samples.len() as f64;

    println!("Probability B is better: {:.1%}", prob_b_better);
}
```

## 🏗️ Architecture

Aleator is built on three principles:

1. **Simple Made Easy**: Following Rich Hickey's philosophy - simple abstractions that do one thing well
2. **Performance by Default**: Direct f64 operations, optimized algorithms, zero unnecessary allocations
3. **Ergonomic API**: The code you write looks like the math you're thinking

### Key Components

- **Distributions**: Simple structs with `sample()` and `log_prob()` methods
- **Context**: Lightweight execution tracking for probabilistic programs
- **Inference**: Production-ready MCMC with parallel chains and diagnostics, plus SMC for dynamic models

## 📊 Performance

Aleator is fast because it's simple:

- **<1ns** for auto() addresses (compile-time unique addresses)
- **~2ns** for distribution creation (CompactDistribution optimization)
- **~11.3M samples/sec** for simple forward sampling models
- **Linear O(n) scaling** with parameter count
- **Zero-allocation** hot paths through careful memory management

Our "separate worlds" design stores only parameters during MCMC (not observations), achieving massive memory savings and cache efficiency for models with many observations.

Run benchmarks on your system:

```bash
# Quick validation (5s measurements)
cargo bench --bench bench_mcmc_quick

# Comprehensive benchmarks (30-60s measurements)
cargo bench --bench bench_mcmc_micro
```

## 🐍 Python API

Clean, Pythonic interface:

```python
import aleator

# Simple sampling
ctx = aleator.Context()
temperature = ctx.sample("temp", aleator.normal(20.0, 2.0))


# MCMC inference
def my_model(ctx):
    return ctx.sample("x", aleator.normal(0, 1))


config = aleator.MCMCConfig(chains=4, warmup=1000, samples=5000)
sampler = aleator.MetropolisHastings(step_size=0.1)
result = sampler.sample(my_model, config)
```

## 🔧 Advanced Usage

### Model Derive Macro

```rust
use aleator_derive::Model;
use aleator::prelude::*;

#[derive(Model)]
struct ServerLoad {
    #[param(prior = "normal(50.0, 10.0)")]
    baseline_cpu: f64,

    #[param(prior = "gamma(2.0, 1.0)")]
    spike_rate: f64,

    #[data]
    observations: Vec<f64>,
}

// Generated methods - clean and simple
let mut rng = new_rng();
let model = ServerLoad::sample(&mut rng);
let log_prob = model.log_prob();
```

### Custom Distributions

```rust
use aleator_core::Distribution;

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
}
```

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License

Licensed under either Apache 2.0 or MIT at your option.

## 🙏 Acknowledgments

Inspired by Pyro, Stan, and Turing.jl. Built with excellent Rust crates like fastrand and PyO3.

Special thanks to the software engineers who shared their real-world probabilistic programming needs.
