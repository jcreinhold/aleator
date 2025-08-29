# aleator-py

Python bindings for the Aleator probabilistic programming library, providing high-performance statistical computing through Rust.

## Design Philosophy

This package provides deep modules with simple interfaces that hide powerful functionality. We chose a callback function approach over object passing to avoid PyO3 ownership complexities, resulting in a clean API that matches user expectations from PyMC3/Stan.

## What This Package Provides

Direct access to Aleator's fast probabilistic programming capabilities from Python:

- Probability distributions with sampling and log probability
- Callback-based model specification (no context passing)
- Metropolis-Hastings MCMC with parallel chains and adaptive proposals
- Sequential Monte Carlo for dynamic models
- No-U-Turn Sampler (NUTS) via lazy programs and autodiff
- Convergence diagnostics (R̂, ESS)

## Installation

```bash
pip install aleator
```

Or build from source:

```bash
cd crates/aleator-py
uv run maturin develop --release
```

## Quick Start

```python
import aleator


# Define a model using callback functions
def coin_model(sample, observe):
    # Prior: uniform belief about bias
    bias = sample("bias", aleator.beta(1.0, 1.0))
    
    # Observed data: 7 heads, 3 tails
    flips = [1, 1, 0, 1, 1, 0, 1, 1, 0, 1]
    
    # Likelihood
    for i, flip in enumerate(flips):
        observe(f"flip_{i}", aleator.bernoulli(bias), float(flip))
    
    return bias


# Run MCMC inference
sampler = aleator.MetropolisHastings(0.1)
config = aleator.MCMCConfig(chains=4, warmup=1000, samples=2000)
result = sampler.sample(coin_model, config)

# Analyze results
print(f"Posterior mean: {result.mean():.3f}")
print(f"R-hat: {result.diagnostics.r_hat:.3f}")
print(f"ESS: {result.diagnostics.ess:.0f}")
```

## Core Components

### Distributions

Create distributions with factory functions:

```python
# Continuous distributions
normal = aleator.normal(mean=0, std=1)
beta = aleator.beta(alpha=2, beta=5)
gamma = aleator.gamma(shape=2, rate=1)
uniform = aleator.uniform(low=0, high=10)

# Discrete distributions
bernoulli = aleator.bernoulli(p=0.7)
categorical = aleator.categorical(probs=[0.2, 0.5, 0.3])

# Sample and evaluate
value = normal.sample(seed=42)
log_p = normal.log_prob(value)
```

### Model Specification

Models receive `sample` and `observe` callback functions instead of context objects:

```python
def regression_model(sample, observe, x_data, y_data):
    # Priors
    intercept = sample("intercept", aleator.normal(0, 10))
    slope = sample("slope", aleator.normal(0, 10))
    noise = sample("noise", aleator.gamma(2, 2))
    
    # Likelihood
    for i, (x, y) in enumerate(zip(x_data, y_data)):
        predicted = intercept + slope * x
        observe(f"y_{i}", aleator.normal(predicted, noise), y)
    
    return {"intercept": intercept, "slope": slope}
```

**Design Rationale**: We pass functions instead of context objects to avoid PyO3's ownership restrictions. This pattern enables zero-copy operation and prevents segfaults from retained references.

### MCMC Inference

#### Metropolis-Hastings

```python
# Fixed step size
sampler = aleator.MetropolisHastings(0.1)

# Adaptive multivariate proposals
sampler = aleator.MetropolisHastings(0.1, adaptive=True)

# Fully automatic tuning
sampler = aleator.MetropolisHastings.adaptive()

# Configuration
config = aleator.MCMCConfig(
    chains=4,           # Parallel chains
    warmup=1000,        # Warmup iterations
    samples=5000,       # Post-warmup samples
    seed=42,            # Reproducibility
    thin=1,             # Keep every sample
)

# Run inference
result = sampler.sample(model, config)

# Access results
samples = result.samples     # Flattened samples
chains = result.chains       # Per-chain samples
diagnostics = result.diagnostics
```

### Sequential Monte Carlo

SMC models receive additional parameters for sequential processing:

```python
def smc_model(sample, observe, observation, prev_state, index):
    """SMC model with sequential structure.
    
    Args:
        sample: Function to sample from distributions
        observe: Function to observe data
        observation: Current observation value
        prev_state: Previous particle value (None for first step)
        index: Current time index
    """
    # Initial state or transition
    if prev_state is None:
        state = sample("state", aleator.normal(0, 1))
    else:
        state = sample("state", aleator.normal(prev_state, 0.1))
    
    # Observation model
    observe(f"obs_{index}", aleator.normal(state, 0.1), observation)
    
    return state

# Run SMC
observations = [0.5, 0.8, 1.0, 1.2]
config = aleator.SMCConfig(num_particles=1000, seed=42)
smc = aleator.SMC()
result = smc.run(smc_model, observations, config)

print(f"Final mean: {result.mean:.3f}")
print(f"ESS: {result.ess:.0f}")
```

### No-U-Turn Sampler (NUTS)

NUTS uses a different pattern with lazy programs for automatic differentiation:

```python
# Use recording context for model definition
def nuts_model(ctx):
    # This uses RecordingContext, not callback functions
    mu = ctx.sample("mu", aleator.normal(0, 10))
    sigma = ctx.sample("sigma", aleator.gamma(2, 2))
    
    # Observations
    for i, y in enumerate(data):
        ctx.observe(f"y_{i}", aleator.normal(mu, sigma), y)
    
    return mu

# Create NUTS sampler
nuts = aleator.NUTS()
config = aleator.NUTSConfig(
    warmup=500,
    samples=1000,
    max_tree_depth=10,
    target_accept=0.8,
)

# Run with lazy program
result = nuts.sample(nuts_model, config)
```

**Design Note**: NUTS requires gradient computation, so it uses lazy programs with symbolic values rather than direct callback functions.

## Advanced Features

### Hierarchical Models with Context

For models that need explicit context management:

```python
# Create context explicitly
ctx = aleator.Context()

# Use context methods directly
mu = ctx.sample("mu", aleator.normal(0, 10))
ctx.observe("y", aleator.normal(mu, 1), 2.5)

# Hierarchical scoping
with aleator.scope(ctx, "group_1"):
    group_mean = ctx.sample("mean", aleator.normal(0, 1))
```

### Adaptive Sampling

The adaptive Metropolis-Hastings sampler automatically tunes:

```python
# Create adaptive sampler
sampler = aleator.MetropolisHastings.adaptive()

# It will:
# 1. Run pilot chains to find optimal step size
# 2. Enable multivariate proposals (RAM algorithm)
# 3. Adapt during warmup using Robbins-Monro
```

## Performance Characteristics

The Python bindings maintain Rust's performance advantages:

- **Distribution sampling**: ~10ns per sample
- **MCMC iterations**: 100K-1M per second for simple models
- **Memory efficiency**: Zero-copy parameter passing via callbacks
- **Parallel chains**: Linear scaling with CPU cores

The callback design eliminates:
- Context object allocation overhead
- PyO3 ownership transfer costs
- Python/Rust boundary crossings for each operation

## Why Callback Functions?

We chose callback functions over passing context objects for several reasons:

1. **PyO3 Ownership**: PyO3 requires Send+Sync for objects passed between Python and Rust, which contexts don't satisfy
2. **Zero-Copy**: Functions closing over pointers avoid copying context data
3. **Safety**: Context lifetime is guaranteed within callback scope
4. **Performance**: Eliminates allocation and ownership transfer overhead
5. **Simplicity**: Clean separation between Rust ownership and Python usage

## Development

Build and test locally:

```bash
# Install development dependencies
uv sync

# Build extension module
uv run maturin develop

# Run tests
uv run pytest

# Type checking
uv run mypy python

# Format and lint
uv run ruff format .
uv run ruff check --fix
```

## See Also

- [aleator](../aleator) - Main Rust crate
- [Examples](examples/) - Python examples
- [API Reference](https://docs.rs/aleator) - Full documentation