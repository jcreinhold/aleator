# Aleator Python API Documentation

## Overview

The Aleator Python bindings provide high-performance probabilistic programming with a scalar-first design. The API uses callback functions to avoid PyO3 ownership issues while maintaining zero-copy performance.

## Core Design: Callback Functions

Instead of passing context objects between Python and Rust, models receive callback functions that close over the Rust context:

```python
# MCMC models receive sample and observe functions
def model(sample, observe):
    mu = sample("mu", aleator.normal(0, 10))
    observe("y", aleator.normal(mu, 1), data)
    return mu

# SMC models receive additional parameters for sequential processing
def smc_model(sample, observe, observation, prev_state, index):
    if prev_state is None:
        state = sample("state", aleator.normal(0, 1))
    else:
        state = sample("state", aleator.normal(prev_state, 0.1))
    observe(f"obs_{index}", aleator.normal(state, 0.5), observation)
    return state
```

## Distribution API

### Creating Distributions

Distributions are created using simple factory functions:

```python
# Continuous distributions
dist = aleator.normal(mean=0.0, std=1.0)
dist = aleator.beta(alpha=2.0, beta=5.0)
dist = aleator.uniform(low=0.0, high=1.0)
dist = aleator.gamma(shape=2.0, rate=1.0)

# Discrete distributions
dist = aleator.bernoulli(p=0.7)
dist = aleator.categorical(probs=[0.2, 0.5, 0.3])
```

### Core Operations

All distributions support two fundamental operations:

```python
# Sampling - returns a float
sample = dist.sample(seed=42)  # Optional seed for reproducibility

# Log probability - returns a float
log_p = dist.log_prob(value)
```

### Available Distributions

**Continuous:**

- `normal(mean, std)` - Gaussian distribution
- `beta(alpha, beta)` - Beta distribution for probabilities
- `uniform(low, high)` - Uniform distribution
- `gamma(shape, rate)` - Gamma distribution

**Discrete:**

- `bernoulli(p)` - Binary outcomes
- `categorical(probs)` - Categorical distribution

## MCMC API

### Metropolis-Hastings with Callbacks

```python
# Define model using callback functions
def coin_flip_model(sample, observe):
    # Prior
    bias = sample("bias", aleator.beta(1.0, 1.0))

    # Likelihood
    flips = [1, 1, 0, 1, 1, 0, 1, 1, 0, 1]
    for i, flip in enumerate(flips):
        observe(f"flip_{i}", aleator.bernoulli(bias), float(flip))

    return bias

# Configure MCMC
config = aleator.MCMCConfig(
    chains=4,        # Parallel chains
    warmup=1000,     # Burn-in samples
    samples=5000,    # Samples per chain
    seed=42,         # For reproducibility
    thin=1,          # Keep every nth sample
)

# Create sampler
sampler = aleator.MetropolisHastings(step_size=0.1)

# Run inference
result = sampler.sample(coin_flip_model, config)

# Analyze results
print(f"Mean: {result.mean():.3f}")
print(f"R-hat: {result.diagnostics.r_hat:.3f}")
print(f"ESS: {result.diagnostics.ess:.0f}")
```

### Adaptive Metropolis-Hastings

```python
# Fixed step size
sampler = aleator.MetropolisHastings(0.1)

# Adaptive multivariate proposals
sampler = aleator.MetropolisHastings(0.1, adaptive=True)

# Fully automatic tuning
sampler = aleator.MetropolisHastings.adaptive()
```

## Sequential Monte Carlo (SMC)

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

# Configure SMC
config = aleator.SMCConfig(
    num_particles=1000,
    resampling_method=aleator.ResamplingMethod.SYSTEMATIC,
    ess_threshold=0.5,
    seed=42,
)

# Run SMC
observations = [0.5, 0.8, 1.0, 1.2]
smc = aleator.SMC()
result = smc.run(smc_model, observations, config)

# Analyze results
print(f"Final mean: {result.mean:.3f}")
print(f"ESS: {result.ess:.0f}")
```

## NUTS (No-U-Turn Sampler)

NUTS requires gradient computation and uses a different pattern with lazy programs:

```python
from aleator.recording_context import RecordingContext
from aleator.lazy_distributions import Normal, Gamma

# Define model with RecordingContext (not callbacks)
def nuts_model(ctx):
    mu = ctx.sample("mu", Normal(0, 10))
    sigma = ctx.sample("sigma", Gamma(2, 2))

    # Observations
    data = [1.2, 1.8, 2.1, 1.5, 2.3]
    ctx.observe("y", Normal(mu, sigma), data)

    return mu

# Record model structure
recording_ctx = RecordingContext()
nuts_model(recording_ctx)

# Create lazy program for autodiff
json_spec = recording_ctx.to_json()
lazy_program = aleator.LazyProgram.from_json(json_spec)

# Create NUTS sampler
config = aleator.NUTSConfig(
    target_accept_prob=0.8,
    max_tree_depth=10,
    diagonal_mass=True,
)
nuts = aleator.NUTS.from_lazy_program(lazy_program, config=config)

# Run sampling
results = nuts.sample(
    warmup=500,
    samples=1000,
    initial=[0.0, 1.0],  # Initial values for [mu, sigma]
)

# Analyze results
print(f"Samples collected: {len(results.samples)}")
print(f"Divergent transitions: {results.num_divergent}")
print(f"Mean accept prob: {results.mean_accept_prob:.3f}")
```

## Context API (Direct Usage)

For cases where you need direct context control:

```python
# Create context explicitly
ctx = aleator.Context(seed=42)

# Sample from a distribution
value = ctx.sample("parameter_name", distribution)

# Condition on observed data
ctx.observe("observation_name", distribution, observed_value)

# Get the execution trace
trace = ctx.get_trace()
log_prob = trace.total_log_prob

# Hierarchical addressing
with aleator.scope(ctx, "group_1"):
    x1 = ctx.sample("x", aleator.normal(0.0, 1.0))

with aleator.scope(ctx, "group_2"):
    x2 = ctx.sample("x", aleator.normal(0.0, 1.0))
```

## Result Analysis

### MCMC Results

```python
# Access samples
all_samples = result.samples  # Flattened list of all samples
chains = result.chains        # Samples organized by chain

# Compute statistics
mean = result.mean()
std = result.std()

# Convergence diagnostics
diagnostics = result.diagnostics
print(f"R-hat: {diagnostics.r_hat:.3f}")
print(f"Bulk ESS: {diagnostics.bulk_ess:.0f}")
print(f"Tail ESS: {diagnostics.tail_ess:.0f}")
print(f"Acceptance rate: {diagnostics.acceptance_rate:.3f}")
```

### SMC Results

```python
# Access particle states
final_particles = result.particles
weights = result.weights

# Statistics
mean = result.mean
std = result.std

# Effective sample size
ess = result.ess
```

## Common Patterns

### Initialization Methods

```python
# Start from specific values
init = aleator.FromValue([0.5, 1.0])

# Start from prior distributions
init = aleator.FromPrior()

# Add jitter to initial values
init = aleator.Jittered(scale=0.1)

# Use in configuration
config = aleator.MCMCConfig(
    chains=4,
    samples=5000,
    init_method=init
)
```

### Handling Missing Data

```python
def model_with_missing(sample, observe):
    mu = sample("mu", aleator.normal(0, 10))
    sigma = sample("sigma", aleator.gamma(2, 2))

    data = [1.0, 2.0, None, 4.0, None, 6.0]
    for i, value in enumerate(data):
        if value is not None:
            observe(f"obs_{i}", aleator.normal(mu, sigma), value)

    return {"mu": mu, "sigma": sigma}
```

## Performance Characteristics

1. **Callback Functions**: Zero-copy operation via function closures
2. **Scalar-First Design**: Direct f64 operations throughout
3. **Parallel Chains**: Linear scaling with CPU cores
4. **Memory Efficiency**: No context allocation per sample
5. **JIT Compilation**: NUTS uses Cranelift for native-speed gradients

## Type Safety

Full type hints are provided via `.pyi` stub files:

```python
from typing import Callable, Any

# MCMC model signature
MCMCModel = Callable[
    [Callable[[str, Any], float], Callable[[str, Any, float], None]],
    float | None
]

# SMC model signature
SMCModel = Callable[
    [Callable[[str, Any], float], Callable[[str, Any, float], None], float, float | None, int],
    float
]
```
