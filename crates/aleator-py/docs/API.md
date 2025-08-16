# Aleator Python API Documentation

## Overview

The Aleator Python bindings provide high-performance probabilistic programming with a scalar-first design. All operations work directly with float values for optimal performance and simplicity.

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
sample = dist.sample()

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

## Context API

The Context manages the execution of probabilistic programs:

```python
ctx = aleator.Context(seed=None)

# Sample from a distribution
value = ctx.sample("parameter_name", distribution)

# Condition on observed data
ctx.observe("observation_name", distribution, observed_value)

# Get the execution trace
trace = ctx.get_trace()
log_prob = trace.total_log_prob
```

### Hierarchical Addressing

```python
with aleator.scope(ctx, "group_1"):
    x1 = ctx.sample("x", aleator.normal(0.0, 1.0))

with aleator.scope(ctx, "group_2"):
    x2 = ctx.sample("x", aleator.normal(0.0, 1.0))
```

## MCMC API

### Metropolis-Hastings Sampler

```python
# Define your model
def my_model(ctx):
    # Prior
    mu = ctx.sample("mu", aleator.normal(0.0, 10.0))
    sigma = ctx.sample("sigma", aleator.gamma(2.0, 2.0))

    # Likelihood
    for i, obs in enumerate(data):
        ctx.observe(f"obs_{i}", aleator.normal(mu, sigma), obs)

    return mu  # Return parameters of interest


# Configure MCMC
config = aleator.MCMCConfig(
    chains=4,  # Parallel chains
    warmup=1000,  # Burn-in samples
    samples=5000,  # Samples per chain
    seed=42,  # For reproducibility
)

# Run inference
sampler = aleator.MetropolisHastings(step_size=0.1)
result = sampler.sample(my_model, config)

# Analyze results
print(f"Mean: {result.mean('mu'):.3f}")
print(f"R-hat: {result.rhat('mu'):.3f}")
print(f"ESS: {result.ess('mu'):.0f}")
```

## Sequential Monte Carlo (SMC)

```python
# Configure SMC
config = aleator.SMCConfig(
    num_particles=1000,
    resampling_method=aleator.ResamplingMethod.SYSTEMATIC,
    ess_threshold=0.5,
)


# Define a dynamic model
def state_space_model(ctx, step):
    if step == 0:
        # Initial state
        x = ctx.sample("x_0", aleator.normal(0.0, 1.0))
    else:
        # Transition
        x_prev = ctx.get_previous("x")
        x = ctx.sample(f"x_{step}", aleator.normal(x_prev, 0.1))

    # Observation
    ctx.observe(f"y_{step}", aleator.normal(x, 0.5), observations[step])

    return x


# Run SMC
sampler = aleator.SMC(state_space_model, config)
result = sampler.run(num_steps=len(observations))
```

## Common Patterns

### Initialization Methods

```python
# Start from specific values
init = aleator.from_value([0.5, 1.0, -0.3])

# Start from prior distributions
init = aleator.from_prior()

# Add jitter to initial values
init = aleator.jittered(scale=0.1)

# Use in configuration
config = aleator.MCMCConfig(chains=4, samples=5000, init_method=init)
```

### Result Analysis

```python
# Get samples for a parameter
mu_samples = result.get_parameter_samples("mu")

# Compute statistics
mean = result.mean("mu")
std = result.std("mu")
quantiles = result.quantiles("mu", [0.025, 0.5, 0.975])

# Highest density interval
hdi_low, hdi_high = result.hdi("mu", 0.95)

# Chain diagnostics
for i in range(result.num_chains):
    chain_samples = result.chain_samples("mu", i)
    print(f"Chain {i}: {len(chain_samples)} samples")
```

## Key Features

1. **Scalar-First Design**: All operations use Python floats directly
2. **High Performance**: Rust backend with minimal Python overhead
3. **Parallel Chains**: Built-in support for parallel MCMC chains
4. **Rich Diagnostics**: R̂, ESS, and other convergence metrics
5. **Type Safety**: Full type hints and mypy support
