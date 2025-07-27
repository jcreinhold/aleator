# Aleator Python API Documentation

## Overview

The Aleator Python bindings expose probabilistic programming functionality with automatic backend selection between CPU (native) and autodiff (burn) backends. The API is designed to be Pythonic while maintaining type safety and performance.

## Distribution API

### Constructor Pattern

Distributions can be created in two ways:

1. **Class Constructor** (backend as keyword-only parameter):

```python
# Default backend (native)
dist = aleator.Normal(mean=0.0, std=1.0)

# Explicit backend
dist = aleator.Normal(mean=0.0, std=1.0, backend=aleator.BurnBackend())
```

2. **Factory Functions** (backend as first positional parameter):

```python
backend = aleator.BurnBackend()
dist = aleator.normal(backend, mean=0.0, std=1.0)
```

### Key API Patterns

- **Backend Parameter Position**:
  - Class constructors: `backend` is keyword-only, optional, defaults to native
  - Factory functions: `backend` is first positional parameter, required

- **Return Types**:
  - Native backend: Returns Python `float` values
  - Burn backend: Returns `AutodiffScalar` objects with `.value()` method

### Available Distributions

- `Normal(mean, std, *, backend=None)`
- `Beta(alpha, beta, *, backend=None)`
- `Uniform(low, high, *, backend=None)`
- `Gamma(shape, rate, *, backend=None)`
- `Bernoulli(p, *, backend=None)`
- `Categorical(probs, *, backend=None)`

Factory functions follow pattern: `normal(backend, mean, std)`

## Context API

### Regular Context

```python
ctx = aleator.Context(backend, seed=None)
ctx.backend  # Property that returns the backend object
ctx.sample(name, distribution)
ctx.observe(name, distribution, value)
```

### MCMC Context

```python
# Used within MCMC samplers
ctx.backend()  # Method that returns the backend object
ctx.sample(name, distribution)
ctx.observe(name, distribution, value)
```

**Important**: Note the difference:

- `Context.backend` is a property
- `MCMCContext.backend()` is a method

## HMC API

### Configuration

```python
config = aleator.HMCConfig(
    step_size=0.1,
    num_leapfrog_steps=10,
    adapt_mass_matrix=True,
    adapt_step_size=True,
    target_accept_rate=0.65,
    max_energy_divergence=1000.0,
)
```

### Sampler

```python
def model(ctx):
    # ctx is MCMCContext
    backend = ctx.backend()  # Note: method call
    x = ctx.sample("x", aleator.normal(backend, 0.0, 1.0))


hmc = aleator.HMC(model, config)  # model is required first parameter
samples = hmc.sample(num_samples=1000, num_warmup=500)
# Returns: dict[str, list[float]]
```

## Backend Selection

### Priority Order

1. Explicit backend parameter (if provided)
2. Current backend context (if set)
3. Default to native backend

### Backend Context Manager

```python
with aleator.backend_context("burn"):
    # Distributions created here use burn backend by default
    dist = aleator.Normal(0.0, 1.0)  # Uses burn backend
```

## Type Signatures (.pyi)

The type stubs incorrectly show some APIs. The actual implementation differs:

- Factory functions take backend as first positional parameter
- Class constructors take backend as keyword-only parameter
- HMC constructor requires model as first parameter

## Common Patterns

### Working with Burn Backend

```python
backend = aleator.BurnBackend()

# Using factory function
dist = aleator.normal(backend, 0.0, 1.0)

# Using class constructor
dist = aleator.Normal(0.0, 1.0, backend=backend)

# Sample returns AutodiffScalar
sample = dist.sample()
value = sample.value()  # Extract float value

# Log prob also returns AutodiffScalar
log_p = dist.log_prob(sample)
```

### MCMC Models

```python
def my_model(ctx):
    # Get backend from context
    backend = ctx.backend()  # Method call for MCMCContext

    # Sample parameters
    mu = ctx.sample("mu", aleator.normal(backend, 0.0, 1.0))
    sigma = ctx.sample("sigma", aleator.gamma(backend, 2.0, 2.0))

    # Observe data
    for i, obs in enumerate(data):
        ctx.observe(f"obs_{i}", aleator.normal(backend, mu, sigma), obs)
```

## Key Differences from Rust API

1. **Backend Selection**: Python uses automatic backend selection with explicit overrides
2. **Return Types**: Dynamically typed based on backend (float vs AutodiffScalar)
3. **Context Access**: Different methods for Context vs MCMCContext
4. **Factory Functions**: Required backend parameter unlike Rust's generic approach
