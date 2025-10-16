# Aleator Python API Documentation

## Overview

The Aleator Python bindings provide high-performance probabilistic programming with a scalar-first design. The API uses a unified callback interface across all inference algorithms with explicit parameters for better discoverability and type safety.

## Core Design: Unified Callback Interface

All inference algorithms use the same callback pattern where models receive `sample` and `observe` functions:

```python
# Standard model for MCMC and NUTS
def model(sample, observe):
    mu = sample("mu", aleator.normal(0, 10))
    observe("y", aleator.normal(mu, 1), data)
    return mu  # Return single value for MCMC/NUTS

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

## Inference API

### MCMC with Explicit Parameters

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

# Run MCMC with explicit parameters
result = aleator.mcmc(
    coin_flip_model,
    samples=5000,        # Samples per chain
    chains=4,            # Number of parallel chains
    warmup=1000,         # Warmup iterations (defaults to samples)
    thin=1,              # Thinning interval
    seed=42,             # Random seed for reproducibility
    algorithm="auto",    # "auto", "metropolis", or "nuts"
    step_size=0.1,       # Step size for Metropolis-Hastings
    adaptive=True        # Enable adaptive proposals
)

# Access results
print(f"Mean: {result.mean():.3f}")
print(f"R-hat: {result.diagnostics.r_hat:.3f}")
print(f"ESS: {result.diagnostics.ess:.0f}")
print(f"Acceptance rate: {result.diagnostics.acceptance_rate:.2%}")
```

### NUTS (No-U-Turn Sampler)

NUTS uses the same callback interface as MCMC:

```python
def hierarchical_model(sample, observe):
    # Hyperpriors
    mu_global = sample("mu_global", aleator.normal(0, 10))
    sigma_global = sample("sigma_global", aleator.gamma(2, 2))

    # Group-level parameters
    group_means = []
    for i in range(3):
        mu_i = sample(f"mu_{i}", aleator.normal(mu_global, sigma_global))
        group_means.append(mu_i)

    # Observations (assuming group_data is defined)
    for i, mu in enumerate(group_means):
        for j, y in enumerate(group_data[i]):
            observe(f"y_{i}_{j}", aleator.normal(mu, 1), y)

    return mu_global

# Run NUTS with explicit parameters
result = aleator.nuts(
    hierarchical_model,
    samples=1000,         # Number of samples
    warmup=500,           # Warmup iterations
    seed=42,              # Random seed
    initial=None,         # Initial parameter values
    target_accept=0.8,    # Target acceptance probability
    max_depth=10,         # Maximum tree depth
    diagonal_mass=True    # Use diagonal mass matrix
)

# Access NUTS-specific diagnostics
print(f"Divergences: {result.diagnostics.divergences}")
print(f"Max tree depth reached: {result.diagnostics.max_depth_reached}")
```

### Sequential Monte Carlo (SMC)

SMC is designed for sequential/dynamic models:

```python
def state_space_model(sample, observe, observation, prev_state, index):
    """SMC model with sequential structure.

    Args:
        sample: Sample from distributions
        observe: Observe data with likelihood
        observation: Current observation value
        prev_state: Previous particle value (None for first step)
        index: Current time index
    """
    # State transition
    if prev_state is None:
        state = sample("x_0", aleator.normal(0, 1))
    else:
        state = sample(f"x_{index}", aleator.normal(prev_state, 0.1))

    # Observation model
    observe(f"y_{index}", aleator.normal(state, 0.5), observation)

    return state

# Run SMC with explicit parameters
observations = [0.5, 0.8, 1.0, 1.2, 0.9]
result = aleator.smc(
    state_space_model,
    observations,
    particles=1000,           # Number of particles
    resampling="systematic",  # Resampling method
    ess_threshold=0.5,        # ESS threshold for resampling
    seed=42                   # Random seed
)

# Access SMC results
print(f"Particles: {len(result.particles)}")
print(f"Weights: {len(result.weights)}")
print(f"Weights sum: {sum(result.weights):.3f}")
```

## Result Objects

### MCMCResult

```python
result = aleator.mcmc(model, ...)

# Attributes
result.samples           # All samples (flattened)
result.chains           # Per-chain samples
result.diagnostics      # Diagnostics object

# Methods
result.mean()           # Posterior mean
result.std()            # Posterior standard deviation
result.quantiles([0.025, 0.975])  # Credible intervals

# Diagnostics
result.diagnostics.r_hat           # Gelman-Rubin statistic
result.diagnostics.ess             # Effective sample size
result.diagnostics.acceptance_rate # Acceptance rate
```

### NUTSResult

```python
result = aleator.nuts(model, ...)

# Same as MCMCResult plus:
result.diagnostics.divergences      # Number of divergent transitions
result.diagnostics.max_depth_reached # Times max tree depth was hit
result.diagnostics.step_sizes       # Step sizes used
```

### SMCResult

```python
result = aleator.smc(model, observations, ...)

# Attributes
result.particles        # Final particle values
result.weights          # Final particle weights
result.log_evidence     # Log marginal likelihood estimate
result.ess              # Effective sample size
```

## Advanced Features

### Model Factories

For models that need to capture external data:

```python
def make_regression_model(x_data, y_data):
    """Factory that creates a model with data closure."""
    def model(sample, observe):
        intercept = sample("intercept", aleator.normal(0, 10))
        slope = sample("slope", aleator.normal(0, 10))
        noise = sample("noise", aleator.gamma(2, 2))

        for i, (x, y) in enumerate(zip(x_data, y_data)):
            predicted = intercept + slope * x
            observe(f"y_{i}", aleator.normal(predicted, noise), y)

        return intercept

    return model

# Use the factory
x_data = [1, 2, 3, 4, 5]
y_data = [2.1, 3.9, 6.1, 7.8, 10.2]
model = make_regression_model(x_data, y_data)

result = aleator.mcmc(model, samples=5000, chains=4)
```

### Hierarchical Models

```python
def school_model(sample, observe):
    """Eight schools hierarchical model."""
    # Hyperpriors
    mu = sample("mu", aleator.normal(0, 5))
    tau = sample("tau", aleator.gamma(2, 2))

    # School effects
    school_effects = []
    for i in range(8):
        effect = sample(f"school_{i}", aleator.normal(mu, 1/tau**0.5))
        school_effects.append(effect)

    # Observations (assuming school_data is defined)
    for i, (effect, data) in enumerate(zip(school_effects, school_data)):
        for j, score in enumerate(data):
            observe(f"score_{i}_{j}", aleator.normal(effect, 1), score)

    return mu
```

### Parameter Constraints

While Aleator handles transforms internally, you can implement constraints in your model:

```python
def constrained_model(sample, observe):
    # Positive parameter using Gamma
    scale = sample("scale", aleator.gamma(2, 2))

    # Parameter in [0, 1] using Beta
    probability = sample("prob", aleator.beta(2, 2))

    # Ordered parameters
    raw1 = sample("raw1", aleator.normal(0, 1))
    raw2 = sample("raw2", aleator.normal(0, 1))
    ordered1 = min(raw1, raw2)
    ordered2 = max(raw1, raw2)

    # Use in likelihood
    observe("y", aleator.normal(ordered1, scale), data)

    return probability
```

## Performance Tips

1. **Use explicit parameters**: All inference functions have explicit parameters for better IDE support
2. **Set seeds**: Use the `seed` parameter for reproducible results
3. **Monitor convergence**: Check R-hat < 1.01 and ESS > 100 per chain
4. **Choose appropriate algorithms**:
   - `algorithm="auto"` for automatic selection
   - NUTS for continuous parameters
   - Metropolis-Hastings for discrete or mixed
   - SMC for sequential/dynamic models
5. **Use vectorized operations** where possible in likelihood calculations

## Error Handling

All functions raise descriptive Python exceptions:

```python
try:
    # Invalid distribution parameter
    dist = aleator.normal(0, -1)  # Negative std
except ValueError as e:
    print(f"Error: {e}")

try:
    # Invalid MCMC configuration
    result = aleator.mcmc(model, chains=0)  # Zero chains
except ValueError as e:
    print(f"Error: {e}")
```

## Complete Example

```python
import aleator
import numpy as np

# Generate synthetic data
np.random.seed(42)
true_slope = 2.5
true_intercept = 1.0
x = np.linspace(0, 10, 50)
y = true_intercept + true_slope * x + np.random.normal(0, 0.5, 50)

# Define model
def regression_model(sample, observe):
    # Priors
    intercept = sample("intercept", aleator.normal(0, 10))
    slope = sample("slope", aleator.normal(0, 10))
    sigma = sample("sigma", aleator.gamma(2, 2))

    # Likelihood
    for i in range(len(x)):
        mu = intercept + slope * x[i]
        observe(f"y_{i}", aleator.normal(mu, sigma), y[i])

    return slope  # Return parameter of interest

# Run inference
result = aleator.nuts(
    regression_model,
    samples=2000,
    warmup=1000,
    seed=42
)

# Analyze results
print(f"True slope: {true_slope:.2f}")
print(f"Estimated slope: {result.mean():.2f} ± {result.std():.2f}")
print(f"95% CI: [{result.quantiles([0.025])[0]:.2f}, {result.quantiles([0.975])[0]:.2f}]")
print(f"R-hat: {result.diagnostics.r_hat:.3f}")
print(f"ESS: {result.diagnostics.ess:.0f}")
```
