# aleator-py

Python bindings for the Aleator probabilistic programming library, providing high-performance statistical computing through Rust.

## Design Philosophy

This package provides deep modules with simple interfaces that hide powerful functionality. We use a unified callback interface across all inference algorithms, resulting in a clean API that matches user expectations from PyMC3/Stan.

## What This Package Provides

Direct access to Aleator's fast probabilistic programming capabilities from Python:

- Probability distributions with sampling and log probability
- Unified callback-based model specification across all algorithms
- Metropolis-Hastings MCMC with parallel chains and adaptive proposals
- No-U-Turn Sampler (NUTS) with automatic differentiation
- Sequential Monte Carlo (SMC) for dynamic models
- Convergence diagnostics (R̂, ESS)
- Explicit parameters for all inference functions (no \*\*kwargs)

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

# Define a model using the unified callback interface
def coin_model(sample, observe):
    # Prior: uniform belief about bias
    bias = sample("bias", aleator.beta(1.0, 1.0))

    # Observed data: 7 heads, 3 tails
    flips = [1, 1, 0, 1, 1, 0, 1, 1, 0, 1]

    # Likelihood
    for i, flip in enumerate(flips):
        observe(f"flip_{i}", aleator.bernoulli(bias), float(flip))

    return bias  # Return single value for MCMC

# Run MCMC inference with explicit parameters
result = aleator.mcmc(
    coin_model,
    samples=2000,
    chains=4,
    warmup=1000,
    seed=42
)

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

### Unified Model Specification

All inference algorithms use the same callback interface:

```python
def regression_model(sample, observe):
    # Priors
    intercept = sample("intercept", aleator.normal(0, 10))
    slope = sample("slope", aleator.normal(0, 10))
    noise = sample("noise", aleator.gamma(2, 2))

    # Likelihood (assuming x_data and y_data are in scope)
    for i, (x, y) in enumerate(zip(x_data, y_data)):
        predicted = intercept + slope * x
        observe(f"y_{i}", aleator.normal(predicted, noise), y)

    return intercept  # Return single value for MCMC/NUTS
```

**Design Rationale**: We use callback functions instead of context objects to avoid PyO3's ownership restrictions. This pattern enables zero-copy operation and prevents segfaults from retained references.

## Inference Algorithms

### MCMC with Automatic Algorithm Selection

```python
# Run MCMC with explicit parameters (no **kwargs!)
result = aleator.mcmc(
    model,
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
samples = result.samples         # All samples (flattened)
chains = result.chains           # Per-chain samples
diagnostics = result.diagnostics # R-hat, ESS, acceptance rate
```

### No-U-Turn Sampler (NUTS)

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

    # Observations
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

print(f"Posterior mean: {result.mean():.3f}")
print(f"Divergences: {result.diagnostics.divergences}")
```

### Sequential Monte Carlo (SMC)

SMC models receive additional parameters for sequential processing:

```python
def state_space_model(sample, observe, observation, prev_state, index):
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
    resampling="systematic",  # "systematic", "multinomial", "stratified", or "residual"
    ess_threshold=0.5,        # ESS threshold for resampling
    seed=42                   # Random seed
)

print(f"Final particles: {len(result.particles)}")
print(f"Weights sum: {sum(result.weights):.3f}")
```

## Convergence Diagnostics

All samplers provide comprehensive diagnostics:

```python
# After running MCMC or NUTS
diagnostics = result.diagnostics

print(f"R-hat (convergence): {diagnostics.r_hat:.3f}")
print(f"ESS (effective samples): {diagnostics.ess:.0f}")
print(f"Acceptance rate: {diagnostics.acceptance_rate:.2%}")

# NUTS-specific diagnostics
if hasattr(diagnostics, 'divergences'):
    print(f"Divergences: {diagnostics.divergences}")
    print(f"Max tree depth hit: {diagnostics.max_depth_reached}")
```

## Advanced Features

### Hierarchical Models

```python
def hierarchical_model(sample, observe):
    # Global parameters
    mu_global = sample("mu_global", aleator.normal(0, 10))
    tau_global = sample("tau_global", aleator.gamma(2, 2))

    # Group-level parameters
    group_effects = {}
    for group_id in range(n_groups):
        group_effects[group_id] = sample(
            f"group_{group_id}",
            aleator.normal(mu_global, 1/tau_global**0.5)
        )

    # Individual observations
    for i, (group, value) in enumerate(data):
        observe(f"obs_{i}", aleator.normal(group_effects[group], 1), value)

    return mu_global
```

### Model Comparison

```python
# Run multiple models
models = [model1, model2, model3]
results = []

for model in models:
    result = aleator.mcmc(model, samples=5000, chains=4, seed=42)
    results.append(result)

# Compare convergence
for i, result in enumerate(results):
    print(f"Model {i+1}: R-hat={result.diagnostics.r_hat:.3f}, "
          f"ESS={result.diagnostics.ess:.0f}")
```

## Performance Tips

1. **Use explicit parameters**: All inference functions now have explicit parameters instead of \*\*kwargs for better IDE support and type safety

2. **Vectorize when possible**: Use NumPy operations in likelihood calculations

3. **Choose appropriate samplers**:
   - Use `algorithm="auto"` in MCMC for automatic selection
   - Use NUTS for continuous parameters with smooth posteriors
   - Use SMC for sequential/dynamic models

4. **Set seeds for reproducibility**: All inference functions accept a `seed` parameter

5. **Monitor convergence**: Check R-hat < 1.01 and ESS > 100 per chain

## API Reference

### Inference Functions

- `mcmc(model, *, samples, chains, warmup, thin, seed, algorithm, step_size, adaptive)` - Run MCMC
- `nuts(model, *, samples, warmup, seed, initial, target_accept, max_depth, diagonal_mass)` - Run NUTS
- `smc(program, observations, *, particles, resampling, ess_threshold, seed)` - Run SMC

### Distribution Factories

- `normal(mean, std)` - Normal distribution
- `beta(alpha, beta)` - Beta distribution
- `gamma(shape, rate)` - Gamma distribution
- `uniform(low, high)` - Uniform distribution
- `bernoulli(p)` - Bernoulli distribution
- `categorical(probs)` - Categorical distribution

## License

MIT
