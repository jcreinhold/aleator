# aleator-py

Python bindings for the Aleator probabilistic programming library, providing high-performance statistical computing through Rust.

## What This Package Provides

Direct access to Aleator's fast probabilistic programming capabilities from Python:

- Probability distributions with sampling and log probability
- Context-based model specification
- Metropolis-Hastings MCMC with parallel chains
- Sequential Monte Carlo for dynamic models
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


# Define a simple model
def coin_model(ctx):
    # Prior: uniform belief about bias
    bias = ctx.sample("bias", aleator.beta(1.0, 1.0))

    # Observed data: 7 heads, 3 tails
    flips = [1, 1, 0, 1, 1, 0, 1, 1, 0, 1]

    # Likelihood
    for i, flip in enumerate(flips):
        ctx.observe(f"flip_{i}", aleator.bernoulli(bias), float(flip))

    return bias


# Run MCMC inference
config = aleator.MCMCConfig(chains=4, warmup=1000, samples=2000)
sampler = aleator.MetropolisHastings(step_size=0.1)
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
value = normal.sample()
log_p = normal.log_prob(value)
```

### Context API

Build probabilistic models using the context:

```python
def regression_model(ctx, x_data, y_data):
    # Priors
    intercept = ctx.sample("intercept", aleator.normal(0, 10))
    slope = ctx.sample("slope", aleator.normal(0, 10))
    noise = ctx.sample("noise", aleator.gamma(2, 2))

    # Likelihood
    for i, (x, y) in enumerate(zip(x_data, y_data)):
        predicted = intercept + slope * x
        ctx.observe(f"y_{i}", aleator.normal(predicted, noise), y)

    return {"intercept": intercept, "slope": slope}
```

### MCMC Inference

Run Metropolis-Hastings with automatic diagnostics:

```python
# Configuration
config = aleator.MCMCConfig(
    chains=4,  # Parallel chains
    warmup=1000,  # Warmup iterations
    samples=5000,  # Post-warmup samples
    seed=42,  # Reproducibility
    thin=1,  # Keep every sample
)

# Create sampler
sampler = aleator.MetropolisHastings(step_size=0.1)

# Run inference
result = sampler.sample(model, config)

# Access samples
samples = result.samples  # List of parameter values
chains = result.chains  # Samples organized by chain

# Convergence diagnostics
print(f"R-hat: {result.diagnostics.r_hat:.3f}")
print(f"Bulk ESS: {result.diagnostics.bulk_ess:.0f}")
print(f"Tail ESS: {result.diagnostics.tail_ess:.0f}")
print(f"Accept rate: {result.diagnostics.acceptance_rate:.3f}")
```

### Sequential Monte Carlo

For time series and state-space models:

```python
def initial_model(ctx):
    return ctx.sample("x0", aleator.normal(0, 1))


def transition_model(ctx, prev_state, t):
    noise = ctx.sample(f"noise_{t}", aleator.normal(0, 0.1))
    return prev_state + noise


def observation_model(ctx, state, obs, t):
    ctx.observe(f"obs_{t}", aleator.normal(state, 0.5), obs)


# Run SMC
config = aleator.SMCConfig(particles=1000, seed=42)
smc = aleator.SMC(initial_model, transition_model, observation_model)
result = smc.run(observations, config)

# Analyze filtered states
for t, state in enumerate(result.states):
    print(f"Time {t}: mean={state.mean():.3f}, std={state.std():.3f}")
```

## Advanced Features

### Hierarchical Models

Use scoped contexts for hierarchical structure:

```python
def hierarchical_model(ctx):
    # Global parameters
    global_mean = ctx.sample("global_mean", aleator.normal(0, 10))
    global_std = ctx.sample("global_std", aleator.gamma(2, 2))

    groups = []
    for g in range(3):
        with aleator.scope(ctx, f"group_{g}"):
            # Group-level parameters
            group_mean = ctx.sample("mean", aleator.normal(global_mean, global_std))

            # Observations within group
            for i in range(10):
                ctx.observe(f"obs_{i}", aleator.normal(group_mean, 1), data[g][i])

            groups.append(group_mean)

    return groups
```

### Custom Step Sizes

Per-parameter step size tuning:

```python
sampler = aleator.MetropolisHastings(
    step_size=0.1, parameter_step_sizes={"mu": 0.5, "sigma": 0.05, "theta": 0.2}
)
```

### Diagnostic Plots

Visualize convergence (requires matplotlib):

```python
import matplotlib.pyplot as plt

# Trace plots
result.plot_traces()
plt.show()

# Autocorrelation
result.plot_autocorrelation()
plt.show()

# Parameter distributions
result.plot_distributions()
plt.show()
```

## Performance Characteristics

The Python bindings maintain Rust's performance advantages:

- **Distribution sampling**: ~10ns per sample
- **MCMC iterations**: 100K-1M per second for simple models
- **Memory efficiency**: Zero-copy parameter passing
- **Parallel chains**: Linear scaling with CPU cores

The scalar-first design means:

- No tensor overhead
- Direct f64 operations
- Minimal allocations
- Cache-friendly access patterns

## API Differences from Rust

The Python API differs slightly from Rust for ergonomics:

1. **Factory functions** instead of constructors:

   ```python
   # Python
   dist = aleator.normal(0, 1)

   # Rust
   let dist = normal(0.0, 1.0);
   ```

2. **Dictionary returns** for multiple values:

   ```python
   # Python model returns dict
   return {"mu": mu, "sigma": sigma}
   ```

3. **Automatic type conversion**:
   ```python
   # Python handles int/float conversion
   ctx.observe("x", dist, 5)  # int automatically converted
   ```

## Troubleshooting

### ImportError on Apple Silicon

If you see architecture mismatch errors:

```bash
# Ensure using ARM Python
python -c "import platform; print(platform.machine())"  # Should show arm64

# Reinstall with correct architecture
pip uninstall aleator
pip install aleator --no-binary :all:
```

### Low Acceptance Rate

If MCMC acceptance rate is too low:

```python
# Decrease step size
sampler.step_size *= 0.5

# Or use adaptive tuning
for _ in range(10):
    result = sampler.sample(model, config)
    if result.diagnostics.acceptance_rate < 0.2:
        sampler.step_size *= 0.8
    elif result.diagnostics.acceptance_rate > 0.6:
        sampler.step_size *= 1.2
```

### Memory Usage

For large models, use thinning:

```python
config = aleator.MCMCConfig(
    samples=100_000,
    thin=10,  # Keep every 10th sample
)
```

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
uv run mypy aleator_py

# Format code
uv run ruff format .
```

## See Also

- [aleator](../aleator) - Main Rust crate
- [Examples](examples/) - Python examples
- [API Reference](https://docs.rs/aleator) - Full documentation
