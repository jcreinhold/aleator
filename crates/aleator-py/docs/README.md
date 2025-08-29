# Aleator-Py Documentation

This directory contains comprehensive documentation for the aleator-py Python bindings.

## Documentation Structure

### [API.md](API.md)

Complete API reference for the aleator-py package, including:

- Distribution API with factory functions
- Unified callback-based model specification for all inference algorithms
- Explicit parameters for all inference functions
- Result analysis and diagnostics
- Type safety and performance characteristics

### [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md)

Detailed explanation of key design decisions:

- Why callback functions instead of context passing
- Why NUTS uses recording internally for gradient computation
- Raw pointer safety in callbacks
- PyO3 ownership challenges and solutions
- Performance optimizations and trade-offs

### [DEVELOPMENT_GUIDE.md](DEVELOPMENT_GUIDE.md)

Guide for developers working on aleator-py:

- Callback function implementation patterns
- PyO3 configuration and build system
- Testing strategies
- Adding new features
- Debugging common issues

## Quick Start

For users:

1. Start with [API.md](API.md) to understand the current API
2. Check the main README.md for quick examples

For contributors:

1. Read [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md) to understand design choices
2. Follow [DEVELOPMENT_GUIDE.md](DEVELOPMENT_GUIDE.md) for implementation patterns

## Key Concepts

### Unified Callback Interface

All inference algorithms (MCMC, NUTS, SMC) use the same callback interface:

```python
# Standard model for MCMC and NUTS
def model(sample, observe):
    mu = sample("mu", aleator.normal(0, 10))
    observe("y", aleator.normal(mu, 1), data)
    return mu  # Return single value

# SMC models receive additional parameters
def smc_model(sample, observe, observation, prev_state, index):
    if prev_state is None:
        state = sample("x_0", aleator.normal(0, 1))
    else:
        state = sample(f"x_{index}", aleator.normal(prev_state, 0.1))
    observe(f"y_{index}", aleator.normal(state, 0.5), observation)
    return state
```

### Explicit Parameters

All inference functions use explicit parameters for better discoverability:

```python
result = aleator.mcmc(
    model,
    samples=1000,      # Explicit parameter
    chains=4,          # No **kwargs needed
    seed=42            # Clear what's accepted
)
```

### Zero-Copy Performance

The callback design eliminates data copying between Python and Rust, providing optimal performance for probabilistic programming.
