# Aleator-Py Documentation

This directory contains comprehensive documentation for the aleator-py Python bindings.

## Documentation Structure

### [API.md](API.md)

Complete API reference for the aleator-py package, including:

- Distribution API with factory functions
- Callback-based model specification for MCMC/SMC
- RecordingContext pattern for NUTS
- Result analysis and diagnostics
- Type safety and performance characteristics

### [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md)

Detailed explanation of key design decisions:

- Why callback functions instead of context passing
- Why NUTS uses a different pattern (lazy programs)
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

### [MIGRATION_GUIDE.md](MIGRATION_GUIDE.md)

Step-by-step guide for migrating from context-based to callback-based API:

- API changes by sampler (MCMC, SMC, NUTS)
- Common migration patterns
- Troubleshooting tips
- Performance considerations

## Quick Start

For users:

1. Start with [API.md](API.md) to understand the current API
2. Review [MIGRATION_GUIDE.md](MIGRATION_GUIDE.md) if updating existing code

For contributors:

1. Read [ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md) to understand design choices
2. Follow [DEVELOPMENT_GUIDE.md](DEVELOPMENT_GUIDE.md) for implementation patterns

## Key Concepts

### Callback Functions

MCMC and SMC models receive callback functions instead of context objects:

```python
def model(sample, observe):
    mu = sample("mu", aleator.normal(0, 10))
    observe("y", aleator.normal(mu, 1), data)
```

### NUTS Exception

NUTS requires gradient computation and uses RecordingContext:

```python
def nuts_model(ctx):
    mu = ctx.sample("mu", Normal(0, 10))  # Lazy distributions
    ctx.observe("y", Normal(mu, 1), data)
```

### Zero-Copy Performance

The callback design eliminates data copying between Python and Rust, providing optimal performance for probabilistic programming.
