# Aleator Python Bindings

Python bindings for the Aleator probabilistic programming library.

## Installation

```bash
pip install aleator-py
```

## Usage

```python
import aleator_py as aleator

# Create distributions
normal = aleator.Normal(0.0, 1.0)
beta = aleator.Beta(2.0, 2.0)

# Sample from distributions
sample = normal.sample()

# Compute log probabilities
log_prob = normal.log_prob(0.5)
```

## Development

This package is built with [maturin](https://github.com/PyO3/maturin) and PyO3.

To build locally:
```bash
uv sync
```
