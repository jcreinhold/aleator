# Aleator Documentation

This directory contains the essential documentation for understanding and using Aleator.

## Getting Started

### For Beginners

1. **[About Probabilistic Programming](about-probabilistic-programming.md)** - Why write programs that express uncertainty?
2. **[Tutorials](TUTORIALS.md)** - Learn through hands-on examples
3. **[Core Concepts](CONCEPTS.md)** - Quick reference for key ideas

### Deep Dives

- **[About Bayesian Inference](about-bayesian-inference.md)** - The detective story of data
- **[About Uncertainty Quantification](about-uncertainty-quantification.md)** - Knowing what you don't know
- **[About Forward and Inverse Problems](about-forward-and-inverse-problems.md)** - Why prediction is easy but explanation is hard
- **[About the Aleator Architecture](about-aleator-architecture.md)** - Why Aleator works this way
- **[About Performance and Scalability](about-performance-and-scalability.md)** - The reality check

## Technical Documentation

- **[ARCHITECTURE.md](ARCHITECTURE.md)** - Technical architecture reference
- **[INFERENCE.md](INFERENCE.md)** - Details on inference algorithms
- **[PARAMETER_INJECTION.md](PARAMETER_INJECTION.md)** - How gradient-based inference works
- **[TESTING_CONVENTIONS.md](TESTING_CONVENTIONS.md)** - Testing patterns and conventions

## Learning Paths

### "I want to understand the concepts"

1. Read [About Probabilistic Programming](about-probabilistic-programming.md)
2. Try the examples in [Tutorials](TUTORIALS.md)
3. Explore [About Bayesian Inference](about-bayesian-inference.md)

### "I want to use this in production"

1. Start with [Tutorials](TUTORIALS.md) for practical examples
2. Read [About Performance and Scalability](about-performance-and-scalability.md)
3. Review [ARCHITECTURE.md](ARCHITECTURE.md) for technical details

### "I want to contribute"

1. Read [ARCHITECTURE.md](ARCHITECTURE.md) for design principles
2. Study [TESTING_CONVENTIONS.md](TESTING_CONVENTIONS.md)
3. Check [PARAMETER_INJECTION.md](PARAMETER_INJECTION.md) for advanced topics

## External Resources

For API documentation, run:

```bash
cargo doc --open
```

For examples, see the `examples/` directory in the main crate.
