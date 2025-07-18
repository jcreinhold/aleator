# Aleator Documentation

Welcome to the Aleator documentation! Aleator is a probabilistic programming language (PPL) crate implemented in Rust.

## Documentation Structure

Our documentation follows the [Diataxis](https://diataxis.fr/) framework to help you find exactly what you need:

### 🚀 [Getting Started](getting-started/)

**Learning-oriented tutorials** to help you begin using Aleator.

- Installation and setup
- Your first probabilistic model
- Step-by-step tutorials

### 💡 [Concepts](concepts/)

**Understanding-oriented explanations** of probabilistic programming concepts.

- [Probabilistic Programming](concepts/probabilistic-programming.md) - Why write programs that express uncertainty?
- [Bayesian Inference](concepts/bayesian-inference.md) - The detective story of data
- [Forward and Inverse Problems](concepts/forward-inverse-problems.md) - Why prediction is easy but explanation is hard
- [Uncertainty Quantification](concepts/uncertainty-quantification.md) - Knowing what you don't know

### 📖 [Guides](guides/)

**Task-oriented how-to guides** for specific goals.

- [Performance Optimization](guides/performance-optimization.md) - Making your models fast
- [Parameter Injection](guides/parameter-injection.md) - Foundation for gradient-based inference
- [Architecture Guide](guides/architecture-guide.md) - Understanding Aleator's design

### 📚 [Reference](reference/)

**Information-oriented technical documentation**.

- [Architecture](reference/architecture.md) - Technical architecture details
- [Inference Algorithms](reference/inference-algorithms.md) - Algorithm specifications
- [Core Concepts](reference/core-concepts.md) - Quick reference for key ideas

### 🛠️ [Contributing](contributing/)

**Developer documentation** for contributing to Aleator.

- [Testing Conventions](contributing/testing-conventions.md) - Testing patterns and best practices
- Development setup and workflow

## Learning Paths

### "I want to understand the concepts"

1. Read [Probabilistic Programming](concepts/probabilistic-programming.md)
2. Try the examples in [Getting Started](getting-started/)
3. Explore [Bayesian Inference](concepts/bayesian-inference.md)

### "I want to use this in production"

1. Start with [Getting Started](getting-started/) for practical examples
2. Read [Performance Optimization](guides/performance-optimization.md)
3. Review [Architecture](reference/architecture.md) for technical details

### "I want to contribute"

1. Read [Architecture](reference/architecture.md) for design principles
2. Study [Testing Conventions](contributing/testing-conventions.md)
3. Check [Parameter Injection](guides/parameter-injection.md) for advanced topics

## External Resources

For API documentation, run:

```bash
cargo doc --open
```

For examples, see the `aleator/examples/` directory in the repository.

## Getting Help

- Check our [examples](../aleator/examples/) for practical demonstrations
- Visit the GitHub repository for issues and discussions
- Read [CLAUDE.md](../CLAUDE.md) for AI assistant guidance when working with the codebase
