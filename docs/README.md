# Aleator Documentation

Welcome to the Aleator documentation! Aleator is a probabilistic programming language (PPL) crate implemented in Rust.

## Documentation Structure

Our documentation follows the [Diataxis](https://diataxis.fr/) framework to help you find exactly what you need:

### 🚀 [Tutorials](tutorials/)

**Learning-oriented** guides that teach through hands-on examples.

- [Your First Probabilistic Decision](tutorials/01-first-decision.md) - Build a smart retry mechanism
- [Analyzing A/B Tests](tutorials/02-ab-testing.md) - Make better decisions with Bayesian inference
- More step-by-step tutorials

### ⚡ [Getting Started](getting-started/)

**Quick start** for those who want to dive right in.

- Installation and setup
- Basic examples
- Example applications

### 💡 [Concepts](concepts/)

**Understanding-oriented explanations** of probabilistic programming concepts.

- [Probabilistic Programming](concepts/probabilistic-programming.md) - Why write programs that express uncertainty?
- [Bayesian Inference](concepts/bayesian-inference.md) - The detective story of data
- [Forward and Inverse Problems](concepts/forward-inverse-problems.md) - Why prediction is easy but explanation is hard
- [Uncertainty Quantification](concepts/uncertainty-quantification.md) - Knowing what you don't know

### 📖 [Guides](guides/)

**Task-oriented how-to guides** for specific goals.

- [Performance Optimization](guides/performance-optimization.md) - Making your models fast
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

### "I'm new to probabilistic programming"

1. Start with [Tutorial 1: Your First Probabilistic Decision](tutorials/01-first-decision.md)
2. Read [Probabilistic Programming](concepts/probabilistic-programming.md) for background
3. Continue with more [Tutorials](tutorials/)

### "I want to use this in production"

1. Review [Getting Started](getting-started/) for practical examples
2. Read [Production Deployment](guides/production-deployment.md)
3. Study [Performance Optimization](guides/performance-optimization.md)

### "I'm migrating from another PPL"

1. Check [Migrating from Stan](guides/migrating-from-stan.md)
2. Explore [Architecture](reference/architecture.md) for design differences
3. Try the [Tutorials](tutorials/) to get hands-on experience

### "I want to contribute"

1. Read [Architecture](reference/architecture.md) for design principles
2. Study [Testing Conventions](contributing/testing-conventions.md)
3. Review [Performance Optimization](guides/performance-optimization.md) for performance patterns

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
