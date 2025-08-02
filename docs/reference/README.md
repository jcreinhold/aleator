# Reference - Technical Documentation

This section contains detailed technical reference documentation for Aleator.

## Available References

### [Architecture](architecture.md)

Technical architecture reference covering:

- ComputationBackend trait and implementations
- Context and execution model
- Distribution framework
- Type safety and constraints

### [Inference Algorithms](inference-algorithms.md)

Detailed specifications of inference algorithms:

- Metropolis-Hastings MCMC
- Forward sampling
- HMC (in development)
- Performance characteristics and benchmarks

### [Address System](address-system.md)

Detailed technical reference for Aleator's zero-allocation address system:

- Address types and structural representation
- How addresses enable inference algorithms
- Zero-allocation design and performance benefits
- API usage patterns and best practices

### [Core Concepts](core-concepts.md)

Quick reference for key concepts:

- Distributions and their properties
- Sampling vs inference
- Context and trace management
- Backend abstraction

### [Performance Benchmarks](performance-benchmarks.md)

Concrete performance measurements:

- Comparison with Stan, PyMC, and Pyro
- Micro-benchmarks for core operations
- Real-world application benchmarks
- Scaling characteristics and hardware details

## Using This Reference

This documentation is intended for:

- **Implementers** extending Aleator with new features
- **Advanced users** needing detailed technical information
- **Contributors** understanding the codebase architecture

For learning-oriented content, see [Getting Started](../getting-started/).
For conceptual understanding, visit [Concepts](../concepts/).

## API Documentation

For detailed API documentation with all types and functions:

```bash
cargo doc --open
```
