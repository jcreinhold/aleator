# Aleator Architecture

## Overview

Aleator is a probabilistic programming language (PPL) crate for Rust that enables software engineers to build systems that reason about uncertainty. This document describes the core architecture and design decisions.

## Core Principles

1. **Simple Made Easy**: Following Rich Hickey's philosophy, we separate concerns and maintain simple abstractions
2. **Type Safety**: Mathematical constraints enforced at compile time
3. **Backend Abstraction**: All operations are generic over `ComputationBackend` for future autodiff integration
4. **Zero-Cost Abstractions**: Performance-critical paths avoid virtual dispatch

## Architecture Components

### ComputationBackend

The foundation for all numerical operations, enabling future autodiff integration:

```rust
pub trait ComputationBackend: Send + Sync + Debug + 'static {
    type Scalar: Copy + PartialOrd + Debug + Send + Sync;
    type Tensor: Clone + Debug + Send + Sync;

    // Scalar operations
    fn from_f64(x: f64) -> Self::Scalar;
    fn to_f64(x: &Self::Scalar) -> f64;
    // ... mathematical operations
}
```

Currently implemented:

- `NativeBackend`: Direct f64 operations for CPU computation
- `BurnBackend` (planned): GPU-accelerated autodiff via Burn

### Value System

A unified type supporting both scalars and tensors with automatic broadcasting:

```rust
pub enum Value<B: ComputationBackend> {
    Scalar(B::Scalar),
    Tensor(B::Tensor),
}
```

This enables the same natural syntax for both simple business logic and complex ML models.

### Distribution Trait

All probability distributions implement:

```rust
pub trait Distribution<B: ComputationBackend>: Send + Sync {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Scalar;
    fn log_prob(&self, value: &B::Scalar) -> B::Scalar;
}
```

### Context-Based Execution

The `Context` manages program execution, trace recording, and parameter injection:

```rust
pub struct Context<B: ComputationBackend> {
    trace: ExecutionTrace<B>,
    rng: Box<dyn RngCore + Send>,
    parameter_store: Option<ParameterStore<B>>,
}
```

Key features:

- Hierarchical addressing for nested models
- Thread-safe execution
- Parameter injection for gradient-based inference

### Inference Algorithms

Current:

- **Forward Sampling**: Direct sampling from priors
- **Metropolis-Hastings**: General-purpose MCMC

Planned (with Burn integration):

- **HMC/NUTS**: Gradient-based sampling for high dimensions
- **Variational Inference**: Optimization-based approximate inference

## Parameter Injection

Critical for gradient-based inference, parameter injection allows us to evaluate programs at specific parameter values:

1. **Discovery Phase**: Run program to identify all parameters
2. **Evaluation Phase**: Re-run with injected values to compute log probabilities
3. **Gradient Computation**: Use finite differences (current) or autodiff (future)

This transforms probabilistic programs into differentiable functions.

## Design Decisions

### Why Generic Over Backend?

Supporting both simple CPU computation and GPU-accelerated autodiff requires abstraction. The backend trait provides:

- Zero overhead for simple models (monomorphization)
- Seamless upgrade path to GPU/autodiff
- Type safety preventing backend mixing

### Why Value Enum?

The unified Value type enables:

- Same API for scalars and tensors
- Natural arithmetic with automatic broadcasting
- Progressive complexity (start simple, scale up)

### Why Context-Based Execution?

Context provides:

- Clean separation of program logic from execution strategy
- Natural hierarchical model support
- Thread-safe parameter management
- Future extensibility for new inference algorithms

## Performance Considerations

- **Monomorphization**: Generic functions compile to specialized versions
- **Inline Hints**: Critical paths marked for inlining
- **Allocation Strategy**: Pre-allocate where possible
- **Parallel Inference**: Thread-safe design enables parallel chains

## Future Extensions

The architecture is designed to support:

- GPU acceleration via Burn backend
- Automatic differentiation for HMC/NUTS
- Distributed inference across machines
- Custom inference algorithms
- Streaming inference for online learning

## Summary

Aleator's architecture balances simplicity, performance, and extensibility. By maintaining clean abstractions and leveraging Rust's type system, we provide a foundation for both current probabilistic programming needs and future advanced inference methods.
