# aleator-core

Core mathematical primitives for high-performance probabilistic computation.

## Purpose

This crate provides the foundational mathematical building blocks that are independent of any execution model or inference algorithm. Think of it as the "pure math" layer of Aleator, optimized for scalar-first performance.

## What Belongs Here

### ✅ Distributions
- Probability distributions (Normal, Beta, Gamma, etc.)
- Distribution trait and implementations
- Mathematical operations on distributions
- Optimized sampling algorithms (Ziggurat, Marsaglia-Tsang)

### ✅ Computation Backends
- `ComputeBackend` trait defining numerical operations
- Backend implementations (NativeBackend for scalar operations)
- Backend-agnostic mathematical functions
- Direct f64 operations for minimal overhead

### ✅ Mathematical Types
- Type constraints (PositiveReal, Probability)
- Mathematical constants and utilities
- Pure numerical computations
- Fast RNG with deterministic seeding

## What Does NOT Belong Here

### ❌ Execution Models
- No contexts, traces, or program execution
- No sampling strategies or RNG management
- No state management or side effects

### ❌ Inference Algorithms
- No MCMC, HMC, or variational inference
- No samplers or optimizers
- No convergence diagnostics

### ❌ User-Facing APIs
- No high-level model builders
- No convenience wrappers
- No application-specific logic

## Design Principles

1. **Pure Functions**: Everything should be a pure mathematical computation
2. **Backend Agnostic**: Code works with any `ComputationBackend`
3. **No Side Effects**: No I/O, no randomness (except trait definitions)
4. **Minimal Dependencies**: Only essential mathematical libraries

## Example

```rust
use aleator_core::distributions::{normal, Distribution};
use aleator_core::backend::NativeBackend;
use aleator_core::sampling::new_rng;

// Create a distribution using factory function
let backend = NativeBackend::<f64>::new();
let dist = normal(&backend, 0.0, 1.0);

// Sample efficiently
let mut rng = new_rng();
let sample = dist.sample(&mut rng);

// Compute log probability (pure math)
let value = backend.scalar(1.5);
let log_prob = dist.log_prob(&value);
```

## Performance Characteristics

- **Sampling**: Optimized algorithms for all distributions
- **Log probability**: Direct mathematical computation
- **Zero allocations**: All operations work with stack-allocated values
- **Deterministic testing**: Seeded RNG for reproducible results

## Dependencies

This crate has minimal dependencies:
- `fastrand` - Fast, simple RNG for high-performance sampling
- `libm` - Mathematical functions for no_std support
- `num-traits` - Numeric traits for generic programming
- `thiserror` - Zero-cost error handling

It does NOT depend on:
- Heavy tensor libraries
- Execution frameworks
- Async runtimes
- Serialization libraries (unless for core types)
- UI or visualization tools

## Scalar-First Architecture

The core design principle is scalar-first computation:

1. **Direct Operations**: Work with `f64` values directly
2. **Minimal Wrapping**: Tensors are thin wrappers around scalars
3. **Fast Algorithms**: Ziggurat for normal, Marsaglia-Tsang for gamma
4. **Cache Friendly**: All data fits in CPU cache lines
