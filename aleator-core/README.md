# aleator-core

Core mathematical primitives for probabilistic computation.

## Purpose

This crate provides the foundational mathematical building blocks that are independent of any execution model or inference algorithm. Think of it as the "pure math" layer of Aleator.

## What Belongs Here

### ✅ Distributions
- Probability distributions (Normal, Beta, Gamma, etc.)
- Distribution trait and implementations
- Mathematical operations on distributions

### ✅ Computation Backends
- `ComputationBackend` trait defining numerical operations
- Backend implementations (NativeBackend, BurnBackend)
- Backend-agnostic mathematical functions

### ✅ Mathematical Types
- Type constraints (PositiveReal, Probability)
- Mathematical constants and utilities
- Pure numerical computations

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
use aleator_core::distributions::{Normal, Distribution};
use aleator_core::backend::{ComputationBackend, NativeBackend};

// Create a distribution
let normal = Normal::<NativeBackend>::new(
    NativeBackend::from_f64(0.0),
    PositiveReal::new(NativeBackend::from_f64(1.0)).unwrap()
);

// Compute log probability (pure math)
let log_prob = normal.log_prob(&NativeBackend::from_f64(1.5));
```

## Dependencies

This crate should have minimal dependencies:
- `rand` - For distribution trait definitions only
- `rand_distr` - For standard distribution algorithms
- Mathematical utilities as needed

It should NOT depend on:
- Execution frameworks
- Async runtimes
- Serialization libraries (unless for core types)
- UI or visualization tools
