# aleator

Probabilistic programming through execution contexts and inference algorithms.

## Purpose

This crate provides the execution layer for probabilistic programs. It handles how programs run, how random choices are recorded, and how inference algorithms explore the probabilistic space. This is where mathematical primitives from `aleator-core` come to life.

## What Belongs Here

### ✅ Execution Contexts

- `Context<B>` for running probabilistic programs
- Trace recording and management
- Random number generation and control
- Parameter injection for inference

### ✅ Inference Algorithms

- MCMC samplers (Metropolis-Hastings, HMC, NUTS)
- Variational inference methods
- Forward sampling
- Importance sampling

### ✅ Program Abstractions

- High-level APIs for defining models
- Model execution and evaluation
- Trace replay and manipulation

### ✅ Diagnostics & Utilities

- Convergence diagnostics (R̂, ESS, etc.)
- Chain management and parallelization
- Result analysis and visualization helpers

## What Does NOT Belong Here

### ❌ Distribution Implementations

- Core distributions belong in `aleator-core`
- Only thin wrappers or adapters here

### ❌ Pure Mathematical Operations

- Mathematical functions belong in `aleator-core`
- Backend implementations belong in `aleator-core`

### ❌ Domain-Specific Models

- Example models belong in examples/
- Application-specific code belongs in separate crates

## Design Principles

1. **Execution Focus**: Everything about running probabilistic programs
2. **Backend Generic**: Works with any `ComputationBackend` from `aleator-core`
3. **Inference Ready**: Designed for efficient inference algorithms
4. **User Friendly**: High-level APIs that hide complexity

## Example

```rust
use aleator::{Context, normal};
use aleator_core::backend::SimpleBackend;

// Create execution context
let mut ctx = Context::<SimpleBackend>::new();

// Run probabilistic program
let x = ctx.sample("x", &normal(0.0, 1.0))?;
let y = ctx.sample("y", &normal(x, 1.0))?;
ctx.observe("data", &normal(y, 0.1), 2.3)?;

// Get execution trace
let trace = ctx.trace()?;
println!("Log probability: {}", trace.total_log_prob());
```

## Dependencies

This crate can have richer dependencies:

- `aleator-core` - For distributions and backends
- `rand` - For RNG management
- `rayon` - For parallel chain execution
- `thiserror` - For error handling
- Statistical libraries for diagnostics

## Relationship to aleator-core

```
aleator-core (Pure Math)          aleator (Execution)
├── Distributions      ──uses──>  ├── Context
├── Backends                       ├── Inference Algorithms
└── Type Constraints               └── Diagnostics
```

The separation is clean: `aleator-core` provides the "what" (mathematical objects), while `aleator` provides the "how" (execution and inference).
