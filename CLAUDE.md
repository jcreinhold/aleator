# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Aleator is a probabilistic programming language (PPL) crate inspired by Pyro, implemented in Rust. It provides a framework for defining probabilistic programs, sampling from distributions, and performing inference.

## Simplified Architecture

After significant simplification, the codebase is now organized as:

### Workspace Structure

```
aleator/
├── aleator/          # Main user-facing crate (~1,750 lines)
├── aleator-core/     # Core distributions & backend (~1,800 lines)
└── aleator-derive/   # Procedural macros (~470 lines)
```

### Key Design Principles

1. **Simple Made Easy**: Following Rich Hickey's philosophy, we maintain simple abstractions that do one thing well
2. **Backend Abstraction**: All distributions are generic over `ComputationBackend` for future autodiff
3. **Type Safety**: Mathematical constraints enforced at compile time
4. **Minimal API Surface**: Factory functions provide the primary interface

## Development Commands

```bash
# Run all tests
cargo test --workspace

# Run with all warnings as errors
cargo clippy --workspace --all-targets --all-features -- -D warnings

# Format code
cargo fmt

# Run benchmarks
cargo bench

# Build and test everything
cargo test --workspace --all-targets --all-features
```

## Core Abstractions

### ComputationBackend

The foundation for future autodiff integration:

```rust
pub trait ComputationBackend: Send + Sync + Debug + 'static {
    type Scalar: Copy + PartialOrd + Debug + Send + Sync;
    
    fn from_f64(x: f64) -> Self::Scalar;
    fn to_f64(x: Self::Scalar) -> f64;
    // ... mathematical operations
}
```

### Distribution Trait

All distributions implement:

```rust
pub trait Distribution<B: ComputationBackend = SimpleBackend>: Send + Sync {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Scalar;
    fn log_prob(&self, value: B::Scalar) -> B::Scalar;
}
```

### Type Constraints

- `PositiveReal<B>` - Values > 0 (for standard deviations, rates)
- `Probability<B>` - Values in [0, 1] (for probabilities)

## Key Components

### aleator-core

- **backend/**: `ComputationBackend` trait and `SimpleBackend` implementation
- **distributions/**: All probability distributions with factory functions
- **types.rs**: Mathematical type constraints

### aleator

- **program/**: `Executor` for running probabilistic programs, `Address` for hierarchical naming
- **trace/**: Execution traces for inference algorithms
- **inference/**: Currently `ForwardSampler`, extensible for future algorithms

### aleator-derive

- Minimal `Model` derive macro generating `sample()` and `log_prob()` methods
- Simplified from previous complex implementation

## Recent Simplifications

1. **Removed**: Distribution backward compatibility layer (634 lines)
2. **Removed**: Try factory functions (redundant with panicking versions)
3. **Removed**: Unused Address methods (`parent()`, `root()`, `depth()`)
4. **Simplified**: aleator-derive from 2,111 to 472 lines
5. **Total reduction**: ~3,500+ lines (>40% of targeted code)

## Testing Philosophy

Following Rust idioms:

### Unit Tests (in source files)
- Test private/internal implementation details
- Located in `#[cfg(test)] mod tests` blocks
- Can access private items
- Focus: "Is this implemented correctly?"

### Integration Tests (in `tests/` directories)
- Test public API and user-facing functionality
- Each file is compiled as a separate crate
- Only public items accessible
- Focus: "How do users interact with this?"

## Best Practices

### Adding Distributions

1. Implement in `aleator-core/src/distributions/`
2. Add factory function in `factory.rs`
3. Use backend abstraction for all operations
4. Add unit tests for internals, integration tests for public API

### Code Style

- Use factory functions over constructors
- Prefer `Result` types where appropriate, panic for true invariant violations
- Follow Rust API guidelines
- Keep abstractions simple (one role, one concept)

## Important Conventions

1. **No Comments**: Do not add code comments unless specifically requested
2. **Idiomatic Rust**: Use iterator chains, pattern matching, and type inference
3. **Error Handling**: Use `thiserror` for structured errors
4. **Performance**: Zero-cost abstractions, inline small functions

## Future Work

The codebase is prepared for:
- NUTS/HMC samplers (trace replay infrastructure ready)
- Autodiff integration via Burn (backend abstraction in place)
- Variational inference (distribution framework supports it)

## Gotchas

1. **Address System**: Kept despite seeming complex because it's essential for hierarchical models and future inference
2. **Trace Replay**: The `unsafe` transmute in `Executor::replay` is a lifetime workaround - the trace must outlive the replay
3. **Distribution Storage**: Traces store type names and parameters as strings (limitation for serialization)

## Testing Inference Algorithms

When implementing new inference algorithms:
1. Use the existing trace replay infrastructure
2. Test with both simple and hierarchical models
3. Verify log probability calculations
4. Use property-based testing for correctness