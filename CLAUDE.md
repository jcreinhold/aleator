# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Aleator is a probabilistic programming language (PPL) crate inspired by Pyro, implemented in Rust. It provides a framework for defining probabilistic programs, sampling from distributions, and performing inference with a focus on software engineering use cases.

## Workspace Architecture

### Multi-Crate Structure

The repository has been factored into a **multi-crate workspace** with three main components:

1. **`aleator-core`** - Foundation crate containing:
   - Core computation backend abstraction (`ComputationBackend` trait)
   - Distribution implementations with backend generics
   - Type-safe mathematical constraints (`PositiveReal`, `Probability`)
   - Property-based testing infrastructure

2. **`aleator-derive`** - Procedural macros crate:
   - Currently placeholder for future macro development
   - Designed for ergonomic probabilistic programming syntax

3. **`aleator`** - Main user-facing crate:
   - Re-exports core functionality
   - Maintains backward compatibility with original API
   - Provides high-level probabilistic programming interface
   - Includes program execution, trace management, and inference algorithms

## Development Commands

### Building and Testing

- `cargo test --workspace` - Run all tests across all crates
- `cargo test --workspace --doc` - Run documentation tests
- `cargo bench` - Run performance benchmarks with Criterion
- `cargo fmt` - Format code according to project style (120 char line width)
- `cargo clippy --workspace --all-targets --all-features -- -D warnings` - Run comprehensive linting

### Crate-Specific Commands

- `cargo test -p aleator-core` - Test only core abstractions
- `cargo test -p aleator` - Test high-level API and integrations
- `cargo test --doc -p aleator-core` - Test core documentation examples

## Architecture Overview

### Backend Abstraction System

The most significant architectural change is the **computation backend abstraction** in `aleator-core`:

```rust
pub trait ComputationBackend: Send + Sync + Debug + 'static {
    type Scalar: Copy + PartialOrd + Debug + Send + Sync;

    fn from_f64(x: f64) -> Self::Scalar;
    fn to_f64(x: Self::Scalar) -> f64;
    fn add(a: Self::Scalar, b: Self::Scalar) -> Self::Scalar;
    // ... comprehensive mathematical operations
}
```

**Current Implementation:**

- `SimpleBackend` provides zero-cost f64 operations
- All distributions are generic over `ComputationBackend<B>`
- Prepared for future autodiff integration (Burn framework)

### Type System Improvements

**Mathematical Safety Constraints:**

- `PositiveReal<B>` - Ensures values > 0 (standard deviations, rates)
- `Probability<B>` - Ensures values ∈ [0, 1] (probability parameters)
- Compile-time validation with `Option<T>` constructors
- Generic over computation backends for consistency

### Distribution API Changes

**Core Distribution Trait (aleator-core):**

```rust
pub trait Distribution<B: ComputationBackend = SimpleBackend>: Send + Sync {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Scalar;
    fn log_prob(&self, value: B::Scalar) -> B::Scalar;
    fn sample_n<R: Rng>(&self, rng: &mut R, n: usize) -> Vec<B::Scalar>;
}
```

**Factory Functions:**

- Convenient constructors: `normal()`, `uniform()`, `gamma()`, `beta()`, `bernoulli()`, `categorical()`
- Type-safe parameter validation with comprehensive error messages
- Extensive documentation with software engineering use cases

**Backward Compatibility:**

- Original `Distribution` trait maintained in `aleator` crate
- Gradual migration path for existing code
- Both APIs available simultaneously

### Core Module Structure (aleator-core)

1. **`backend/`** - Computation backend abstraction
   - `ComputationBackend` trait definition
   - `SimpleBackend` implementation for f64
   - Property-based tests for backend operations

2. **`distributions/`** - Probability distributions
   - `continuous.rs` - Normal, Uniform, Gamma, Beta
   - `discrete.rs` - Bernoulli, Categorical
   - `factory.rs` - User-friendly constructors
   - `proptest.rs` - Property-based testing

3. **`types.rs`** - Mathematical type constraints
   - `PositiveReal<B>` with validation
   - `Probability<B>` with validation
   - Serde serialization support

### High-Level Module Structure (aleator)

1. **`program/`** - Probabilistic program abstractions
   - `Address` system for hierarchical site naming
   - `Executor` manages program execution and trace recording
   - `Program` trait for executable probabilistic models

2. **`trace/`** - Execution trace management
   - `Trace` stores sample sites with values and log probabilities
   - `SampleSite` represents individual sampling operations
   - `TraceReplay` enables inference through trace modification

3. **`inference/`** - Probabilistic inference algorithms
   - `Inference` trait for extensible inference methods
   - `ForwardSampler` for basic sampling
   - Statistics tracking with `InferenceStats`

4. **`distributions/`** - Backward compatibility layer
   - Maintains original API for existing code
   - Wraps aleator-core distributions

## Key Design Patterns

- **Backend abstraction**: Zero-cost abstractions with future extensibility
- **Type safety**: Mathematical constraints enforced at compile time
- **Trait-based extensibility**: Easy to add new distributions and backends
- **Hierarchical addressing**: Supports nested probabilistic models
- **Trace-based execution**: Enables sophisticated inference algorithms
- **Comprehensive error handling**: Using `thiserror` for structured errors

## Code Quality Standards

- **Rust Edition 2024** with modern language features
- **Comprehensive Clippy configuration** enforcing performance and correctness
- **120-character line width** consistently applied
- **Extensive documentation** with tested examples
- **Property-based testing** for mathematical correctness
- **Cross-platform compatibility** with optional `no_std` support

## Implementation Guidelines

### Adding New Distributions

1. **Core Implementation** (aleator-core):

   ```rust
   impl<B: ComputationBackend> Distribution<B> for MyDistribution<B> {
       fn sample<R: Rng>(&self, rng: &mut R) -> B::Scalar { /* ... */ }
       fn log_prob(&self, value: B::Scalar) -> B::Scalar { /* ... */ }
   }
   ```

2. **Factory Function** (aleator-core/src/distributions/factory.rs):

   ```rust
   pub fn my_distribution(param: f64) -> MyDistribution<SimpleBackend> {
       // Type-safe parameter validation
       // Comprehensive documentation with examples
   }
   ```

3. **Backward Compatibility** (aleator/src/distributions/):
   - Wrap core implementation for existing API
   - Maintain original method signatures

### Testing Requirements

- **Unit tests** for each distribution implementation
- **Property-based tests** using `proptest` for mathematical properties
- **Documentation tests** ensuring all examples work
- **Integration tests** for full probabilistic programs
- **Benchmark tests** for performance monitoring

### Backend Integration

For future autodiff backends:

1. Implement `ComputationBackend` trait
2. All distributions automatically support new backend
3. Type constraints work seamlessly across backends
4. No changes required to user code

## Key Implementation Notes

### Current Architecture

- All distributions are generic over `ComputationBackend<B>`
- Type constraints use the same backend system
- Factory functions provide ergonomic defaults with `SimpleBackend`
- Backward compatibility maintained through re-exports

### Future Extensibility

- Backend abstraction prepared for autodiff integration
- Type system supports arbitrary scalar types
- Distribution implementations are backend-agnostic
- Inference algorithms can leverage gradient information

### Performance Considerations

- `SimpleBackend` provides zero-cost abstractions
- Inline optimizations for common operations
- Property-based testing ensures numerical stability
- Benchmarks monitor performance regressions

## Testing Strategy

### Test Organization

- **aleator-core**: Mathematical correctness and backend operations
- **aleator**: High-level API and integration scenarios
- **Property-based**: Mathematical properties and edge cases
- **Documentation**: All README and tutorial examples

### Test Execution

- All tests pass with `cargo test --workspace`
- Documentation tests validate examples with `cargo test --doc`
- Property-based tests use `proptest` for random inputs
- Benchmarks use `criterion` for performance measurement

### Quality Assurance

- **Clippy passes** with all warnings as errors
- **Floating-point comparisons** use `approx` crate
- **Mathematical edge cases** explicitly tested
- **Serialization/deserialization** tested with serde

## Future Roadmap

### Immediate (v0.1)

- ✅ Backend abstraction system
- ✅ Type-safe mathematical constraints
- ✅ Core distribution implementations
- ✅ Comprehensive testing infrastructure

### Near-term (v0.2)

- NUTS sampler with finite difference gradients
- Enhanced inference algorithms
- Performance optimizations

### Medium-term (v0.3-v0.4)

- Burn integration for autodiff
- Variational inference (ADVI)
- GPU acceleration support

### Long-term (v0.5+)

- Deep probabilistic models
- Advanced inference techniques
- Distributed computing support
