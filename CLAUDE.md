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
├── aleator-derive/   # Procedural macros (~470 lines)
└── aleator-py/       # Python bindings via PyO3 (~800 lines)
```

### Key Design Principles

1. **Simple Made Easy**: Following Rich Hickey's philosophy, we maintain simple abstractions that do one thing well
2. **Backend Abstraction**: All distributions are generic over `ComputationBackend` for future autodiff
3. **Type Safety**: Mathematical constraints enforced at compile time
4. **Minimal API Surface**: Factory functions provide the primary interface

## Development Commands

### Rust Development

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

# Run specific test categories
cargo test --package aleator inference
cargo test --package aleator-core distributions
```

### Python Bindings (aleator-py)

```bash
# Install development dependencies (use uv for modern Python package management)
uv add --dev maturin pytest mypy ruff

# Development build
uv run maturin develop

# Release build
uv run maturin develop --release

# Build wheel
uv run maturin build --release

# Development workflow
uv run ruff format .           # Format code
uv run ruff check .            # Lint code
uv run mypy aleator_py/        # Type checking
uv run pytest tests/          # Run tests

# Test with both regular and free-threaded Python 3.13
python3.13 -m maturin develop
python3.13t -m maturin develop  # Free-threaded build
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

### aleator-py

- **Python bindings** via PyO3 for high-performance probabilistic programming
- **Distributions**: Direct access to all core distributions with NumPy integration
- **MCMC**: Metropolis-Hastings with parallel chains and convergence diagnostics
- **Context API**: Pythonic interface for probabilistic model definition
- **Type hints**: Full mypy compatibility with zero-copy NumPy operations
- **Python 3.13 Ready**: Supports both regular and free-threaded builds with stable ABI

## Recent Simplifications

1. **Removed**: Distribution backward compatibility layer (634 lines)
2. **Removed**: Try factory functions (redundant with panicking versions)
3. **Removed**: Unused Address methods (`parent()`, `root()`, `depth()`)
4. **Simplified**: aleator-derive from 2,111 to 472 lines
5. **Total reduction**: ~3,500+ lines (>40% of targeted code)

## Testing Philosophy

Following Rust idioms with systematic naming conventions:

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

### Test File Naming Convention

Pattern: `<category>_<specific>_<type>.rs`

- `inference_api_integration.rs` - Integration tests for inference API
- `distributions_discrete_safety.rs` - Safety tests for discrete distributions
- `model_macro_proptest.rs` - Property-based tests for model macros
- `derive_basic_tests.rs` - Basic functionality tests for derive macros

### Example File Naming Convention

Pattern: `tutorial_<number>_<topic>.rs`

- `tutorial_01_weather_prediction.rs` - Basic sampling and probabilistic programs
- `tutorial_02_coin_flipping.rs` - Discrete distributions and analysis
- `tutorial_03_uncertainty_modeling.rs` - Continuous distributions and uncertainty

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

### Rust Best Practices

1. **No Comments**: Do not add code comments unless specifically requested
2. **Idiomatic Rust**: Use iterator chains, pattern matching, and type inference
3. **Error Handling**: Use `thiserror` for structured errors, `?` operator for propagation
4. **Performance**: Zero-cost abstractions, inline small functions
5. **Code Quality**: Run `cargo clippy` and fix all warnings, use `cargo fmt`
6. **Safety**: Prefer `expect()` with descriptive messages over `unwrap()` in production
7. **Memory Management**: Use owned types (`String`, `Vec<T>`) when performance cost is negligible
8. **Testing**: Write unit tests with `#[cfg(test)]` modules, document public APIs with `///`

### Python Bindings Best Practices

1. **Python 3.13 Support**: Use `abi3-py313` feature for stable ABI, handle free-threaded builds
2. **Type Annotations**: Use built-in generic types (`list[str]`, `dict[str, int]`), union operator (`str | int`)
3. **Documentation**: Use Google-style docstrings with Args, Returns, and Raises sections
4. **Error Handling**: Use `PyResult<T>` consistently, leverage automatic error conversion
5. **Performance**: Use `IntoPyObject` trait, prefer `downcast()` over `extract()` when appropriate
6. **Thread Safety**: Use `GILProtected` for thread-safe global state in free-threaded builds

## Python Development Configuration

### PyO3 + Maturin Setup

For optimal Python 3.13 support, ensure proper configuration:

```toml
# In aleator-py/Cargo.toml
[dependencies.pyo3]
version = "0.25"  # Minimum version with Python 3.13 support
features = ["abi3-py313", "extension-module"]

[lib]
name = "aleator_py"
crate-type = ["cdylib"]  # For Python extension modules
```

### Python Project Configuration

```toml
# In aleator-py/pyproject.toml
[build-system]
requires = ["maturin>=1.0,<2.0"]
build-backend = "maturin"

[tool.maturin]
features = ["pyo3/extension-module"]

[tool.ruff]
target-version = "py313"
line-length = 88

[tool.ruff.lint]
select = ["E", "W", "F", "I", "B", "C4", "UP"]
```

### Type Annotations Best Practices

- Use modern Python 3.13+ type syntax: `list[str]`, `dict[str, int]`, `str | int | None`
- Provide comprehensive `.pyi` stub files with `py.typed` marker
- Use Google-style docstrings with Args, Returns, and Raises sections
- Leverage `TypedDict` for structured data and `type` statements for aliases

### Development Workflow

1. **Setup**: `uv init` and `uv add --dev maturin pytest mypy ruff`
2. **Format**: `uv run ruff format .`
3. **Lint**: `uv run ruff check .`
4. **Type check**: `uv run mypy .`
5. **Test**: `uv run pytest`
6. **Build**: `uv run maturin develop`

## Inference Implementation Status

### Production Ready

- **Metropolis-Hastings MCMC**: 430k samples/sec with parallel chains, R̂ diagnostics
- **Forward Sampling**: Prior sampling with ~21k samples/sec for simple models

### In Development

- **Python Bindings**: Basic distribution sampling available, MCMC bindings in progress
- **Benchmarking Suite**: Comparative performance testing vs Stan/Pyro

### Planned (Awaiting Autodiff)

- **HMC/NUTS**: Placeholder implementations exist, require gradient computation
- **Variational Inference**: Architecture supports it, implementation pending
- **Advanced Diagnostics**: ESS, convergence warnings, trace analysis

## Future Work

The codebase is prepared for:

- NUTS/HMC samplers (trace replay infrastructure ready)
- Autodiff integration via Burn (backend abstraction in place)
- Variational inference (distribution framework supports it)

## Gotchas

1. **Address System**: Kept despite seeming complex because it's essential for hierarchical models and future inference
2. **Trace Replay**: The `unsafe` transmute in `Executor::replay` is a lifetime workaround - the trace must outlive the replay
3. **Distribution Storage**: Traces store type names and parameters as strings (limitation for serialization)
4. **Python Bindings Limitations**: Current `aleator-py` only exposes distribution sampling, not full inference pipeline
5. **Context Types**: `Context` (thread-safe) vs `MCMCContext` (single-threaded) - choose based on use case
6. **Python 3.13 Free-Threaded Mode**: ABI3 features are incompatible with free-threaded builds - use separate build configurations
7. **PyO3 Signal Handling**: Use `py.check_signals()?` in long-running operations for proper Ctrl-C handling

## Testing Inference Algorithms

When implementing new inference algorithms:

1. Use the existing trace replay infrastructure
2. Test with both simple and hierarchical models
3. Verify log probability calculations
4. Use property-based testing for correctness
