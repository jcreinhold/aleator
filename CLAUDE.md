# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Aleator is a probabilistic programming language (PPL) crate inspired by Pyro, implemented in Rust. It provides a framework for defining probabilistic programs, sampling from distributions, and performing inference.

### Workspace Structure

```
aleator/
├── benchmarks/       # Comprehensive benchmark suite
├── profiling/        # Performance profiling tools
└── crates/
    ├── aleator/              # Main user-facing crate
    ├── aleator-autodiff/     # JIT-compiled automatic differentiation
    ├── aleator-core/         # Core distributions & backend
    ├── aleator-derive/       # Procedural macros
    ├── aleator-diagnostics/  # Chain diagnostics (R̂, ESS)
    ├── aleator-forward/      # Forward sampling implementation
    ├── aleator-linalg/       # Linear algebra operations
    ├── aleator-mcmc/         # Metropolis-Hastings MCMC
    ├── aleator-nuts/         # No-U-Turn Sampler (NUTS)
    ├── aleator-py/           # Python bindings via PyO3
    ├── aleator-simd/         # SIMD optimizations
    └── aleator-smc/          # Sequential Monte Carlo
```

### Key Design Principles

1. **Simple Made Easy**: Following Rich Hickey's philosophy, we maintain simple abstractions that do one thing well
2. **Scalar-First Design**: Direct f64 operations throughout - no backends, no tensors, just fast floating-point math
3. **Type Safety**: Mathematical constraints enforced at compile time
4. **Minimal API Surface**: Factory functions provide the primary interface

## Development Commands

### Rust Development

```bash
# Run all tests
cargo test --workspace

# Run clippy across the all crates
cargo clippy --workspace --all-targets --features "std"

# Format code
cargo fmt

# Run benchmarks (see Benchmarking section below)
cargo bench

# Build and test everything
cargo test --workspace --all-targets --features "std"

# Run specific test categories
cargo test --package aleator inference
cargo test --package aleator-core distributions
```

### Benchmarking

The project includes a comprehensive benchmark suite organized by functionality:

```bash
# Quick validation benchmarks (5s measurement windows)
cargo bench --bench bench_mcmc_quick

# Comprehensive micro-benchmarks (30-60s measurement windows)
cargo bench --bench bench_mcmc_micro

# Core library primitives
cargo bench --bench bench_core_primitives

# End-to-end MCMC integration tests
cargo bench --bench bench_mcmc_integration

# Parallel chain performance
cargo bench --bench bench_mcmc_parallel

# Forward sampling (non-MCMC)
cargo bench --bench bench_forward_sampling
```

For detailed benchmark information, see `aleator/benches/README.md`.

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
```

## Key Components

### aleator-core

- **distributions/**: All probability distributions with factory functions
- **sampling.rs**: RNG utilities and sampling infrastructure

### aleator

- Main user-facing crate that re-exports key functionality
- Provides unified API for probabilistic programming

### aleator-autodiff

- **JIT-compiled automatic differentiation** via Cranelift
- **Batch operations** (Sum, Product) for handling 1000+ parameters
- **Tree balancing** to prevent stack overflow
- **Forward and reverse mode** gradient computation
- Enables NUTS sampler with efficient gradient computation

### aleator-mcmc

- Full Metropolis-Hastings implementation with diagnostics and parallel chains

### aleator-nuts

- No-U-Turn Sampler implementation
- Integrates with aleator-autodiff for gradient-based sampling

### aleator-forward

- Prior sampling with dedicated context and configuration

### aleator-smc

- Sequential Monte Carlo with particle filtering and resampling

### aleator-derive

- Minimal `Model` derive macro generating `sample()` and `log_prob()` methods
- Simplified from previous complex implementation

### aleator-py

- **Python bindings** via PyO3 for high-performance probabilistic programming
- **Distributions**: Normal, Beta, Uniform, Gamma, Bernoulli, Categorical - all scalar-first design
- **MCMC**: Full Metropolis-Hastings implementation with parallel chains and R̂ diagnostics
- **Context API**: PyContext with sample/observe methods for model definition
- **SMC**: Sequential Monte Carlo for state-space models and dynamic inference
- **Type hints**: Full mypy compatibility with .pyi stubs
- **Python 3.13 Ready**: Supports both regular and free-threaded builds with stable ABI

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

Pattern: `<engineering_use_case>.rs`

- `retry_strategy.rs` - Intelligent retry decisions using expected value
- `anomaly_detection.rs` - Production metric anomaly detection
- `ab_testing.rs` - Bayesian A/B test analysis
- `sensor_calibration.rs` - Sensor drift and calibration modeling
- `service_reliability.rs` - Circuit breakers and SLA calculations

## Best Practices

### Code Style

- Use factory functions over constructors
- Prefer `Result` types where appropriate, panic for true invariant violations
- Follow Rust API guidelines
- Keep abstractions simple (one role, one concept)

## Automatic Differentiation (aleator-autodiff)

### Current Implementation Status

**Fully Implemented**: The aleator-autodiff crate provides JIT-compiled automatic differentiation with:

- **Cranelift JIT backend** for native code generation
- **Forward and reverse mode** differentiation
- **Batch operations** (Sum, Product) for scalability to 1000+ parameters
- **Tree balancing** optimization to prevent stack overflow
- **Distribution-aware CSE** that preserves semantic context
- **NUTS integration** via `NUTSAutodiffAdapter`

#### Integration Points Identified

1. **Model Execution Interface**
   - Current: `Program<Context>` trait with `sample()` and `observe()` methods
   - Addition: Extend context to support gradient computation alongside log probability
   - Compatibility: Existing models continue to work unchanged

2. **Mathematical Infrastructure**
   - **Existing**: Custom `linalg` module with vector/matrix operations in `aleator/src/metropolis_hastings/linalg/`
   - **Existing**: Jacobian adjustment infrastructure for transformations
   - **Addition**: Autodiff module can leverage existing pure function design in `ops.rs`

3. **Performance Requirements**
   - **Target**: Match existing 11.3M samples/sec for forward sampling
   - **Memory**: Leverage existing memory optimization patterns (arena allocation, 32-parameter inline capacity)
   - **Integration**: Use existing benchmarking infrastructure for validation

#### Discovered: HMC Foundation Already Exists

- **Git History**: Partial HMC implementation was developed but blocked by lack of autodiff backend
- **Documentation**: References to NUTS implementation waiting for autodiff
- **Opportunity**: This autodiff implementation directly unblocks existing HMC work

#### Code Quality Standards for Autodiff Module

1. **Error Handling**: Use `thiserror` following existing `InferenceError` patterns
2. **Testing**: Unit tests (`#[cfg(test)]`), integration tests (`tests/`), benchmarks (`benches/`)
3. **Performance**: Criterion benchmarks, profiling integration, memory pool optimization
4. **Documentation**: Google-style docstrings, comprehensive API docs, examples
5. **Safety**: Follow existing clippy configuration, use saturating arithmetic, proper bounds checking

#### Dependencies and Compatibility

- **Current Deps**: `thiserror`, `tracing`, `fastrand`, `fxhash` - no conflicts with autodiff needs
- **Scalar-First**: Perfect match - autodiff can work directly with f64 operations
- **No External Math Libraries**: Clean slate for custom implementation

### Key Features

1. **Stack Overflow Prevention**: Iterative graph traversal and batch operations handle models with 1000+ parameters
2. **Performance**: JIT compilation provides 10-100x speedup over tape-based autodiff
3. **Memory Efficiency**: 50% reduction for deep chains via batch operations
4. **Correctness**: Comprehensive gradient testing with numerical verification

#### Performance Targets Based on Existing Patterns

- **Gradient Computation**: Target <100ns per operation (based on existing distribution sampling benchmarks)
- **Memory Usage**: Follow existing 32-parameter inline optimization patterns
- **Zero Allocation**: Leverage existing memory pool patterns for repeated evaluations

## Important Conventions

### Rust Best Practices

1. **Idiomatic Rust**: Use iterator chains, pattern matching, and type inference
2. **Error Handling**: Use `thiserror` for structured errors, `?` operator for propagation
3. **Performance**: Zero-cost abstractions, inline small functions
4. **Code Quality**: Run `cargo clippy` and fix all warnings, use `cargo fmt`
5. **Safety**: Prefer `expect()` with descriptive messages over `unwrap()` in production
6. **Memory Management**: Use owned types (`String`, `Vec<T>`) when performance cost is negligible
7. **Testing**: Write unit tests with `#[cfg(test)]` modules, document public APIs with `///`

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
features = ["abi3-py313", "extension-module"]
version = "0.25"                              # Minimum version with Python 3.13 support

[lib]
crate-type = ["cdylib"] # For Python extension modules
name = "aleator_py"
```

### Python Project Configuration

```toml
# In aleator-py/pyproject.toml
[build-system]
build-backend = "maturin"
requires = ["maturin>=1.0,<2.0"]

[tool.maturin]
features = ["pyo3/extension-module"]

[tool.ruff]
line-length = 88
target-version = "py313"

[tool.ruff.lint]
select = ["B", "C4", "E", "F", "I", "UP", "W"]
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

- **Metropolis-Hastings MCMC**: Parallel chains, R̂ diagnostics, adaptive step size
- **Forward Sampling**: Prior sampling with ~11.3M samples/sec for simple models
- **Sequential Monte Carlo (SMC)**: Particle filtering for dynamic models
- **Python Bindings**: Full MCMC pipeline with diagnostics and parallel chains
- **Benchmarking Suite**: Comprehensive performance testing with stable measurement protocols

### Performance Achievements

- **CompactDistribution Creation**: ~2ns (eliminated 27% execution time bottleneck)
- **ExecutionTrace**: Separate worlds design - stores only parameters, not observations
- **Address System**:
  - **NEW: Auto addresses** via `auto()` function: <1ns (compile-time unique addresses)
  - Static addresses ~1ns, indexed addresses optimized for loops
  - 11x faster than static string interning, 32x faster than dynamic strings
- **Memory**: 32-parameter inline capacity with arena-like allocation

## Gotchas

1. **Address System**:
   - **NEW: Auto addresses** via `auto()` function - compile-time unique addresses with zero runtime cost (<1ns)
   - Static addresses for compile-time names (~1ns)
   - Dynamic for runtime (~25ns)
   - Use `auto()` for best performance, avoid `format!(...)` in sample statements
   - Example: `ctx.sample(auto(), &dist)?` creates unique address per call site
2. **Context Types**: Thread-safe `Context` from aleator-core used throughout
3. **Distribution Storage**: Traces store type names and parameters as strings (limitation for serialization)
4. **Python Bindings**: Full MCMC inference pipeline available, including diagnostics and parallel chains
5. **PyO3 Signal Handling**: Use `py.check_signals()?` in long-running operations for proper Ctrl-C handling
6. **PyO3 Extension Module Configuration**: The `extension-module` feature is NOT default to allow `cargo test` to work. See `aleator-py/docs/DEVELOPMENT_GUIDE.md` for the full explanation of this critical configuration choice.
7. **Scalar-First Design**: All operations use f64 directly - custom autodiff via aleator-autodiff crate

## Testing Inference Algorithms

When implementing new inference algorithms:

1. Use the existing trace replay infrastructure
2. Test with both simple and hierarchical models
3. Verify log probability calculations
4. Use property-based testing for correctness
