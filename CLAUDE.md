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
    ├── aleator/                # Main user-facing crate
    ├── aleator-address/        # Address system for sample sites in traces
    ├── aleator-autodiff/       # Automatic differentiation
    ├── aleator-derive/         # Procedural macros
    ├── aleator-diagnostics/    # Chain diagnostics (R̂, ESS)
    ├── aleator-distributions/  # Distribution implementations
    ├── aleator-forward/        # Forward sampling implementation
    ├── aleator-macros/         # Metropolis-Hastings MCMC
    ├── aleator-math/           # Mathematical functions and operations
    ├── aleator-mcmc/           # Metropolis-Hastings MCMC
    ├── aleator-model/          # Core traits and structs for context, program, etc.
    ├── aleator-nuts/           # No-U-Turn Sampler (NUTS)
    ├── aleator-py/             # Python bindings via PyO3
    ├── aleator-ram/            # Robust Adaptive MCMC
    ├── aleator-smc/            # Sequential Monte Carlo
    └── aleator-tracy/          # Tracing instrumentation with `tracy`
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
cargo test --package aleator-distributions distributions

# Run single test
cargo test --package aleator-mcmc test_name

# Run tests with logging output
RUST_LOG=aleator=debug cargo test --package aleator-mcmc test_name -- --nocapture

# Run tests with backtrace on panic
RUST_BACKTRACE=1 cargo test --package aleator test_name -- --nocapture
```

### Benchmarking

The project includes comprehensive benchmarks:

```bash
# Quick validation benchmarks (5s measurement windows)
cargo bench --bench bench_mcmc_quick

# Full benchmark suite
cargo bench --package aleator-benchmarks

# Run specific benchmark category
cargo bench --bench bench_conjugate_models
cargo bench --bench bench_standard_models
cargo bench --bench bench_challenging_models
cargo bench --bench bench_comparison_suite
```

### Python Bindings (aleator-py)

```bash
# Development build
uv run maturin develop

# Development workflow
uv run ruff format .           # Format code
uv run ruff check .            # Lint code
uv run mypy aleator_py/        # Type checking
uv run pytest tests/          # Run tests
```

### Profiling and Performance Analysis

The project includes sophisticated profiling tools in the `profiling/` directory:

```bash
# Setup profiling (first time only)  
./profiling/scripts/setup_profiling.sh

# Profile all targets with optimized settings
./profiling/scripts/profile.sh all

# Profile specific target
./profiling/scripts/profile.sh hot-path
./profiling/scripts/profile.sh scaling
./profiling/scripts/profile.sh distribution

# Available targets: all, hot-path, scaling, distribution, mh, trace, quick

# Build with Tracy profiling support (nanosecond precision)
cargo build --features tracy --release

# View results (flamegraphs generated in profiling_results/)
go tool pprof -http=:8080 profiling_results/hot_path.pb
```

### Quality Assurance Tools

```bash  
# Security and license auditing
cargo deny check          # Check licenses, advisories, and bans
cargo audit              # Security vulnerability audit

# Code quality
cargo clippy --workspace --all-targets --features "std"
cargo fmt --all         # Format all code
typos                   # Check for spelling errors (see typos.toml)

# Documentation
cargo doc --workspace --open    # Build and open documentation

# Build profiles
cargo build --profile profiling    # Profiling build (optimized + debug symbols)
cargo build --profile bench        # Benchmark build (maximum optimization)
```

## Key Components

### aleator

- Main user-facing crate that re-exports key functionality
- Provides unified API for probabilistic programming

### aleator-distributions

- All probability distributions with factory functions
- Distribution trait and implementations

### aleator-math

- Linear algebra operations (ParameterVector, matrices)
- Mathematical utilities for inference algorithms

### aleator-model

- Model trait definition
- Program execution interface for inference

### aleator-address

- Internal addressing system for deterministic execution tracking
- `Address::encode(SiteType, type_id, index)` for compact representation
- PRIVATE: Users never interact with addresses directly

### aleator-tracy

- Tracy profiler integration for performance analysis

### aleator-macros

- Procedural macros for named sample/observe sites
- `#[model]` macro for automatic site naming
- Simplifies model definition with compile-time address generation

### aleator-autodiff

- **JIT-compiled automatic differentiation** via Cranelift
- **Batch operations** (Sum, Product) for handling 1000+ parameters
- **Tree balancing** to prevent stack overflow
- **Forward and reverse mode** gradient computation
- Enables NUTS sampler with efficient gradient computation

### aleator-mcmc

- **Metropolis-Hastings MCMC** with adaptive step size and parallel chains
- **MCMCContext trait**: Models implement sample/observe methods without addresses
- **Convergence diagnostics**: R̂, ESS, MCSE via aleator-diagnostics integration
- **CompactDistribution**: Internal representation for efficient trace storage
- **Jacobian adjustments**: Correctly handles constrained parameters (Beta, Gamma)
- **Random scan mode**: Default sampler for discrete and continuous parameters
- **Adaptive mode**: Optional multivariate normal proposals with covariance adaptation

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

### Type Annotations Best Practices

- Use modern Python 3.13+ type syntax: `list[str]`, `dict[str, int]`, `str | int | None`
- Provide comprehensive `.pyi` stub files with `py.typed` marker
- Use Google-style docstrings with Args, Returns, and Raises sections
- Leverage `TypedDict` for structured data and `type` statements for aliases

## Gotchas

1. **Crate Structure**: aleator-core was split into aleator-address, aleator-distributions, aleator-math, aleator-model, and aleator-tracy
2. **Context Types**: Thread-safe `Context` from aleator-model used throughout
3. **Address System**: aleator-address is PRIVATE - users never interact with addresses directly
4. **Distribution Storage**: Traces store type names and parameters as strings (limitation for serialization)
5. **Python Bindings**: Full MCMC inference pipeline available, including diagnostics and parallel chains
6. **PyO3 Signal Handling**: Use `py.check_signals()?` in long-running operations for proper Ctrl-C handling
7. **PyO3 Extension Module Configuration**: The `extension-module` feature is NOT default to allow `cargo test` to work. See `aleator-py/docs/DEVELOPMENT_GUIDE.md` for the full explanation of this critical configuration choice.
8. **Scalar-First Design**: All operations use f64 directly - custom autodiff via aleator-autodiff crate
9. **Callback-Based Architecture**: Python bindings use callback functions instead of passing context objects between Python and Rust to solve fundamental PyO3 ownership issues while maintaining zero-copy performance

## Testing Inference Algorithms

When implementing new inference algorithms:

1. Use the existing trace replay infrastructure
2. Test with both simple and hierarchical models
3. Verify log probability calculations
4. Use property-based testing for correctness

## Important Development Environment Notes

### Logging and Debugging

- **Never add print statements**. Always use tracing for logs. You'll need to use a tracing subscriber to see the logs.
- Use environment variables to control logging: `RUST_LOG=aleator=debug`, `RUST_LOG=aleator_autodiff=trace`
- For debugging specific components: `RUST_LOG=aleator_autodiff::jit::ir_compiler::reverse_mode=debug`

### Python Bindings Critical Configuration

- **`extension-module` feature**: NOT enabled by default in Cargo.toml to allow `cargo test` to work
- **maturin automatically enables** `extension-module` when building wheels via `pyproject.toml` configuration
- **Never use `--all-features`** when running Rust tests - it will cause linker errors
- **Use `uv run maturin develop`** for development builds of Python bindings

### Profiling Environment Requirements  

- **First-time setup**: Run `./profiling/scripts/setup_profiling.sh` to optimize sampling rates
- **Tracy profiling**: Requires separate Tracy GUI download for visualization
- **Performance measurement**: Use `profiling` profile for optimized builds with debug symbols
- **Flamegraph analysis**: Results saved in `profiling_results/` as SVG files

# important-instruction-reminders
Do what has been asked; nothing more, nothing less.
NEVER create files unless they're absolutely necessary for achieving your goal.
ALWAYS prefer editing an existing file to creating a new one.
NEVER proactively create documentation files (*.md) or README files. Only create documentation files if explicitly requested by the User.
