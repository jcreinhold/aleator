# CLAUDE.md

This file guides Claude Code when working with this repository.

## Project Overview

Aleator is a probabilistic programming language (PPL) crate inspired by Pyro, implemented in Rust. It provides a framework for defining probabilistic programs, sampling from distributions, and performing inference.

### Workspace Structure

```
aleator/
├── benchmarks/       # Benchmark suite
├── profiling/        # Performance profiling tools
└── crates/
    ├── aleator/                # Main user-facing crate
    ├── aleator-address/        # Address system for sample sites (PRIVATE)
    ├── aleator-autodiff/       # JIT-compiled automatic differentiation
    ├── aleator-derive/         # Procedural macros
    ├── aleator-diagnostics/    # Chain diagnostics (R̂, ESS)
    ├── aleator-distributions/  # Distribution implementations
    ├── aleator-forward/        # Forward sampling
    ├── aleator-macros/         # Model macros
    ├── aleator-math/           # Mathematical functions
    ├── aleator-mcmc/           # Metropolis-Hastings MCMC
    ├── aleator-model/          # Core traits and structs
    ├── aleator-nuts/           # No-U-Turn Sampler (NUTS)
    ├── aleator-py/             # Python bindings via PyO3
    ├── aleator-ram/            # Robust Adaptive MCMC
    ├── aleator-smc/            # Sequential Monte Carlo
    └── aleator-tracy/          # Tracing instrumentation
```

## Communication Style

- Use plain language. Avoid: paradigm, revolutionary, leader, innovator, mathematical precision, breakthrough, flagship, novel, enhanced, sophisticated, advanced
- No em-dashes or rhetorical effects
- No unverified performance claims with percentages
- Stay accurate and realistic
- When uncertain, use ⚠️ and explain why. Suggest next steps
- Never claim to "know the solution" until told there is one
- Use correct terminology
- Use simple punctuation and short sentences

## Capability Limits

- Flag (🔬) any request you cannot verify
- Never implement unverified features or measurements
- State limitations before proceeding when uncertain

## Design Principles

### Code Architecture

- Build simple components that handle one concern
- Choose composition over inheritance
- Use immutable data when possible
- Separate data, functions, and namespaces clearly
- Create deep modules: simple interfaces hiding complex functionality
- Make common operations simple and clear
- Avoid shallow modules with complex interfaces for minimal functionality
- Use clear, consistent names that show intent
- Hide implementation details behind clean interfaces

### Key Design Philosophy

1. **Simple Made Easy**: Following Rich Hickey's philosophy, maintain simple abstractions that do one thing well
2. **Scalar-First Design**: Direct f64 operations throughout - no backends, no tensors, just fast floating-point math
3. **Type Safety**: Mathematical constraints enforced at compile time
4. **Minimal API Surface**: Factory functions provide the primary interface

## Implementation Rules

- Write lightweight, clean, modular code
- Use synchronous operations for stability
- Include benchmarking that tests real modules during development
- Output benchmark data to JSON format
- Fix proven bottlenecks only, avoid early optimization
- Handle errors robustly without over-engineering
- Choose tools based on performance needs, not trends
- Follow existing configurations and naming
- Reuse existing functions
- Write self-explanatory code without inline comments
- Follow KISS and DRY principles
- Split files over 150 lines into focused modules
- Make surgical, targeted changes
- Every line of code must provide measurable value

## Code Quality Standards

### Always Fix

- Document error conditions and panics
- Avoid wildcard imports
- Use safe numeric conversions (`f64::from(i)` not `i as f64`)

### Safe to Ignore (With Justification)

- Verified safe arithmetic with `#[allow(clippy::arithmetic_side_effects)]`
- Bounds-checked indexing with `#[allow(clippy::indexing_slicing)]`
- Controlled panics in tests with proper comments

### Recommended Upgrades

- Use `?` operator over `match` for error handling
- Use modern format strings: `println!("Value: {value}")`
- Use `Self` in implementations instead of type names

## Testing Organization

### File Naming: `<category>_<specific>_<type>.rs`

- **category**: Feature area (distributions, inference, program, model)
- **specific**: What you're testing
- **type**: Test type (integration, safety, proptest)

### Test Types

- **Unit tests**: In source files with `#[cfg(test)]`, test internal details
- **Integration tests**: In `tests/` directories, test public APIs and related functionality
- **Property tests**: End with `_proptest.rs`, test mathematical properties
- **Safety tests**: End with `_safety.rs`, test edge cases and error conditions

### Mathematical Correctness Tests

#### Statistical Tests

- **Moment tests**: Check sample mean and variance match theory (10,000+ samples, 2% mean tolerance, 10% variance tolerance)
- **Kolmogorov-Smirnov tests**: Verify sample distribution matches theory
- **Property tests**: Verify mathematical rules

#### MCMC Tests

- **Convergence**: R̂ < 1.1, ESS > 400
- **Detailed balance**: Check π(i)P(i→j) ≈ π(j)P(j→i) with 100k+ samples
- **Mixing**: Test autocorrelation decay and multimodal exploration

#### Numerical Stability Tests

- **Edge cases**: Test extreme parameters (small variances 1e-10, large values 1000+)
- **Transform tests**: Verify Jacobian correctness with 1e-6 relative error tolerance

## Documentation Standards

Write documentation that explains design choices, not implementation details:

- Explain why you chose this approach over alternatives
- State what design constraints influenced this implementation
- Describe what trade-offs you made and why
- Write as project owner in first person
- Show observed behavior, not abstractions
- Use concrete, specific language about actual design decisions
- Cut unnecessary words
- Use active voice: "I chose X because Y"
- Avoid technical jargon when simpler terms work

## Development Commands

### Rust Development

```bash
# Run all tests
cargo test --workspace

# Run clippy and fix warnings
cargo clippy --workspace --all-targets --features "std"

# Format code
cargo fmt

# Run benchmarks
cargo bench --package aleator-benchmarks

# Run specific test categories
cargo test --package aleator inference
cargo test --package aleator-distributions distributions

# Run tests with logging
RUST_LOG=aleator=debug cargo test --package aleator-mcmc test_name -- --nocapture

# Run tests with backtrace
RUST_BACKTRACE=1 cargo test --package aleator test_name -- --nocapture
```

### Python Bindings

```bash
# Development build
uv run maturin develop

# Development workflow
uv run ruff format .           # Format code
uv run ruff check .            # Lint code
uv run mypy aleator_py/        # Type checking
uv run pytest tests/          # Run tests
```

### Profiling

```bash
# Profile specific target
./profiling/scripts/profile.sh hot-path

# Build with Tracy profiling
cargo build --features tracy --release
```

## Key Components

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
- PRIVATE: Users never interact with addresses directly

### aleator-autodiff

- JIT-compiled automatic differentiation via Cranelift
- Batch operations for handling 1000+ parameters
- Tree balancing to prevent stack overflow
- Forward and reverse mode gradient computation

### aleator-mcmc

- Metropolis-Hastings MCMC with adaptive step size and parallel chains
- MCMCContext trait: Models implement sample/observe methods without addresses
- Convergence diagnostics: R̂, ESS, MCSE
- Jacobian adjustments for constrained parameters

### aleator-py

- Python bindings via PyO3 for high-performance probabilistic programming
- Full MCMC implementation with parallel chains and R̂ diagnostics
- Python 3.13 ready with stable ABI

## Critical Notes

### Rust Best Practices

1. Use iterator chains, pattern matching, and type inference
2. Use `thiserror` for structured errors, `?` operator for propagation
3. Zero-cost abstractions, inline small functions
4. Avoid code that causes panic like `expect()` and `unwrap()` outside of tests. In tests, prefer `expect()` with descriptive messages over `unwrap()`
5. Use owned types (`String`, `Vec<T>`) when performance cost is negligible

### Python Bindings Best Practices

1. Use `abi3-py313` feature for stable ABI
2. Use built-in generic types (`list[str]`, `dict[str, int]`)
3. Use Google-style docstrings with Args, Returns, and Raises sections
4. Use `PyResult<T>` consistently
5. Use `GILProtected` for thread-safe global state

### Development Environment

#### Logging and Debugging

- Never add print statements. Always use tracing for logs
- Use environment variables: `RUST_LOG=aleator=debug`
- For debugging specific components: `RUST_LOG=aleator_autodiff::jit::ir_compiler::reverse_mode=debug`

#### Python Bindings Configuration

- `extension-module` feature: NOT enabled by default to allow `cargo test` to work
- maturin automatically enables `extension-module` when building wheels
- Never use `--all-features` when running Rust tests
- Use `uv run maturin develop` for development builds

#### Profiling Requirements

- First-time setup: Run `./profiling/scripts/setup_profiling.sh`
- Tracy profiling requires separate Tracy GUI download
- Use `profiling` profile for optimized builds with debug symbols
- Results saved in `profiling_results/` as SVG files

## Important Gotchas

1. **Crate Structure**: aleator-core was split into multiple focused crates
2. **Address System**: aleator-address is PRIVATE - users never interact with addresses directly
3. **Distribution Storage**: Traces store type names and parameters as strings
4. **PyO3 Signal Handling**: Use `py.check_signals()?` in long-running operations
5. **Scalar-First Design**: All operations use f64 directly - custom autodiff via aleator-autodiff
6. **Callback-Based Architecture**: Python bindings use callback functions to solve PyO3 ownership issues

## Lean 4 Proofs

### Working in proofs/ Directory

```bash
# Build all proofs
lake build              # Build project
lake exe cache get      # Get mathlib cache (fast)

# Check specific proof
lake env lean Proofs/CoherenceTheorem.lean
```

### Project Structure

```
proofs/
├── lakefile.toml              # Configured for mathlib
├── Proofs.lean                # Main entry point
└── Proofs/
    ├── Basic.lean             # Basic definitions
    └── CoherenceTheorem.lean  # Mac Lane coherence
```

### Key Commands

- `lake build --wfail`: Strict mode (warnings as errors)
- `lake update && lake exe cache get`: Update mathlib
- Always use `source $HOME/.elan/env` before lake commands

## Required Components (Phase 0)

- Benchmarking suite with regression detection, baseline saving, JSON output, timeline, visual charts
- GitHub workflows for release and regression detection
- Main entry points (main, config, constants)
- Test suite and stress suite
- Documentation generation

## Refactoring Process

- Document component relocation before refactoring
- Request project documentation when refactor details are unclear

## Technical Requirements

- Apply expert knowledge in performance engineering, statistics, and Rust
- Follow idiomatic Rust conventions
- Implement algorithms with verified statistical properties
- Profile and optimize critical paths
- Include tracing for debugging and verification

---

# important-instruction-reminders

Do what has been asked; nothing more, nothing less.
NEVER create files unless absolutely necessary.
ALWAYS prefer editing existing files to creating new ones.
NEVER proactively create documentation files unless explicitly requested.
