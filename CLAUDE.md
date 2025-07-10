# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Aleator is a probabilistic programming language (PPL) crate inspired by Pyro, implemented in Rust. It provides a framework for defining probabilistic programs, sampling from distributions, and performing inference.

## Development Commands

### Building and Testing

- `cargo test` - Run all tests including doctests
- `cargo bench` - Run performance benchmarks with Criterion
- `cargo fmt` - Format code according to project style (120 char line width)
- `cargo clippy` - Run comprehensive linting (project has extensive Clippy configuration)

### Single Test Execution

- `cargo test test_name` - Run specific test
- `cargo test --doc` - Run documentation tests only
- `cargo test --lib` - Run library tests only

## Architecture Overview

### Core Module Structure

1. **`distributions/`** - Probability distributions implementing the `Distribution` trait
   - Continuous distributions (Normal, Uniform) in `continuous.rs`
   - Discrete distributions (Bernoulli, Categorical) in `discrete.rs`

2. **`program/`** - Core probabilistic program abstractions
   - `Address` system for hierarchical site naming (e.g., "model/obs/0")
   - `Executor` manages program execution and trace recording
   - `Program` trait for executable probabilistic models

3. **`trace/`** - Execution trace management and replay
   - `Trace` stores sample sites with values and log probabilities
   - `SampleSite` represents individual sampling operations
   - `TraceReplay` enables inference algorithms through trace modification

4. **`inference/`** - Probabilistic inference algorithms
   - `Inference` trait for extensible inference methods
   - `ForwardSampler` for basic sampling
   - Statistics tracking with `InferenceStats`

### Key Design Patterns

- **Trait-based extensibility**: Easy to add new distributions and inference algorithms
- **Hierarchical addressing**: Supports nested probabilistic models with structured naming
- **Trace-based execution**: Enables sophisticated inference through program replay
- **Error handling**: Comprehensive error types using `thiserror`

### Code Quality Standards

- Rust Edition 2024
- Extensive Clippy configuration enforcing performance, correctness, and style
- 120-character line width
- Comprehensive documentation with examples
- Cross-platform CI testing on stable/beta/nightly Rust

## Key Implementation Notes

- All distributions must implement `sample()` and `log_prob()` methods
- Sample sites are identified by hierarchical addresses (e.g., "obs/plate/0")
- Traces are serializable via serde for persistence and debugging
- The `Executor` manages program state and automatically records sample sites
- Inference algorithms work by replaying traces with modified values

## Testing Approach

- Unit tests for each module with comprehensive coverage
- Documentation tests in all public APIs
- Floating-point comparisons use `approx` crate for numerical stability
- Benchmarks measure performance of core sampling and inference operations
