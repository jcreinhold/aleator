# Contributing to Aleator

Thank you for your interest in contributing to Aleator! This section contains documentation for developers.

## Available Resources

### [Testing Conventions](testing-conventions.md)
Our testing philosophy and conventions:
- Unit vs integration tests
- Test file naming patterns
- Property-based testing
- Benchmark organization

## Development Setup

### Prerequisites

- Rust 1.70 or later
- Python 3.13 (for Python bindings)
- `uv` for Python package management

### Building the Project

```bash
# Clone the repository
git clone https://github.com/your-org/aleator
cd aleator

# Build all crates
cargo build --workspace

# Run all tests
cargo test --workspace

# Run with all warnings as errors
cargo clippy --workspace --all-targets --all-features -- -D warnings
```

### Python Bindings Development

```bash
cd aleator-py

# Install development dependencies
uv add --dev maturin pytest mypy ruff

# Development build
uv run maturin develop

# Run Python tests
uv run pytest
```

## Code Style

- Run `cargo fmt` before committing
- Fix all `cargo clippy` warnings
- Follow Rust API guidelines
- Write tests for new functionality

## Workflow

1. **Fork** the repository
2. **Create** a feature branch
3. **Write** tests for your changes
4. **Implement** your feature
5. **Run** tests and linting
6. **Submit** a pull request

## Architecture

Before making significant changes, read:
- [Technical Architecture](../reference/architecture.md)
- [Architecture Guide](../guides/architecture-guide.md)
- [CLAUDE.md](../../CLAUDE.md) for AI assistant context

## Getting Help

- Open an issue for bugs or feature requests
- Start a discussion for design questions
- Check existing issues before creating new ones
