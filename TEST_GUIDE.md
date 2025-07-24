# Test Guide for Aleator

This guide explains how to run different test suites in the aleator codebase.

## Test Categories

### 1. Fast Unit Tests (< 1 second)

These are the default tests that run with `cargo test`. They include:

- Unit tests in source files (`#[cfg(test)]` modules)
- Fast integration tests
- Property-based tests with limited iterations

```bash
# Run all fast tests
cargo test

# Run with specific package
cargo test --package aleator

# Run with features
cargo test --all-features
```

### 2. Slow Integration Tests

These tests are marked with `#[ignore]` because they:

- Run MCMC/HMC with many samples (> 100)
- Test statistical properties requiring convergence
- Perform extensive numerical validation

```bash
# Run ONLY the ignored (slow) tests
cargo test -- --ignored

# Run ALL tests including slow ones
cargo test -- --include-ignored

# Run specific slow test
cargo test test_name -- --ignored
```

### 3. Burn Backend Tests

Tests requiring the burn-backend feature:

```bash
# Run all burn backend tests
cargo test --features burn-backend

# Run slow burn backend tests
cargo test --features burn-backend -- --ignored
```

## Performance Benchmarks

```bash
# Run benchmarks
cargo bench

# Run specific benchmark
cargo bench benchmark_name
```

## Test Naming Convention

- `test_*` - Regular unit/integration tests
- `*_integration.rs` - Integration test files
- `benchmark_*` - Performance benchmarks
- `debug_*.rs` - Debugging tests (often slow, should be ignored)

## Tips for Development

1. **During Development**: Use `cargo test` for quick feedback
2. **Before Committing**: Run `cargo test -- --include-ignored` to ensure all tests pass
3. **CI Pipeline**: Should run both fast and slow tests

## Example Test Attributes

```rust
#[test]
fn fast_test() {
    // Runs by default
}

#[test]
#[ignore = "Slow integration test - requires many MCMC samples"]
fn slow_integration_test() {
    // Only runs with --ignored or --include-ignored
}
```
