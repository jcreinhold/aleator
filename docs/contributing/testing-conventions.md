# Testing and Example Conventions

## Test File Naming Convention

All test files follow a consistent naming pattern to make their purpose immediately clear:

### Pattern: `<category>_<specific>_<type>.rs`

Where:

- **category**: Major feature area (e.g., distributions, inference, program, model, derive)
- **specific**: Specific aspect being tested
- **type**: Test type (integration, safety, proptest, etc.)

## Test Organization Principles

### Unit Tests

- Located in source files (e.g., `src/distributions/mod.rs`)
- Test internal implementation details
- Use `#[cfg(test)] mod tests { ... }`

### Integration Tests

- Located in `tests/` directories
- Test public APIs and feature interactions
- Each file tests a cohesive set of functionality

### Property-Based Tests

- Use `proptest` for randomized testing
- File names end with `_proptest.rs`
- Test mathematical properties and invariants

### Safety Tests

- File names end with `_safety.rs`
- Focus on edge cases and error conditions
- Ensure robust handling of extreme inputs

## Example Structure

Each example should:

1. Start with a clear docstring explaining what it demonstrates
2. Build progressively from simple to complex concepts
3. Include expected output in documentation
4. Be self-contained and runnable
5. Demonstrate best practices for using the library

## Running Tests and Examples

```bash
# Run all tests
cargo test --workspace

# Run specific test category
cargo test --package aleator inference

# Run examples
cargo run --example tutorial_01_weather_prediction

# Run with documentation tests
cargo test --workspace --doc
```

## Mathematical Correctness Testing

### Statistical Tests

For probability distributions, implement:

1. **Moment Tests**: Verify sample mean, variance match theoretical values
   - Use at least 10,000 samples
   - Tolerances: 2% for mean, 10% for variance
   - Test file suffix: `_statistical_tests.rs`

2. **Kolmogorov-Smirnov Tests**: Verify sample distribution matches theory
   - Use critical values for appropriate sample size
   - Test continuous distributions only
   - Include in `distributions_statistical_tests.rs`

3. **Property-Based Tests**: Verify mathematical invariants
   - Normal: symmetric around mean, max density at mean
   - Uniform: constant density in support
   - Beta: symmetric when α = β
   - File suffix: `_proptest.rs`

### MCMC Correctness Tests

1. **Convergence Tests**: Verify chain convergence
   - R̂ (R-hat) < 1.1 for well-converged chains
   - ESS > 400 for adequate samples
   - Test on models with known posteriors

2. **Detailed Balance Tests**: Verify Markov chain properties
   - Build empirical transition matrix
   - Check π(i)P(i→j) ≈ π(j)P(j→i)
   - Use long runs (100k+ samples)

3. **Mixing Tests**: Verify chain exploration
   - Autocorrelation should decay exponentially
   - Test multimodal distributions
   - Verify all modes discovered

### Numerical Stability Tests

1. **Edge Case Tests**: Test extreme parameters
   - Very small variances (1e-10)
   - Parameters near boundaries
   - Large values (1000+)

2. **Transform Tests**: Verify Jacobian correctness
   - Compare analytical vs numerical derivatives
   - Test at multiple points in domain
   - Tolerance: 1e-6 relative error

## Adding New Tests

When adding a new test file:

1. Choose the appropriate category
2. Be specific about what aspect is being tested
3. Use the correct test type suffix
4. Place in the correct crate's `tests/` directory
5. For mathematical tests, include:
   - Clear documentation of mathematical property tested
   - Reference to theoretical values/formulas
   - Appropriate statistical tolerances

When adding a new example:

1. Assign the next sequential number
2. Choose a descriptive topic name
3. Ensure it builds on previous tutorials
4. Include comprehensive documentation
5. Show expected output with tolerances for randomness
