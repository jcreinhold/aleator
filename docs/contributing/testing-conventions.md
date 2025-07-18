# Testing and Example Conventions

## Test File Naming Convention

All test files follow a consistent naming pattern to make their purpose immediately clear:

### Pattern: `<category>_<specific>_<type>.rs`

Where:

- **category**: Major feature area (e.g., distributions, inference, program, model, derive)
- **specific**: Specific aspect being tested
- **type**: Test type (integration, safety, proptest, etc.)

### Examples:

#### aleator/tests/

- `inference_api_integration.rs` - Integration tests for the inference API
- `program_execution_integration.rs` - Integration tests for program execution
- `documentation_examples_tests.rs` - Tests for examples in documentation

#### aleator-core/tests/

- `distributions_discrete_safety.rs` - Safety tests for discrete distributions
- `model_builder_integration.rs` - Integration tests for model builder
- `model_inference_safety.rs` - Safety tests for model inference
- `model_macro_proptest.rs` - Property-based tests for model macros

#### aleator-derive/tests/

- `derive_basic_tests.rs` - Basic functionality tests for derive macros
- `derive_expansion_tests.rs` - Tests for macro expansion behavior
- `derive_model_integration.rs` - Integration tests for model derivation

## Example File Naming Convention

Examples follow a tutorial-based approach with progressive complexity:

### Pattern: `tutorial_<number>_<topic>.rs`

Where:

- **number**: Two-digit number indicating order (01, 02, 03...)
- **topic**: Clear description of what the tutorial covers

### Current Examples:

1. `tutorial_01_weather_prediction.rs` - Introduction to sampling and basic probabilistic programs
2. `tutorial_02_coin_flipping.rs` - Working with discrete distributions and analyzing randomness
3. `tutorial_03_uncertainty_modeling.rs` - Modeling measurement uncertainty with continuous distributions

### Example Progression:

- Tutorial 01: Basic concepts, simple sampling
- Tutorial 02: Discrete distributions, statistical analysis
- Tutorial 03: Continuous distributions, uncertainty propagation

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

## Adding New Tests

When adding a new test file:

1. Choose the appropriate category
2. Be specific about what aspect is being tested
3. Use the correct test type suffix
4. Place in the correct crate's `tests/` directory

When adding a new example:

1. Assign the next sequential number
2. Choose a descriptive topic name
3. Ensure it builds on previous tutorials
4. Include comprehensive documentation
