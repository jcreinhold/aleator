# aleator-macros Test Suite

Following the project's testing conventions from `docs/contributing/testing-conventions.md`, tests are organized by category with clear naming patterns.

## Test Files

### `transform_basic_integration.rs`

Core transformation functionality:

- Single parameter name extraction
- Multiple parameter handling
- Observation transformation

### `transform_underscore_handling.rs`

Underscore naming patterns:

- Underscore-prefixed names (`_theta`) are captured
- Single underscore (`_`) is not transformed
- Warning suppression while maintaining accessibility

### `transform_attribute_preservation.rs`

User attribute handling:

- `#[allow(unused_variables)]` preservation
- Multiple attributes on same binding

## Naming Convention

Pattern: `<category>_<specific>_<type>.rs`

- **category**: `transform` (AST transformation)
- **specific**: What aspect is being tested
- **type**: `integration`, `handling`, `preservation`

## Running Tests

```bash
# Run all macro tests
cargo test -p aleator-macros

# Run specific test file
cargo test -p aleator-macros transform_basic

# Run with output
cargo test -p aleator-macros -- --nocapture
```

## Coverage

The test suite covers:

- ✓ Basic `sample()` → `sample_named()` transformation
- ✓ Basic `observe()` → `observe_named()` transformation
- ✓ Multiple parameters in same function
- ✓ Underscore-prefixed names (`_theta`)
- ✓ Single underscore exclusion (`_`)
- ✓ Attribute preservation through transformation
- ✓ Try operator handling (`?`)

## Design Principles

1. **Focused tests**: Each test verifies one specific behavior
2. **Mock types**: Use minimal mock implementations to avoid dependencies
3. **Clear assertions**: Verify the actual transformation occurred
4. **No redundancy**: Consolidated from 5 files to 3 with no loss of coverage
