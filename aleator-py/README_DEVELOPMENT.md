# Aleator-Py Development Guide

This guide explains the PyO3 configuration and common development tasks for the aleator-py crate.

## PyO3 Configuration Rationale

### The Problem

PyO3 presents a fundamental conflict between two use cases:

1. **Building Python extensions**: Requires `extension-module` feature to create wheels that work across Python installations
2. **Running Rust tests**: Tests that use PyO3 types need Python symbols, which `extension-module` deliberately doesn't link

When `extension-module` is enabled, PyO3:

- Doesn't link to libpython (for manylinux compliance)
- Expects Python to provide symbols at runtime
- Causes linker errors with undefined symbols like:
  - `_PyFloat_AsDouble`
  - `_PyErr_Clear`
  - `_PyGILState_Ensure`
  - `_Py_InitializeEx`
  - And many more Python C API functions

### The Solution

Our configuration uses a three-part approach:

1. **Make `extension-module` optional** (not a default feature)
2. **Use `auto-initialize`** to embed Python for tests
3. **Configure maturin** to enable `extension-module` for builds

This allows different commands to work correctly:

- `cargo test`: Runs without `extension-module`, tests work
- `maturin develop`: Enables `extension-module`, creates proper Python module
- `maturin build`: Enables `extension-module`, creates distributable wheel

### Key Configuration Details

#### Cargo.toml

```toml
# Both crate types needed:
[lib]
crate-type = ["cdylib", "rlib"] # cdylib for Python, rlib for Rust tests

# PyO3 features:
[dependencies]
pyo3 = { version = "0.25", features = ["abi3-py313", "auto-initialize"] }

# Optional extension-module:
[features]
default = ["std"]                            # NOT extension-module!
extension-module = ["pyo3/extension-module"]
```

#### pyproject.toml

```toml
[tool.maturin]
features = ["extension-module"] # Maturin enables this for builds
```

## Common Development Tasks

### Running Tests

```bash
# Run aleator-py tests (without extension-module)
cargo test

# Run with specific features
cargo test --no-default-features --features "std,burn-backend"

# Run all workspace tests except aleator-py
cargo test --workspace --exclude aleator-py
```

### Building Python Module

```bash
# Development build
maturin develop

# Release build
maturin develop --release

# Build wheel
maturin build --release
```

### Debugging Linker Errors

If you see undefined symbol errors when running tests:

1. Check if `extension-module` is in default features (it shouldn't be)
2. Verify `auto-initialize` is enabled in PyO3 features
3. Don't use `prepare_freethreaded_python()` unless targeting Python 3.13t

### Adding Tests with PyO3

When writing tests that use PyO3 types:

```rust
#[test]
fn test_with_python() {
    // auto-initialize handles Python initialization
    Python::with_gil(|py| {
        let obj = PyFloat::new(py, 42.0);
        // test code here
    });
}
```

## Free-Threaded Python (Experimental)

Python 3.13 introduced experimental free-threaded builds (no GIL). We support both:

- Regular Python 3.13: Use standard `Python::with_gil()`
- Free-threaded Python 3.13t: Would use `prepare_freethreaded_python()`

Currently, we target regular Python. The `abi3-py313` feature provides forward compatibility.

## Troubleshooting

### "The Python interpreter is not initialized"

This error means `auto-initialize` isn't working. Check:

- PyO3 version supports your Python version
- `auto-initialize` is in the PyO3 features

### Linker errors with Python symbols

This means `extension-module` is enabled during tests. Ensure:

- `extension-module` is NOT in default features
- You're not running with `--all-features`

### Tests pass but maturin build fails

This is usually the opposite problem - `extension-module` not enabled. Check:

- `pyproject.toml` has `features = ["extension-module"]`
- You're using a recent maturin version

## References

- [PyO3 FAQ on extension-module](https://pyo3.rs/main/faq#i-cant-run-cargo-test-or-cargo-build-with-extension-module-feature-enabled)
- [PyO3 Building and Distribution Guide](https://pyo3.rs/main/building-and-distribution)
- [Maturin Documentation](https://www.maturin.rs/)
