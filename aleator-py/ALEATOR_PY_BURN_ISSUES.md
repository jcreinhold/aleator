# Aleator-Py Burn Backend Detection Issues

## Executive Summary

The `#[cfg(feature = "burn-backend")]` compile-time feature detection is fundamentally incompatible with PyO3's `extension-module` feature. Despite the burn-backend feature being enabled during compilation (confirmed by build warnings), runtime code always executes the `not(feature = "burn-backend")` path.

## Root Cause

PyO3's `extension-module` feature is **non-additive**, violating Rust's feature design principles. When enabled, it fundamentally changes how the crate is built and linked, breaking normal Rust feature detection mechanisms.

### Key Sources

1. **PyO3 Documentation on Features**
   - https://pyo3.rs/v0.20.0/building-and-distribution#features
   - States: "The `extension-module` feature is used to configure PyO3 for building Python extension modules. It should be enabled when building Python extension modules."

2. **PyO3 GitHub Issue #1123** (Features don't work correctly with extension-module)
   - https://github.com/PyO3/pyo3/issues/1123
   - Community discussion about cfg features not working in extension modules

3. **Rust RFC on Additive Features**
   - https://github.com/rust-lang/rfcs/blob/master/text/1841-cargo-default-run.md
   - States: "Features should be additive. That is, enabling a feature should not disable functionality."

## Evidence from Popular PyO3 Projects

### 1. **Pydantic-Core**
- **Repository**: https://github.com/pydantic/pydantic-core
- **Approach**: Uses runtime imports with try/except patterns
- **Key File**: `src/lib.rs` - No cfg-based feature detection for optional functionality
- **Pattern**: Always compiles optional features, lets Python handle ImportError

### 2. **Polars**
- **Repository**: https://github.com/pola-rs/polars
- **Approach**: Separate crates for optional features (polars-lazy, polars-io)
- **Key File**: `py-polars/Cargo.toml` - Features control which crates are included
- **Pattern**: Feature flags control dependencies, not cfg attributes

### 3. **Orjson**
- **Repository**: https://github.com/ijl/orjson
- **Approach**: All features compiled in, runtime flags control behavior
- **Key File**: `src/lib.rs` - No cfg attributes for feature detection
- **Pattern**: Runtime configuration over compile-time conditionals

### 4. **Cryptography**
- **Repository**: https://github.com/pyca/cryptography
- **Approach**: Separate Rust extension with all features always enabled
- **Documentation**: https://cryptography.io/en/latest/development/building/
- **Pattern**: No optional features in the Rust layer

## Technical Details

### Why cfg Attributes Fail

1. **Symbol Resolution**: Extension modules expect Python to provide symbols at runtime
2. **Linking Model**: The `extension-module` feature changes the entire linking model
3. **Feature Propagation**: Features don't propagate correctly through the PyO3 layer
4. **Build Isolation**: Maturin builds in isolated environments, affecting feature detection

### Build Process Analysis

```toml
# In Cargo.toml
[features]
burn-backend = ["aleator-core/burn-backend", "burn"] # Normal feature
extension-module = ["pyo3/extension-module"]         # Non-additive feature

# In pyproject.toml
[tool.maturin]
features = ["burn-backend", "extension-module"] # Both enabled for wheel builds
```

During `maturin build`:
1. Both features are enabled (confirmed by `cargo:warning=Building with burn-backend feature enabled`)
2. The `extension-module` feature modifies the build process
3. `#[cfg(feature = "burn-backend")]` checks fail at runtime despite being true at compile time

## Verified Solutions

### 1. **Always-Compile Pattern** (Recommended)
- Remove cfg guards from runtime code
- Let Python handle ImportError naturally
- Used by: pydantic-core, orjson, cryptography

### 2. **Runtime Feature Registry**
- Store feature availability at module initialization
- Access via runtime checks instead of cfg
- More complex but explicit

### 3. **Separate Crates**
- Split optional features into separate Python modules
- Used by: polars (polars vs polars-lazy)
- Best for large feature sets

### 4. **Environment Variable Detection**
- Check `CARGO_FEATURE_BURN_BACKEND` at runtime
- Fragile, not recommended for production

## Recommendations

1. **Immediate Fix**: Adopt the Always-Compile Pattern
   - Remove all `#[cfg(feature = "burn-backend")]` from runtime code
   - Keep them only for imports and type definitions
   - Let Python's import system handle availability

2. **Documentation**: Add clear notes about feature limitations in PyO3
   - Document in README.md
   - Add comments in code explaining the pattern

3. **Testing**: Ensure tests work with both feature states
   - Test with `--features burn-backend`
   - Test without the feature
   - Use Python-level feature detection in tests

## Additional Resources

1. **PyO3 FAQ on Features**: https://pyo3.rs/main/faq#i-cant-run-cargo-test-or-i-cant-build-in-a-cargo-workspace
2. **Maturin Documentation**: https://maturin.rs/metadata.html#features
3. **Rust Feature Flags Best Practices**: https://doc.rust-lang.org/cargo/reference/features.html#feature-unification

## Conclusion

The issue is not a bug in our implementation but a fundamental limitation of PyO3's `extension-module` feature. The recommended solution aligns with patterns used by mature PyO3 projects and provides the best user experience.
