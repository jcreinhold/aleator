# Aleator-Py Development Guide

This guide explains the callback-based architecture, PyO3 configuration, and common development tasks for the aleator-py crate.

## Architecture Overview

### Callback Function Design

The aleator-py bindings use callback functions instead of passing context objects between Python and Rust. This design solves fundamental PyO3 ownership issues while maintaining zero-copy performance.

#### Why Callbacks?

1. **PyO3 Ownership Issues**: Context objects cannot satisfy Send+Sync requirements
2. **Zero-Copy Performance**: Functions close over raw pointers, avoiding data copying
3. **Lifetime Safety**: Rust guarantees context validity during callback execution
4. **Clean Separation**: Rust owns contexts, Python uses functions

#### Implementation Pattern

```rust
// In Rust: Create callback functions
let sample_fn = create_sample_function(py, std::ptr::from_mut(ctx))?;
let observe_fn = create_observe_function(py, std::ptr::from_mut(ctx))?;

// Call Python model with functions
let result = program.call1(py, (sample_fn, observe_fn))?;
```

```python
# In Python: Models receive callback functions
def model(sample, observe):
    mu = sample("mu", aleator.normal(0, 10))
    observe("y", aleator.normal(mu, 1), data)
    return mu
```

### Module Structure

All samplers (MCMC, SMC) follow the same module structure:

```
sampler/
├── algorithm.rs / sampler.rs  # Main implementation
├── config.rs                  # Configuration types
├── functions.rs               # Callback function wrappers
├── result.rs                  # Result types
└── mod.rs                     # Module exports
```

Note: No `context.rs` files - contexts stay in Rust, only functions are exposed.

### NUTS Unified Interface

NUTS now uses the same callback interface as MCMC, with internal recording for gradient computation:

```python
# NUTS uses same callback interface as MCMC
def model(sample, observe):
    mu = sample("mu", aleator.normal(0, 10))
    sigma = sample("sigma", aleator.gamma(2, 2))
    observe("y", aleator.normal(mu, sigma), data)
    return mu

# NUTS internally records operations for gradients
result = aleator.nuts(
    model,
    samples=1000,
    warmup=500,
    seed=42
)
```

**Internal Implementation**: NUTS creates special recording callbacks that capture the computational graph during the first model execution, then JIT-compiles for efficient gradient computation.

## PyO3 Configuration

### The Problem

PyO3 presents a fundamental conflict:

1. **Building Python extensions**: Requires `extension-module` feature
2. **Running Rust tests**: Cannot use `extension-module` (causes linker errors)

### The Solution

Our configuration uses a three-part approach:

1. **Make `extension-module` optional** (not a default feature)
2. **Use `auto-initialize`** to embed Python for tests
3. **Configure maturin** to enable `extension-module` for builds

### Key Configuration Files

#### Cargo.toml

```toml
[lib]
crate-type = ["cdylib", "rlib"]  # cdylib for Python, rlib for tests
name = "aleator_py"

[dependencies]
pyo3 = { version = "0.25", features = ["abi3-py313", "auto-initialize"] }

[features]
default = ["std"]                             # NOT extension-module!
extension-module = ["pyo3/extension-module"]  # Only for builds
```

#### pyproject.toml

```toml
[tool.maturin]
features = ["extension-module"]  # Maturin enables this for builds
```

## Development Workflow

### Setting Up

```bash
# Install development dependencies
uv sync

# Build the extension
uv run maturin develop

# Run Python tests
uv run pytest tests/
```

### Writing Callback Functions

When implementing new callback functions:

1. **Create Wrapper Struct**:

```rust
#[pyclass(name = "SampleFunction")]
pub struct PySampleFunction {
    ctx: *mut RustContext,  // Raw pointer to context
}
```

2. **Implement Call Method**:

```rust
#[pymethods]
impl PySampleFunction {
    fn __call__(&self, name: &str, dist: &Bound<'_, PyAny>) -> PyResult<f64> {
        // SAFETY: Context valid for callback duration
        let ctx = unsafe { &mut *self.ctx };
        sample_from_distribution(ctx, name, dist)
    }
}
```

3. **Create Factory Function**:

```rust
pub fn create_sample_function(
    py: Python<'_>,
    ctx: *mut RustContext
) -> PyResult<Py<PySampleFunction>> {
    Py::new(py, PySampleFunction { ctx })
}
```

### Safety Invariants

When working with callbacks, maintain these invariants:

1. **Lifetime**: Context pointer only valid during callback
2. **No Storage**: Never store context pointers beyond callback scope
3. **Independent Objects**: Python objects created are independent of context

### Testing Patterns

#### Testing Callback Models

```python
def test_callback_model():
    def model(sample, observe):
        mu = sample("mu", aleator.normal(0, 10))
        observe("y", aleator.normal(mu, 1), 2.5)
        return mu

    sampler = aleator.MetropolisHastings(0.1)
    config = aleator.MCMCConfig(chains=1, samples=100)
    result = sampler.sample(model, config)

    assert len(result.samples) == 100
```

#### Testing NUTS Models

```python
def test_nuts_model():
    def model(sample, observe):  # Uses unified callback interface
        mu = sample("mu", aleator.normal(0, 10))
        observe("y", aleator.normal(mu, 1), 2.5)
        return mu

    # NUTS internally handles recording
    results = aleator.nuts(
        model,
        samples=10,
        warmup=10,
        seed=42
    )
    assert len(results.samples) == 10
```

### Common Tasks

#### Running Tests

```bash
# Run Rust tests (without extension-module)
cargo test

# Run Python tests
uv run pytest tests/

# Run specific test category
uv run pytest tests/unit/
uv run pytest tests/integration/
```

#### Building for Distribution

```bash
# Development build
uv run maturin develop

# Release build
uv run maturin develop --release

# Build wheel
uv run maturin build --release
```

#### Type Checking

```bash
# Check Python type hints
uv run mypy python/

# Format Python code
uv run ruff format .

# Lint Python code
uv run ruff check --fix
```

## Adding New Features

### Adding a New Sampler

1. **Create Module Structure**:

```
src/new_sampler/
├── algorithm.rs    # Main algorithm
├── config.rs       # Configuration
├── functions.rs    # Callback functions
├── result.rs       # Result types
└── mod.rs          # Module exports
```

2. **Implement Callback Functions**:

```rust
// In functions.rs
pub struct PySampleFunction { ctx: *mut Context }
pub struct PyObserveFunction { ctx: *mut Context }

// Factory functions
pub fn create_sample_function(...) -> PyResult<...>
pub fn create_observe_function(...) -> PyResult<...>
```

3. **Use Callbacks in Algorithm**:

```rust
// In algorithm.rs
let sample_fn = create_sample_function(py, ctx_ptr)?;
let observe_fn = create_observe_function(py, ctx_ptr)?;
let result = program.call1(py, (sample_fn, observe_fn))?;
```

### Adding New Distribution

1. **Implement in Rust** (aleator-core)
2. **Add Python Wrapper**:

```rust
#[pyclass(name = "NewDist")]
pub struct PyNewDist {
    inner: aleator::NewDist,
}

#[pymethods]
impl PyNewDist {
    #[new]
    fn new(param: f64) -> PyResult<Self> { ... }

    fn sample(&self, seed: Option<u64>) -> f64 { ... }
    fn log_prob(&self, value: f64) -> f64 { ... }
}
```

3. **Add Factory Function**:

```rust
#[pyfunction]
#[pyo3(signature = (param))]
pub fn new_dist(param: f64) -> PyResult<PyNewDist> {
    PyNewDist::new(param)
}
```

## Debugging

### Common Issues

#### "The Python interpreter is not initialized"

- Ensure `auto-initialize` is in PyO3 features
- Check PyO3 version supports your Python version

#### Linker errors with Python symbols

- `extension-module` is enabled during tests (it shouldn't be)
- Check default features don't include `extension-module`
- Don't use `--all-features` when testing

#### Callback function not working

- Verify pointer safety invariants
- Check lifetime guarantees
- Ensure no pointer storage beyond callback

#### Type hints not recognized

- Update `.pyi` stub files
- Run `uv run mypy python/` to verify

### Performance Profiling

```bash
# Profile MCMC sampling
cargo build --release
python -m cProfile -o profile.prof examples/benchmark.py
python -m pstats profile.prof

# Check callback overhead
cargo bench --bench callback_overhead
```

## Migration Guide

### From Context-Passing to Callbacks

#### Old Pattern (No Longer Works)

```python
def model(ctx):
    mu = ctx.sample("mu", aleator.normal(0, 10))
    ctx.observe("y", aleator.normal(mu, 1), data)
```

#### Unified Pattern (All Algorithms)

```python
# MCMC and NUTS use the same interface
def model(sample, observe):
    mu = sample("mu", aleator.normal(0, 10))
    observe("y", aleator.normal(mu, 1), data)
    return mu  # Return single value

# SMC has additional parameters
def smc_model(sample, observe, observation, prev_state, index):
    if prev_state is None:
        state = sample("x_0", aleator.normal(0, 1))
    else:
        state = sample(f"x_{index}", aleator.normal(prev_state, 0.1))
    observe(f"y_{index}", aleator.normal(state, 0.5), observation)
    return state
```

### Key Changes

1. **Unified Interface**: All algorithms use `(sample, observe)` callbacks
2. **No Context Objects**: Functions are passed, not objects  
3. **Transparent NUTS**: Recording happens internally for gradients
4. **SMC Extension**: Additional parameters `(sample, observe, obs, prev, idx)`
5. **Explicit Parameters**: All functions use explicit keyword arguments

## Best Practices

### Code Style

- Use `&str` parameters, not `String` (PyO3 can extract directly)
- Prefer `Result` types with clear error messages
- Follow Rust naming conventions (snake_case)
- Use `#[pyclass(name = "PythonName")]` for Python API

### Documentation

- Document safety invariants for raw pointers
- Explain callback lifetime guarantees
- Provide Python usage examples
- Update `.pyi` stubs for all public APIs

### Testing

- Test callback functions with various model patterns
- Verify error handling in callbacks
- Check memory safety with valgrind/ASAN
- Benchmark callback overhead

## References

- [PyO3 Documentation](https://pyo3.rs/)
- [Maturin Documentation](https://www.maturin.rs/)
- [Aleator Core Documentation](../../aleator/README.md)
- [Architecture Decisions](ARCHITECTURE_DECISIONS.md)
