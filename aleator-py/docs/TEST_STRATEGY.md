# Aleator Python Test Strategy

## Current Issues

1. **Redundant Tests**: Many tests duplicate what's already tested in Rust
2. **API Confusion**: Tests don't consistently use the actual API
3. **Missing Coverage**: No tests for Python-specific concerns (GIL, memory, performance)
4. **Scattered Files**: Similar tests spread across multiple files

## Test Philosophy

Python tests should focus on:

1. **Python-Rust boundary**: Ensure bindings work correctly
2. **Python-specific features**: Type conversions, error messages, memory management
3. **Integration scenarios**: How Python users actually use the library
4. **Performance characteristics**: Python overhead, GIL interactions

## Proposed Test Structure

### 1. `test_bindings_core.py`

Focus: Basic Python-Rust binding functionality

- Backend creation and properties
- Distribution construction patterns (class vs factory)
- Type conversions (float ↔ AutodiffScalar)
- Error handling and Python exceptions
- Memory management (no leaks)

### 2. `test_integration_scenarios.py`

Focus: Real-world usage patterns

- MCMC with burn backend for gradient-based inference
- Hierarchical models with HMC
- Context management patterns
- Model composition

### 3. `test_performance.py` (new)

Focus: Performance characteristics

- Python overhead benchmarks
- GIL release verification
- Parallel sampling performance
- Memory usage patterns

### 4. `test_thread_safety.py` (new)

Focus: Concurrency and thread safety

- Multi-threaded sampling
- Context isolation between threads
- Free-threaded Python 3.13 compatibility

## Tests to Remove/Consolidate

### From `test_distributions.py`:

- **Remove**: Basic distribution property tests (mean, std) - tested in Rust
- **Remove**: Mathematical correctness tests - tested in Rust
- **Keep**: Python-specific type behavior (lazy initialization)
- **Keep**: Backend context manager behavior

### From `test_distributions_burn.py`:

- **Merge**: Into `test_bindings_core.py` as type conversion tests
- **Remove**: Distribution sampling ranges - tested in Rust
- **Keep**: AutodiffScalar operations and gradient flow

### From `test_hmc_burn_integration.py`:

- **Keep**: Most tests as they validate Python-Rust integration
- **Enhance**: Add performance assertions
- **Add**: Memory usage checks

## New Test Categories

### 1. Error Message Quality

```python
def test_helpful_error_messages():
    """Ensure Python users get clear, actionable error messages."""
    with pytest.raises(ValueError) as exc_info:
        aleator.Normal(0.0, -1.0)
    assert "Standard deviation must be positive" in str(exc_info.value)
    assert "-1.0" in str(exc_info.value)  # Include the bad value
```

### 2. Type Safety

```python
def test_type_annotations_match_runtime():
    """Verify runtime behavior matches type hints."""
    # Test that AutodiffScalar is returned when expected
    backend = aleator.BurnBackend()
    dist = aleator.Normal(0.0, 1.0, backend=backend)
    sample = dist.sample()
    assert hasattr(sample, 'value')  # AutodiffScalar interface
```

### 3. Python Idioms

```python
def test_pythonic_interfaces():
    """Test that interfaces follow Python conventions."""
    # Test __repr__, __str__, property access, etc.
    config = aleator.HMCConfig()
    assert "HMCConfig" in repr(config)
    assert config.step_size == 0.1  # Property access works
```

## Testing Principles

1. **No Mathematical Validation**: Trust Rust tests for correctness
2. **Focus on Integration**: Test the seams between Python and Rust
3. **Performance Awareness**: Include benchmarks to catch regressions
4. **User Experience**: Test error messages, type hints, documentation
5. **Platform Specific**: Test free-threaded Python 3.13 when available

## Metrics for Success

1. **Code Coverage**: 100% of Python binding code
2. **Performance**: <10% overhead vs pure Rust
3. **Memory**: No leaks in 1M sample runs
4. **Errors**: All errors have actionable messages
5. **Types**: Runtime matches type hints
