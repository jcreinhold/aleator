# Aleator-py Test Suite Documentation

Comprehensive test suite for the aleator-py Python bindings using pytest and Python 3.13 best practices.

## Overview

The test suite provides thorough coverage of the aleator-py bindings with:
- ✅ Unit tests for all distribution methods
- ✅ Integration tests with NumPy, SciPy, and PyTorch
- ✅ Performance benchmarks
- ✅ Property-based testing with Hypothesis
- ✅ 100% code coverage of aleator-py module

## Test Organization

### Directory Structure

```
benchmarks/
├── tests/
│   ├── __init__.py
│   ├── conftest.py              # Shared fixtures and pytest configuration
│   ├── test_distributions.py    # Core distribution tests
│   ├── test_integration.py      # Integration with other libraries
│   ├── test_performance.py      # Performance benchmarks
│   └── test_properties.py       # Property-based tests
└── pyproject.toml              # Test configuration
```

### Test Categories

#### 1. Distribution Tests (`test_distributions.py`)
- **TestNormal**: Normal distribution functionality
  - Creation and parameter validation
  - Single and batch sampling
  - Log probability computation
  - Reproducibility with seeds
  - Statistical validation

- **TestBeta**: Beta distribution functionality  
  - Parameter validation (α, β > 0)
  - Support validation (samples in [0,1])
  - Log probability computation
  - Statistical properties

- **TestForwardSample**: Generic sampling interface
  - Distribution type dispatch
  - Seed reproducibility
  - Error handling

#### 2. Integration Tests (`test_integration.py`)
- **TestNumpyIntegration**: NumPy compatibility
  - Array types and operations
  - Vectorized computations
  - Memory layout (C-contiguous)

- **TestScipyIntegration**: Statistical validation
  - Comparison with scipy.stats distributions
  - Kolmogorov-Smirnov tests
  - Log probability agreement

- **TestPyTorchCompatibility**: PyTorch interoperability
  - Tensor conversions
  - Type compatibility

- **TestEdgeCases**: Robustness testing
  - Extreme parameters
  - Zero samples
  - Large sample sizes
  - Numerical stability

#### 3. Performance Tests (`test_performance.py`)
- Sampling throughput (>1M samples/sec)
- Batch vs single sample efficiency
- Memory usage profiling
- Log probability computation speed

#### 4. Property-Based Tests (`test_properties.py`)
- **Hypothesis strategies** for:
  - Valid parameter ranges
  - Finite outputs
  - Mathematical invariants
  - Distribution properties

## Running Tests

### Basic Commands

```bash
# Run all tests with coverage
uv run pytest

# Run specific test file
uv run pytest tests/test_distributions.py

# Run specific test class
uv run pytest tests/test_distributions.py::TestNormal

# Run specific test method
uv run pytest tests/test_distributions.py::TestNormal::test_normal_creation
```

### Test Markers

```bash
# Skip slow tests
uv run pytest -m "not slow"

# Run only statistical tests
uv run pytest -m statistical

# Run integration tests
uv run pytest -m integration
```

### Coverage Reports

```bash
# Terminal coverage report
uv run pytest --cov-report=term-missing

# HTML coverage report
uv run pytest --cov-report=html
# View: open htmlcov/index.html

# XML coverage for CI
uv run pytest --cov-report=xml
```

### Performance Options

```bash
# Run tests in parallel (default)
uv run pytest -n auto

# Run tests sequentially
uv run pytest -n 0

# Stop on first failure
uv run pytest -x

# Verbose output
uv run pytest -v

# Show local variables on failure
uv run pytest -l
```

## Test Configuration

### pytest.ini Configuration (in pyproject.toml)

```toml
[tool.pytest.ini_options]
addopts = [
  "--strict-config",      # Strict configuration checking
  "--strict-markers",     # Only allow registered markers
  "--cov=aleator_py",    # Coverage for aleator_py module
  "-n=auto",             # Parallel execution
  "--tb=short",          # Concise tracebacks
]
markers = [
  "slow: marks tests as slow",
  "statistical: marks tests that perform statistical validation",
  "integration: marks tests as integration tests",
]
```

### Fixtures (conftest.py)

- **rng**: Seeded random number generator
- **seed**: Fixed seed (42) for reproducibility
- **n_samples**: Default sample size (10,000)
- **tolerance**: Numerical comparison tolerances

## Writing New Tests

### Test Structure Example

```python
class TestNewDistribution:
    """Test suite for new distribution."""
    
    def test_creation(self) -> None:
        """Test distribution can be created."""
        dist = aleator_py.NewDist(param1=1.0)
        assert dist is not None
    
    @pytest.mark.parametrize("param", [0.1, 1.0, 10.0])
    def test_sampling(self, param: float) -> None:
        """Test sampling with various parameters."""
        dist = aleator_py.NewDist(param)
        samples = dist.sample_n(1000)
        assert samples.shape == (1000,)
        assert np.all(np.isfinite(samples))
    
    @pytest.mark.slow
    @pytest.mark.statistical
    def test_distribution_properties(self) -> None:
        """Test statistical properties."""
        # Long-running statistical validation
        pass
```

### Best Practices

1. **Type Hints**: Use Python 3.13+ type hints
   ```python
   def test_function(self, seed: int) -> None:
   ```

2. **Descriptive Names**: Clear test method names
   ```python
   def test_normal_log_prob_at_mean_is_maximum(self) -> None:
   ```

3. **Parametrization**: Test multiple cases efficiently
   ```python
   @pytest.mark.parametrize("mean,std", [(0, 1), (-2, 0.5), (5, 2)])
   ```

4. **Property-Based Testing**: Use Hypothesis for thorough testing
   ```python
   @given(mean=st.floats(min_value=-100, max_value=100))
   ```

5. **Error Testing**: Verify error conditions
   ```python
   with pytest.raises(ValueError, match="must be positive"):
       aleator_py.Normal(0, -1)
   ```

## CI/CD Integration

### GitHub Actions Example

```yaml
- name: Run tests
  run: |
    uv sync --dev
    uv run pytest --cov-report=xml --cov-report=term

- name: Upload coverage
  uses: codecov/codecov-action@v3
  with:
    file: ./coverage.xml
```

## Debugging Tests

### Useful pytest options

```bash
# Show print statements
uv run pytest -s

# Drop into debugger on failure
uv run pytest --pdb

# Run last failed tests
uv run pytest --lf

# Run tests matching expression
uv run pytest -k "normal and log_prob"
```

### VS Code Configuration

```json
{
  "python.testing.pytestArgs": [
    "tests",
    "-v"
  ],
  "python.testing.unittestEnabled": false,
  "python.testing.pytestEnabled": true
}
```

## Performance Profiling

### Memory profiling

```bash
# Install memory profiler
uv add --dev memory-profiler

# Run with memory profiling
uv run python -m memory_profiler tests/test_performance.py
```

### Time profiling

```python
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()
# Test code here
profiler.disable()

stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(10)
```

## Test Maintenance

### Regular Tasks

1. **Update test data**: Ensure test datasets remain relevant
2. **Review markers**: Keep test markers organized
3. **Coverage gaps**: Address any coverage decreases
4. **Performance baselines**: Update performance thresholds
5. **Dependency updates**: Test with latest dependencies

### Adding New Features

When adding new features to aleator-py:
1. Write tests first (TDD)
2. Ensure all edge cases are covered
3. Add integration tests if needed
4. Update property-based tests
5. Document new test requirements