# Aleator Benchmark Comparisons: Readiness Assessment

## Executive Summary

**Current Status**: ❌ NOT READY for fair comparative benchmarking

**Critical Gap**: Aleator's Python bindings (`aleator-py`) only expose forward sampling from distributions, not MCMC posterior sampling. This makes meaningful performance comparison with Stan and Pyro impossible.

## Readiness Assessment Details

### Infrastructure Status

| Component | Status | Notes |
| --------- | ------ | ----- |
| Benchmark Framework | ✅ Ready | Comprehensive Python framework exists |
| Stan Integration | ✅ Ready | CmdStanPy runner implemented |
| Pyro Integration | ✅ Ready | PyTorch/Pyro runner implemented |
| Aleator Integration | ❌ Blocked | Only forward sampling available |
| Model Suite | ✅ Ready | Conjugate and standard models defined |
| Validation Framework | ✅ Ready | Statistical tests implemented |

### Critical Limitations

#### 1. No MCMC in Python Bindings

The `aleator_runner.py` clearly states:

```python
# LIMITATION: Current aleator-py bindings don't support MCMC posterior sampling
# This falls back to forward sampling from the PRIOR, not posterior
# Results will differ significantly from Stan/Pyro posterior samples
```

This means:
- Aleator samples from **prior distributions**
- Stan/Pyro sample from **posterior distributions**
- Comparison would be meaningless (apples vs oranges)

#### 2. Missing Context API

```python
def create_context(self) -> Any:
    """Create a new Aleator context for manual model execution."""
    # Context not available in current aleator-py bindings
    raise NotImplementedError("Context not available in current aleator-py bindings")
```

Without context access, we cannot:
- Execute probabilistic programs
- Build hierarchical models
- Access trace information
- Perform MCMC sampling

### What Can Be Benchmarked

#### ✅ Rust-Only Comparisons

Using Rust criterion benchmarks (`aleator/benches/`):
- Metropolis-Hastings algorithm performance
- Memory usage patterns
- Convergence characteristics

**Limitation**: Cannot compare with Stan/Pyro (different languages)

#### ✅ Distribution Sampling Speed

Compare forward sampling performance:
- Aleator: Direct distribution sampling
- Pyro: Distribution sampling (not MCMC)
- Stan: Not applicable (Stan is MCMC-focused)

**Limitation**: Not representative of inference performance

### Required Implementations for Fair Benchmarking

1. **Expose MCMC to Python**
   ```python
   # Need in aleator-py:
      def run_metropolis_hastings(model, chains=4, warmup=1000, samples=1000):
          """Run MH-MCMC on a probabilistic model."""
   ```

2. **Expose Model Execution**
   ```python
   # Need in aleator-py:
      class Model:
          def sample(self, context): ...
          def log_prob(self): ...
      
      def create_executor(model):
          """Create executor for probabilistic programs."""
   ```

3. **Expose Context/Trace API**
   ```python
   # Need in aleator-py:
      class Context:
          def sample(self, name, distribution): ...
          def observe(self, name, distribution, value): ...
          def get_trace(self): ...
   ```

## Benchmark Implementation Plan

Given current limitations, here's the recommended approach:

### Phase 1: Document Current State (Immediate)

Create report showing:
1. Aleator's Rust-only MH-MCMC performance (from existing benchmarks)
2. Architecture comparison table
3. Feature gap analysis
4. Implementation roadmap

### Phase 2: Minimal Python Bindings (Required)

Implement minimal bindings for:
1. `MetropolisHastings` class
2. `Model` trait exposure
3. Basic context operations

### Phase 3: Fair Benchmarking (After Phase 2)

Run comprehensive comparisons:
1. Conjugate models (mathematical validation)
2. Standard models (Eight Schools, etc.)
3. Performance scaling analysis
4. Memory usage comparison

## Current Benchmark Results (Rust-Only)

From `docs/BENCHMARKS.md`, Aleator's Metropolis-Hastings shows:

| Metric | Value | Quality |
| ------ | ----- | ------- |
| Throughput | 430,000 samples/sec | Excellent |
| Convergence (R̂) | 1.004 | Near-perfect |
| Acceptance Rate | 78.8% | Optimal |
| Optimization | 2x speedup with cached traces | Innovative |

However, without Python bindings, we cannot:
- Compare with Stan's NUTS (different algorithm)
- Compare with Pyro's MCMC implementations
- Validate on standard benchmark models

## Conclusion

The benchmark infrastructure is well-designed and ready, but Aleator's Python bindings are the blocker. The framework will produce misleading results if run now (comparing prior sampling to posterior sampling).

**Recommendation**: First implement MCMC Python bindings, then execute comprehensive benchmarking. The existing benchmark framework will work perfectly once the bindings are available.
