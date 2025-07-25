# HMC Performance Investigation Report

## Executive Summary

Investigation reveals that Aleator's HMC implementation has significant performance limitations compared to Stan and Pyro, making it unsuitable for production benchmarking at this time.

## Key Findings

### 1. Single Chain Limitation in Python Wrapper

The HMC Python wrapper is hardcoded to use only 1 chain, regardless of configuration:

```rust
// aleator-py/src/mcmc/hmc_sampler.rs, line 111
let mcmc_config = RustMCMCConfig::default()
    .chains(1)  // <-- Hardcoded to 1 chain!
    .warmup(num_warmup)
    .samples(num_samples);
```

**Impact**: The benchmark runner attempts to work around this by running HMC multiple times sequentially, resulting in 4x slower performance for 4-chain configs.

### 2. Sequential vs Parallel Chain Execution

While Stan and Pyro run multiple chains in parallel, Aleator runs them sequentially:

- **Stan**: 4 chains in parallel → 0.2 seconds total
- **Pyro**: 4 chains in parallel → 1.1 seconds total
- **Aleator**: 4 chains sequentially → 9.7 seconds total

Even the Rust implementation has a TODO for parallelization:

```rust
// aleator/src/inference/mcmc/hmc/sampler.rs, line 150
// In production, would use rayon or similar for parallelism
for chain_id in 0..mcmc_config.chains {
```

### 3. Burn Backend Performance Overhead

Performance measurements show severe overhead in the burn backend:

| Sampler            | Backend          | Time per Sample | Relative Speed |
| ------------------ | ---------------- | --------------- | -------------- |
| MetropolisHastings | Native           | 0.01ms          | 1x (baseline)  |
| HMC                | Burn (autodiff)  | 2.4ms           | 173x slower    |
| Stan NUTS          | C++ autodiff     | 0.05ms          | 5x slower      |
| Pyro NUTS          | PyTorch autodiff | 0.28ms          | 28x slower     |

The burn backend's autodiff implementation is ~48x slower than Stan's and ~8.5x slower than PyTorch's.

### 4. Algorithm Differences

- **Aleator**: Basic HMC with fixed trajectory length (10 leapfrog steps)
- **Stan/Pyro**: NUTS (No-U-Turn Sampler) with adaptive trajectory length

NUTS is significantly more efficient at exploring the posterior, leading to better ESS and convergence.

## Benchmark Impact

For the normal_normal model with standard config (4 chains, 1000 samples each):

| Metric     | Aleator HMC | Stan NUTS | Pyro NUTS |
| ---------- | ----------- | --------- | --------- |
| Total Time | 12.2s       | 0.2s      | 1.1s      |
| ESS        | 180         | 1454      | 1000      |
| R-hat      | 1.100       | 1.002     | 1.000     |
| ESS/sec    | 14.7        | 8892.3    | 890.2     |

## Root Causes

1. **Architectural**: Single-chain limitation in Python wrapper
2. **Implementation**: No parallel chain execution
3. **Performance**: Burn backend autodiff is significantly slower than alternatives
4. **Algorithm**: Basic HMC vs adaptive NUTS

## Recommendations

1. **Short term**: Document these limitations clearly in benchmarks
2. **Medium term**: Fix the single-chain limitation in Python wrapper
3. **Long term**:
   - Implement parallel chain execution
   - Optimize burn backend performance
   - Consider implementing NUTS algorithm

## Code References

- Single chain issue: `aleator-py/src/mcmc/hmc_sampler.rs:111`
- Sequential execution workaround: `benchmarks/src/aleator_benchmarks/runners/aleator_runner.py:207-220`
- Burn backend overhead: Measured in gradient computation at `aleator/src/inference/autodiff/gradient_computer.rs:226-298`
