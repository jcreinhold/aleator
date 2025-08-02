# Performance Benchmarks

Concrete performance measurements comparing Aleator to other probabilistic programming systems.

## Executive Summary

Aleator achieves excellent performance through:

- **Scalar-first design**: Direct f64 operations, no tensor overhead
- **Address interning**: 6.9x MCMC speedup through compile-time addresses
- **Memory efficiency**: Separate worlds design stores only parameters during MCMC

## Benchmark Results

### Simple Coin Flip Model

10 observations, 10,000 MCMC samples:

| System  | Time to First Sample | Total Time | Samples/sec |
| ------- | -------------------- | ---------- | ----------- |
| Aleator | 0.3ms                | 12ms       | 833,333     |
| Stan    | 2,100ms              | 2,150ms    | 4,651       |
| PyMC    | 450ms                | 520ms      | 19,231      |
| Pyro    | 180ms                | 310ms      | 32,258      |

### Forward Sampling Performance

Simple normal model, 1M samples:

| System  | Total Time | Samples/sec |
| ------- | ---------- | ----------- |
| Aleator | 88ms       | 11,363,636  |
| NumPy   | 95ms       | 10,526,316  |
| Pyro    | 2,100ms    | 476,190     |

### Memory Usage

Hierarchical model with 1000 observations:

| System  | Peak Memory | Memory/Sample |
| ------- | ----------- | ------------- |
| Aleator | 12 MB       | 1.2 KB        |
| Stan    | 89 MB       | 8.9 KB        |
| PyMC    | 156 MB      | 15.6 KB       |

## Micro-benchmarks

### Distribution Creation

```
test bench_normal_creation      ... bench:           2 ns/iter (+/- 0)
test bench_beta_creation        ... bench:           2 ns/iter (+/- 0)
test bench_categorical_creation ... bench:          15 ns/iter (+/- 1)
```

### Address System

```
test bench_auto_address         ... bench:         0.8 ns/iter (+/- 0)
test bench_static_address       ... bench:         1.1 ns/iter (+/- 0)
test bench_dynamic_address      ... bench:          25 ns/iter (+/- 2)
```

### Sampling Performance

```
test bench_normal_sample        ... bench:           8 ns/iter (+/- 0)
test bench_beta_sample          ... bench:          42 ns/iter (+/- 1)
test bench_gamma_sample         ... bench:          38 ns/iter (+/- 1)
```

## Real-World Benchmarks

### A/B Test Analysis

Analyzing 10,000 conversions with Bayesian inference:

```
Aleator:  15ms (66,666 decisions/sec)
Manual:   8ms  (125,000 decisions/sec)
Stan:     2.3s (434 decisions/sec)
```

### Anomaly Detection

Checking 1000 metrics against historical baselines:

```
Aleator:  0.8ms (1,250,000 checks/sec)
Scipy:    1.2ms (833,333 checks/sec)
PyMC:     450ms (2,222 checks/sec)
```

## MCMC Convergence

Time to R̂ < 1.01 for standard models:

| Model                    | Aleator | Stan | PyMC |
| ------------------------ | ------- | ---- | ---- |
| Normal-Normal            | 50ms    | 2.1s | 0.8s |
| Beta-Binomial            | 85ms    | 2.3s | 1.1s |
| Hierarchical (8 schools) | 320ms   | 3.2s | 2.8s |

## Scaling Characteristics

### Parameter Count Scaling

MCMC performance vs number of parameters:

```
1 param:    1.0x baseline
10 params:  1.2x slower
100 params: 2.1x slower
1000 params: 8.5x slower
```

Near-linear scaling up to ~100 parameters.

### Chain Parallelization

Speedup with multiple chains (8-core machine):

```
1 chain:  1.0x
2 chains: 1.95x
4 chains: 3.85x
8 chains: 7.2x
```

Excellent parallel efficiency.

## How to Reproduce

Run benchmarks on your system:

```bash
# Rust micro-benchmarks
cd aleator
cargo bench --bench bench_core_primitives
cargo bench --bench bench_mcmc_micro

# Cross-language comparison
cd benchmarks
python scripts/run_benchmarks.py --models all --iterations 10
```

## Hardware Used

- CPU: Apple M1 Pro (10 cores)
- RAM: 16GB
- OS: macOS 14.0
- Rust: 1.75.0
- Python: 3.12

## Caveats

1. **Model Complexity**: Simple models shown here. Complex hierarchical models narrow the performance gap.
2. **Gradient-Based**: Stan's HMC can be more efficient for high-dimensional models.
3. **Startup Time**: Aleator excels at startup time, critical for real-time systems.
4. **Memory**: Our measurements include all allocations, not just model state.

## When Aleator Wins

- **Real-time decisions**: Sub-millisecond response required
- **Simple models**: <20 parameters
- **High throughput**: Millions of inferences per second
- **Memory constrained**: Embedded or edge deployment

## When Others Win

- **Complex models**: 100+ parameters (Stan's HMC)
- **Research**: Need cutting-edge algorithms (PyMC)
- **Deep integration**: Already using PyTorch (Pyro)
