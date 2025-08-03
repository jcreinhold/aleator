# Aleator Benchmarking Suite

Comprehensive benchmarking framework for evaluating Aleator's MCMC implementation against industry-standard probabilistic programming languages (Stan and Pyro).

## 🎯 Objectives

1. **Mathematical Correctness Validation** - Verify Aleator produces identical posteriors to reference implementations
2. **Performance Benchmarking** - Compare sampling efficiency, convergence speed, and computational overhead
3. **Numerical Stability Assessment** - Test robustness under challenging conditions
4. **Competitive Positioning** - Demonstrate Aleator's strengths and identify improvement areas

### Aleator's Strategic Advantages

Aleator is optimized for **low-dimensional, low-latency probabilistic inference**:

- **🚀 Minimal Overhead**: No JIT compilation, immediate sampling (~600ns context creation)
- **💾 Memory Efficient**: Scalar-first design, no tensor allocations
- **⚡ High Throughput**: 2M+ samples/second for simple models
- **🎯 Predictable Performance**: No warmup artifacts or compilation delays
- **🔧 Embedded Ready**: Small binary size, minimal dependencies

**Best For**: Online inference, embedded systems, high-frequency A/B testing, real-time decision making
**Consider Alternatives For**: High-dimensional spaces (>50D), complex hierarchical models, research prototyping

## 🏗️ Architecture

```
benchmarks/
├── src/aleator_benchmarks/
│   ├── models/                 # Benchmark model implementations
│   │   ├── conjugate.py       # Models with analytical solutions
│   │   ├── standard.py        # Industry-standard benchmarks
│   │   ├── challenging.py     # Stress-test models
│   │   └── smc_models.py      # Sequential Monte Carlo models
│   ├── runners/               # Implementation-specific execution
│   │   ├── aleator_runner.py  # Aleator via Python bindings
│   │   ├── stan_runner.py     # Stan via CmdStanPy
│   │   └── pyro_runner.py     # Pyro via PyTorch
│   ├── validation.py          # Statistical validation framework
│   └── performance.py         # Performance profiling utilities
├── scripts/
│   ├── run_benchmarks.py                 # Main CLI for executing benchmarks
│   ├── run_microbenchmarks.py            # Performance-critical path benchmarks
│   ├── run_smc_benchmarks.py             # Sequential Monte Carlo benchmarks
│   ├── run_cross_platform_benchmarks.py  # Multi-trial systematic execution
│   ├── run_competitive_analysis.py       # Strategic performance analysis
│   ├── cross_platform_analysis.py        # Statistical analysis engine
│   ├── statistical_analysis.py           # Frequentist analysis tools
│   ├── generate_comparison_report.py     # Markdown report generation
│   └── organize_benchmarks.py            # Results organization utility
└── data/                      # Standard datasets
```

## 🚀 Quick Start

### Prerequisites

Install dependencies with UV (Python 3.13):

```bash
cd benchmarks
uv sync --all-extras --dev
```

Install external dependencies:

- **Stan**: `python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"`
- **Pyro**: Already included in dependencies

Build Aleator Python bindings:

```bash
cd ../aleator-py
uv run maturin develop --release
```

**Note**: The benchmarks use Aleator's scalar-first Python bindings with Metropolis-Hastings MCMC and Sequential Monte Carlo (SMC) algorithms.

### Basic Usage

Check installations:

```bash
uv run python scripts/run_benchmarks.py check-installations
```

Run conjugate model benchmarks (exact validation):

```bash
uv run python scripts/run_benchmarks.py conjugate
```

Run standard PPL benchmarks:

```bash
uv run python scripts/run_benchmarks.py standard
```

Run challenging models (stress-test samplers):

```bash
uv run python scripts/run_benchmarks.py challenging
```

Run full benchmark suite:

```bash
uv run python scripts/run_benchmarks.py full-suite
```

Run performance microbenchmarks:

```bash
uv run python scripts/run_microbenchmarks.py
```

Run SMC benchmarks:

```bash
uv run python scripts/run_smc_benchmarks.py benchmark-smc
```

## 📊 Benchmark Models

### Conjugate Models (Exact Validation)

| Model                 | Description                         | Validation                                              |
| --------------------- | ----------------------------------- | ------------------------------------------------------- |
| **Beta-Bernoulli**    | Coin flipping with Beta prior       | Exact posterior: Beta(α+successes, β+failures)          |
| **Normal-Normal**     | Known variance, Normal prior        | Exact posterior: Normal(updated mean, updated variance) |
| **Gamma-Exponential** | Exponential likelihood, Gamma prior | Exact posterior: Gamma(α+n, β+Σx)                       |

### Standard Models (Cross-Platform Validation)

| Model                   | Description                     | Parameters                          |
| ----------------------- | ------------------------------- | ----------------------------------- |
| **Eight Schools**       | Hierarchical model (Rubin 1981) | 8 school effects, hyperparameters   |
| **Logistic Regression** | Binary classification           | Regression coefficients             |
| **Linear Regression**   | Continuous outcomes             | Coefficients + error variance       |
| **Hierarchical Linear** | Mixed effects model             | Group effects + variance components |

### Challenging Models (Stress Tests)

| Model                   | Description                        | Challenge                        |
| ----------------------- | ---------------------------------- | -------------------------------- |
| **Neal's Funnel**       | Hierarchical with extreme scales   | Funnel geometry, scale variation |
| **Banana Distribution** | Rosenbrock banana-shaped posterior | Curved, narrow valley            |
| **High-Dim Gaussian**   | Correlated Gaussian (50-200D)      | Dimensionality, correlation      |
| **Horseshoe Prior**     | Sparse regression with heavy tails | Multiple scales, sparsity        |

### Performance Microbenchmarks

| Operation              | Typical Latency | Description                      |
| ---------------------- | --------------- | -------------------------------- |
| **Context Creation**   | ~600ns          | Overhead per MCMC context        |
| **Distribution Init**  | ~50ns           | Creating distribution objects    |
| **Sample Operation**   | ~500ns          | Single sample from distribution  |
| **Address Interning**  | ~1ns            | Static address optimization      |

### Sequential Monte Carlo (SMC) Models

| Model                    | Description                      | Use Case                          |
| ------------------------ | -------------------------------- | --------------------------------- |
| **Linear Gaussian SSM**  | State-space with Kalman solution | Baseline SMC performance          |
| **Nonlinear SSM**        | Nonlinear dynamics and obs       | Particle degeneracy handling      |
| **Stochastic Volatility**| Financial time series            | Online inference for finance      |

**Note**: Python API limitations prevent full state-space model implementation for SMC.

## 🔬 Validation Framework

### Mathematical Correctness Tests

- **Kolmogorov-Smirnov Test**: Two-sample distributional equivalence (p > 0.05)
- **Mean Absolute Error**: Posterior mean agreement (< 0.01 for conjugate models)
- **Coverage Probability**: 95% credible intervals cover true parameters 93-97% of time
- **Convergence Diagnostics**: R̂ < 1.01 for all implementations

### Performance Metrics

- **Effective Sample Size (ESS)**: Quality-adjusted sample count
- **ESS per Second**: Computational efficiency metric
- **Memory Usage**: Peak memory consumption during sampling
- **Time to Convergence**: Iterations needed for R̂ < 1.01

### Success Criteria

#### Mathematical Correctness (Must Pass)

- ✅ Conjugate models: Posterior means within 0.1% of analytical solutions
- ✅ Cross-platform: KS test p-value > 0.05 for all standard models
- ✅ Coverage: 95% intervals cover parameters 93-97% of time

#### Performance Competitiveness (Target)

- 🎯 ESS/sec: Within 20% of Stan performance
- 🎯 Memory: No more than 20% additional usage
- 🎯 Convergence: R̂ < 1.01 within 110% of Stan iterations

## 📜 Script Guide

### Core Benchmarking Scripts

- **`run_benchmarks.py`**: Main CLI with subcommands for different benchmark suites
  ```bash
  uv run python scripts/run_benchmarks.py conjugate    # Exact validation models
  uv run python scripts/run_benchmarks.py standard     # Cross-platform models
  uv run python scripts/run_benchmarks.py challenging  # Stress-test models
  uv run python scripts/run_benchmarks.py full-suite   # Complete benchmark suite
  ```

- **`run_cross_platform_benchmarks.py`**: Execute benchmarks with multiple trials for statistical reliability
  ```bash
  uv run python scripts/run_cross_platform_benchmarks.py --config standard --trials 5
  ```

- **`run_competitive_analysis.py`**: Strategic analysis for technical decision makers
  ```bash
  uv run python scripts/run_competitive_analysis.py analyze
  uv run python scripts/run_competitive_analysis.py stress-test
  ```

### Analysis and Reporting Scripts

- **`cross_platform_analysis.py`**: Statistical analysis of benchmark results
  ```bash
  uv run python scripts/cross_platform_analysis.py --results-dir results/cross_platform
  ```

- **`statistical_analysis.py`**: Rigorous frequentist analysis with hypothesis testing
  ```bash
  uv run python scripts/statistical_analysis.py
  ```

- **`generate_comparison_report.py`**: Generate comprehensive markdown reports
  ```bash
  uv run python scripts/generate_comparison_report.py --results-dir results/cross_platform
  ```

- **`organize_benchmarks.py`**: Organize and archive benchmark results
  ```bash
  uv run python scripts/organize_benchmarks.py --source-dir results/
  ```

- **`run_microbenchmarks.py`**: Profile performance-critical operations
  ```bash
  uv run python scripts/run_microbenchmarks.py --operations 100000
  ```

- **`run_smc_benchmarks.py`**: Benchmark Sequential Monte Carlo algorithms
  ```bash
  uv run python scripts/run_smc_benchmarks.py benchmark-smc --num-particles-list "100,500,1000"
  uv run python scripts/run_smc_benchmarks.py quick-test  # Quick validation
  ```

## 📈 Usage Examples

### Command Line Interface

```bash
# Quick validation of mathematical correctness
uv run python scripts/run_benchmarks.py conjugate --samples 500 --chains 2

# Performance scaling analysis
uv run python scripts/run_benchmarks.py performance \
    --model eight_schools \
    --samples-list "100,500,1000,2000"

# Full evaluation with custom configuration
uv run python scripts/run_benchmarks.py full-suite \
    --output-dir results/production \
    --enable-stan --enable-pyro
```

### Programmatic Usage

```python
from aleator_benchmarks.models.conjugate import BetaBernoulliModel
from aleator_benchmarks.runners.comparison import BenchmarkComparison

# Initialize comparison framework
comparison = BenchmarkComparison(
    output_dir="custom_results",
    enable_stan=True,
    enable_pyro=True,
)

# Run single model benchmark
model = BetaBernoulliModel(alpha_prior=2.0, beta_prior=2.0)
result = comparison.run_single_benchmark(
    model, mcmc_config={"chains": 4, "warmup": 1000, "samples": 1000, "seed": 42}
)

# Validate mathematical correctness
if result.aleator_vs_analytical:
    is_correct = result.aleator_vs_analytical.is_mathematically_equivalent()
    print(f"Mathematical correctness: {'✓ PASS' if is_correct else '✗ FAIL'}")

# Check performance competitiveness
if result.aleator_vs_stan:
    is_competitive = result.aleator_vs_stan.is_performance_competitive()
    print(f"Performance competitive: {'✓ YES' if is_competitive else '✗ NO'}")
```

## 📋 Result Interpretation

### Output Files

```
results/
├── benchmark_summary.json          # Overall statistics
├── performance_summary.csv         # Performance comparisons
└── {model_name}_results.json      # Detailed per-model results
```

### Key Metrics

**Mathematical Equivalence**:

- KS test p-value > 0.05: Distributions are statistically equivalent
- MAE < 0.01: Posterior means agree (conjugate models)
- Coverage 93-97%: Proper uncertainty quantification

**Performance Ratios** (Aleator vs Reference):

- ESS ratio ≥ 0.8: Competitive sampling efficiency
- Time ratio ≤ 1.1: Comparable or faster execution
- Memory ratio ≤ 1.2: Reasonable memory overhead

### Example Output

**MCMC Benchmark:**
```
🔬 Benchmarking: beta_bernoulli
   Beta(2, 2) prior with 10 coin flips
   Running Aleator... ✓ (0.8s)
   Running Stan... ✓ (2.1s)
   Running Pyro... ✓ (1.3s)

┏━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┓
┃ Implementation ┃   ESS ┃ ESS/sec ┃  R-hat ┃ Time (s) ┃ Memory (MB) ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━┩
│ Aleator       │  3847 │   4809  │  1.000 │     0.8 │        12.4 │
│ Stan          │  3921 │   1867  │  1.001 │     2.1 │        18.7 │
│ Pyro          │  3793 │   2918  │  1.001 │     1.3 │        15.2 │
└───────────────┴───────┴─────────┴────────┴─────────┴─────────────┘

   Aleator vs Stan: ✓ (KS p-value: 0.847)
   Aleator vs Analytical: ✓ PASS (MAE: 0.0003)
```

**Microbenchmark Results:**
```
⚡ MICROBENCHMARK RESULTS

Context Creation:
  Mean: 623.4ns ± 12.3ns
  Samples/sec: 1,604,103

Distribution Creation:
  Normal: 51.2ns
  Beta: 48.7ns
  Uniform: 45.3ns

Sampling Performance:
  Single sample: 476.8ns
  Throughput: 2,097,315 samples/sec

Address Interning:
  Static: 0.9ns (6.9x speedup)
  Dynamic: 24.6ns
```

## 🐛 Troubleshooting

### Common Issues

**Stan Installation**:

```bash
# If CmdStan installation fails
python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
```

**Python Bindings**:

```bash
# Rebuild Aleator bindings
cd aleator-py
uv run maturin develop --release --force
```

**Memory Issues**:

```bash
# Run with reduced sample counts
uv run python scripts/run_benchmarks.py conjugate --samples 200 --chains 2
```

### Debug Mode

Enable verbose output:

```bash
export ALEATOR_BENCH_DEBUG=1
uv run python scripts/run_benchmarks.py --help
```

## 🤝 Contributing

### Adding New Models

1. Implement `BenchmarkModel` interface in `models/`
2. Add Stan model file in `reference/stan/`
3. Include in benchmark suite
4. Add tests for model validation

### Performance Optimization

1. Profile with `cProfile`: `python -m cProfile scripts/run_benchmarks.py`
2. Memory profiling with `memory_profiler`
3. Submit optimization PRs with benchmark evidence

## 📚 References

1. **Gelman, A., et al.** "Inference from iterative simulation using multiple sequences." _Statistical Science_ 7.4 (1992): 457-472.
2. **Carpenter, B., et al.** "Stan: A probabilistic programming language." _Journal of Statistical Software_ 76.1 (2017).
3. **Bingham, E., et al.** "Pyro: Deep universal probabilistic programming." _Journal of Machine Learning Research_ 20.28 (2019): 1-6.
4. **Rubin, D.B.** "Estimation in parallel randomized experiments." _Journal of Educational Statistics_ 6.4 (1981): 377-401.

---

_This benchmarking suite ensures Aleator meets the highest standards for correctness, performance, and reliability in probabilistic programming._
