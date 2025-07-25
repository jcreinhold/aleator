# Cross-Platform Probabilistic Programming Benchmark Comparison

**Aleator vs Stan vs Pyro: Comprehensive Statistical Analysis**

## Executive Summary

This report presents a comprehensive statistical comparison of three probabilistic programming languages (PPLs) across 2 benchmark models. The analysis includes performance metrics, convergence diagnostics, and statistical effect sizes with confidence intervals.

### Sampling Algorithms

- **Aleator**: Hamiltonian Monte Carlo (HMC) with burn backend
- **Stan**: No-U-Turn Sampler (NUTS) - adaptive HMC
- **Pyro**: No-U-Turn Sampler (NUTS) - adaptive HMC

All platforms use gradient-based samplers for fair comparison.

### Platform Coverage

- **Aleator**: 2/2 models successfully benchmarked
- **Stan**: 2/2 models successfully benchmarked
- **Pyro**: 2/2 models successfully benchmarked

## Performance Overview

### 🏁 At-a-Glance Performance Summary

Relative performance across all metrics (normalized to best performer = 100%):

| Platform | Throughput (avg) | ESS Rate (avg) | Memory Eff (avg) |
| :------- | :--------------- | :------------- | :--------------- |
| Aleator  | 2%               | 0%             | 100%             |
| Stan     | 100%             | 100%           | 100%             |
| Pyro     | 11%              | 7%             | 99%              |

### Platform Rankings (Average Across All Models)

Lower rank = better performance (1st, 2nd, 3rd place):

| Metric              | Aleator | Stan | Pyro |
| :------------------ | ------: | ---: | ---: |
| Sampling Throughput |       3 |    1 |    2 |
| ESS Efficiency      |       3 |    1 |    2 |
| Memory Usage        |       1 |    2 |    3 |
| Convergence (R-hat) |       1 |    3 |    2 |

## Detailed Performance Metrics

_Values shown as mean ± 95% confidence interval across multiple independent trials_

### 📊 Sampling Throughput (samples/second)

Higher is better. Shows raw sampling speed.

**normal_normal**

- Aleator : 325 ± 4
- Stan : 24381 ± 84
- Pyro : 3752 ± 12

**beta_bernoulli**

- Aleator : 695 ± 1
- Stan : 39597 ± 1669
- Pyro : 2264 ± 215

### 🎯 Effective Sample Size Rate (ESS/second)

Higher is better. Indicates quality-adjusted sampling efficiency.

**normal_normal**

- Aleator : 7 ± 4
- Stan : 9620 ± 1203
- Pyro : 938 ± 3

**beta_bernoulli**

- Aleator : 39 ± 12
- Stan : 13614 ± 1226
- Pyro : 566 ± 54

### 💾 Memory Usage (MB)

Lower is better. Peak memory consumption during sampling.

| Model          | Aleator      | Stan         | Pyro        |
| :------------- | :----------- | :----------- | :---------- |
| normal_normal  | 350.1 ± 1.9  | 350.1 ± 1.9  | 350.6 ± 1.4 |
| beta_bernoulli | 332.3 ± 16.1 | 332.7 ± 15.4 | 338.5 ± 5.0 |

### 📈 Convergence Quality (R-hat)

Values should be ≤ 1.01. Closer to 1.0 indicates better convergence.

| Model          | Aleator | Stan  | Pyro  |
| :------------- | :------ | :---- | :---- |
| normal_normal  | 1.000   | 1.002 | 1.000 |
| beta_bernoulli | 1.000   | 1.002 | 1.000 |

## Statistical Analysis

### Effect Size Analysis

Cohen's d effect sizes for pairwise platform comparisons. Effect size interpretation: negligible (<0.2), small (0.2-0.5), medium (0.5-0.8), large (>0.8).

#### normal_normal

**Sampling Throughput:**

- aleator vs stan: d=-457.79 (large, favors second)
- aleator vs pyro: d=-445.43 (large, favors second)
- stan vs pyro: d=389.23 (large, favors first)

**ESS Efficiency:**

- aleator vs stan: d=-12.78 (large, favors second)
- aleator vs pyro: d=-319.98 (large, favors second)
- stan vs pyro: d=11.55 (large, favors first)

**Memory Usage:**

- aleator vs stan: d=-0.03 (negligible, favors second)
- aleator vs pyro: d=-0.34 (small, favors second)
- stan vs pyro: d=-0.31 (small, favors second)

**Convergence (R-hat):**

- aleator vs stan: d=-112.02 (large, favors second)
- stan vs pyro: d=112.02 (large, favors first)

#### beta_bernoulli

**Sampling Throughput:**

- aleator vs stan: d=-37.30 (large, favors second)
- aleator vs pyro: d=-11.68 (large, favors second)
- stan vs pyro: d=35.50 (large, favors first)

**ESS Efficiency:**

- aleator vs stan: d=-17.72 (large, favors second)
- aleator vs pyro: d=-15.31 (large, favors second)
- stan vs pyro: d=17.02 (large, favors first)

**Memory Usage:**

- aleator vs stan: d=-0.03 (negligible, favors second)
- aleator vs pyro: d=-0.59 (medium, favors second)
- stan vs pyro: d=-0.57 (medium, favors second)

**Convergence (R-hat):**

- aleator vs stan: d=-2.26 (large, favors second)
- stan vs pyro: d=2.26 (large, favors first)

## Model-Specific Analysis

### normal_normal

**Performance Summary:**

- Sampling Throughput: **Stan** (24381.2)
- ESS Efficiency: **Stan** (9619.7)
- Memory Usage: **Aleator** (350.052)
- Convergence (R-hat): **Aleator** (1.000)

### beta_bernoulli

**Performance Summary:**

- Sampling Throughput: **Stan** (39597.1)
- ESS Efficiency: **Stan** (13613.7)
- Memory Usage: **Aleator** (332.333)
- Convergence (R-hat): **Aleator** (1.000)

## Methodology

### Benchmark Configuration

- **Trials per model**: 3 independent runs
- **MCMC configuration**: standard
- **Statistical methods**: Bootstrap confidence intervals, Cohen's d effect sizes
- **Platforms compared**: Aleator (Rust), Stan (C++), Pyro (Python/PyTorch)
- **Metrics evaluated**: Sampling throughput, ESS efficiency, memory usage, convergence diagnostics

### Statistical Interpretations

- **Confidence intervals**: 95% CI based on multiple independent trials
- **Effect sizes**: Cohen's d with interpretation guidelines (small/medium/large effects)
- **Rankings**: Average rank across all successfully benchmarked models
- **Convergence**: R-hat values (< 1.01 indicates good convergence)

## Key Findings

1. **Overall Performance Leader**: Stan (average rank: 1.75)
2. **Platform Strengths**:
   - Sampling Throughput: **Stan**
   - ESS Efficiency: **Stan**
   - Memory Usage: **Aleator**
   - Convergence (R-hat): **Aleator**

3. **Convergence Quality**: All platforms generally achieve good convergence (R-hat ≈ 1.0) with minor differences in efficiency.

4. **Practical Recommendations**:
   - For maximum throughput: Use the platform ranking highest in sampling speed
   - For memory-constrained environments: Choose the platform with lowest memory usage
   - For production reliability: Consider convergence diagnostics and effect sizes

---

_Report generated by Aleator benchmarking suite. For methodology details and raw data, see the accompanying analysis scripts._
