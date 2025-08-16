# Benchmarking Aleator

This document establishes best practices for consistent, meaningful performance measurements in the Aleator probabilistic programming library.

## Overview

The benchmark suite provides stable, reproducible performance measurements suitable for:

- **Performance regression detection** across code versions
- **Optimization validation** for critical hot paths
- **Scaling analysis** for algorithmic complexity verification
- **Comparative analysis** between different implementation approaches

## Benchmark Structure

### 1. Micro-Benchmarks (`mcmc_micro_benchmarks.rs`)

**Purpose**: Comprehensive, high-precision measurements with maximum statistical rigor.

**Configuration**:

- Measurement time: 30-60 seconds per benchmark
- Sample size: 50-100 samples
- Use cases: Performance optimization work, detailed analysis

**Key benchmarks**:

- `from_distribution_hot_path`: Measures our critical optimization (CompactDistribution creation)
- `context_scaling`: Parameter count scaling analysis
- `proposal_generation`: MCMC proposal algorithm performance
- `throughput_metrics`: Operations-per-second measurements
- `regression_baseline`: Minimal MCMC for version-to-version comparison

### 2. Quick-Benchmarks (`mcmc_quick_benchmarks.rs`)

**Purpose**: Fast validation during development iterations.

**Configuration**:

- Measurement time: 5 seconds per benchmark
- Sample size: 20 samples
- Use cases: Development feedback, CI/CD integration

## Protocol Rules

### Environment Requirements

#### Hardware Consistency

```bash
# Run on consistent hardware configuration
# Document: CPU model, core count, memory, thermal state
system_profiler SPHardwareDataType | grep -E "(Processor|Memory|Cores)"
```

#### Process Environment

```bash
# Minimize background processes
# Close browsers, IDEs, and other resource-intensive applications
# Run with consistent power settings (plugged in, high performance)

# Check for high CPU usage processes
top -l 1 -o cpu | head -20
```

#### Rust Build Configuration

- Always use `--release` mode for meaningful measurements
- Ensure consistent target-cpu settings
- Disable debug assertions and overflow checks

### Measurement Stability Guidelines

#### 1. Warm-up Protocol

- All benchmarks include automatic 3-second warm-up periods
- Warm-up eliminates JIT compilation and cache cold-start effects
- Run benchmark suite 2-3 times, use latter results

#### 2. Sample Size Selection

```rust
// Micro-benchmarks: High precision
group.measurement_time(Duration::from_secs(30));
group.sample_size(100);

// Quick benchmarks: Development speed
group.measurement_time(Duration::from_secs(5));
group.sample_size(20);
```

#### 3. Outlier Handling

- Accept <10% outlier rate as normal
- Investigate >20% outlier rates (environmental issues)
- Use median measurements for stability

#### 4. Workload Design Principles

**Deterministic Operations**:

```rust
// ✅ Good: Deterministic workload
let distributions = vec![
    ("normal", Box::new(normal(0.0, 1.0))),
    ("beta", Box::new(beta(2.0, 3.0))),
];

// ❌ Bad: Random workload
let mean = rng.f64();
let dist = normal(mean, 1.0);
```

**Isolated Measurements**:

```rust
// ✅ Good: Measure specific operation
b.iter(|| {
    let compact = CompactDistribution::from_distribution(&dist);
    black_box(compact)
});

// ❌ Bad: Mixed operations
b.iter(|| {
    let compact = CompactDistribution::from_distribution(&dist);
    let proposal = compact.propose(0.5, 0.1, &mut rng);
    black_box(proposal)
});
```

### Regression Detection Protocol

#### 1. Baseline Establishment

```bash
# Establish performance baseline on main branch
git checkout main
cargo bench --bench mcmc_micro_benchmarks > baseline_results.txt

# Store results with commit hash
git rev-parse HEAD >> baseline_results.txt
```

#### 2. Change Validation

```bash
# Test performance impact of changes
git checkout feature-branch
cargo bench --bench mcmc_micro_benchmarks > feature_results.txt

# Compare results (use criterion's built-in comparison)
# >5% regression requires investigation
```

#### 3. Critical Metrics to Monitor

- `from_distribution_hot_path`: Should remain <3ns (our key optimization)
- `context_scaling/sample_scaling/*`: Should maintain O(n) linear scaling
- `regression_baseline/simple_mcmc`: Should remain stable for MCMC performance

### Symbol Analysis Protocol

Verify benchmarks are free from debugging overhead:

```bash
# Check for tracing symbols (should be empty)
nm target/release/deps/mcmc_*_benchmarks-* | grep -E "(tracing|tracy)"

# Verify release mode optimization
file target/release/deps/mcmc_*_benchmarks-*
# Should show "not stripped" (symbols present for profiling)
```

### Data Collection Best Practices

#### 1. Comparative Analysis

```bash
# Run multiple versions for comparison
for version in v1.0 v1.1 v1.2; do
    git checkout $version
    cargo bench --bench mcmc_micro_benchmarks -- --save-baseline $version
done

# Compare results
cargo bench --bench mcmc_micro_benchmarks -- --load-baseline v1.0 --baseline v1.2
```

#### 2. Statistical Significance

- Report median ± standard deviation
- Note confidence intervals from criterion output
- Flag measurements with >15% coefficient of variation

#### 3. Result Interpretation Guidelines

**Performance Targets**:

- `from_distribution`: <3ns (optimized hot path)
- `proposal_generation`: <10ns (most distributions)
- Context operations: Linear scaling O(n) with parameter count

**Warning Thresholds**:

- > 10% regression: Investigate immediately
- > 20% outlier rate: Check environment
- Bimodal distribution: Thermal throttling or scheduling issues

## Integration with Development Workflow

### CI/CD Integration

```yaml
# Example GitHub Actions configuration
- name: Performance Regression Check
  run: |
    cargo bench --bench mcmc_quick_benchmarks -- --output-format json > pr_results.json
    python scripts/compare_performance.py baseline_results.json pr_results.json
```

### Local Development

```bash
# Quick development feedback
cargo bench --bench mcmc_quick_benchmarks -- "from_distribution"

# Detailed analysis for optimization work
cargo bench --bench mcmc_micro_benchmarks -- "hot_path_from_distribution"
```

### Profiling Integration

```bash
# Combine with profiling for optimization
cargo bench --bench mcmc_quick_benchmarks -- --profile-time=10
profiling/scripts/profile.sh
```

## Performance Optimization Workflow

1. **Establish Baseline**: Run micro-benchmarks before changes
2. **Implement Changes**: Focus on critical hot paths identified by profiling
3. **Validate Impact**: Use quick benchmarks for rapid feedback
4. **Comprehensive Testing**: Full micro-benchmark suite for final validation
5. **Document Results**: Update performance expectations and targets

## Troubleshooting Common Issues

### Unstable Measurements

- **Symptom**: High variance, many outliers
- **Solutions**: Close background apps, check thermal throttling, use longer measurement periods

### Unexpected Regressions

- **Symptom**: Significant performance drop without obvious cause
- **Solutions**: Check compiler flags, verify release mode, run on different hardware

### Benchmark Infrastructure Issues

- **Symptom**: Benchmarks not running or registering
- **Solutions**: Verify `[[bench]]` entries in `Cargo.toml`, check `harness = false` setting

This protocol ensures consistent, meaningful performance measurements that support both development velocity and optimization precision.
