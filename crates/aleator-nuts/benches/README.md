# aleator-nuts Benchmark Suite

This directory contains comprehensive performance benchmarks for the NUTS (No-U-Turn Sampler) implementation, designed to measure core functionality and validate performance characteristics.

## Design Philosophy

Following the principles in `docs/contributing/code-standards.md`, these benchmarks are designed to:

- **Focus on core functionality**: Measure the fundamental NUTS operations that determine overall performance
- **Use realistic models**: Representative probabilistic models, not artificial toy examples
- **Provide actionable insights**: Help users choose optimal configurations and identify bottlenecks
- **Maintain reproducibility**: Fixed seeds and parameter values for consistent measurements

## Benchmark Organization

### `bench_nuts_core.rs` - Core NUTS Performance

**Purpose**: Measures fundamental NUTS sampling performance across model complexity levels.

**Key Metrics**:

- Samples per second for different model types
- Memory allocation patterns during sampling
- Scaling behavior with parameter dimension
- Adaptation phase efficiency

**Models Tested**:

- `SimpleNormalModel`: Baseline single-parameter case
- `LinearRegressionModel`: Moderate complexity with configurable dimensions
- `HierarchicalModel`: High complexity multi-level structures

**Performance Targets**:

- Simple models: >1000 effective samples/second
- Medium complexity: >100 effective samples/second
- High dimensional: >10 effective samples/second

### `bench_nuts_parallel.rs` - Parallel Scaling Performance

**Purpose**: Validates parallel NUTS implementation efficiency and scaling behavior.

**Key Metrics**:

- Sequential vs parallel execution time
- Scaling efficiency with number of chains
- Performance variation with problem dimension
- Configuration parameter optimization

**Design Rationale**:

- **Fair comparisons**: Both sequential and parallel versions perform identical total work
- **Realistic workloads**: 200 warmup + 400 samples per chain for meaningful measurements
- **Multiple test points**: 2, 4, and 8 chains to measure scaling behavior

**Expected Results**:

- 2-4x speedup for 4 parallel chains on typical multi-core systems
- Better efficiency with higher dimensional models (more computation to parallelize)
- Diminishing returns beyond available CPU cores

## Running Benchmarks

### Quick Performance Check

```bash
# Run core NUTS benchmarks (recommended for most users)
cargo bench -p aleator-nuts --bench bench_nuts_core

# Run parallel scaling benchmarks
cargo bench -p aleator-nuts --bench bench_nuts_parallel
```

### Comprehensive Benchmarking

```bash
# Run all benchmarks with detailed output
cargo bench -p aleator-nuts --benches

# Save results for comparison
cargo bench -p aleator-nuts --benches -- --save-baseline main

# Compare against previous results
cargo bench -p aleator-nuts --benches -- --baseline main
```

### Continuous Integration

```bash
# Fast smoke test for CI (reduced iterations)
cargo bench -p aleator-nuts --benches -- --quick
```

## Interpreting Results

### Performance Baselines

Based on aleator's design goals and typical hardware:

| **Model Type**           | **Target Performance** | **Measurement**                         |
| ------------------------ | ---------------------- | --------------------------------------- |
| Simple Normal            | >1000 samples/sec      | Single parameter, no constraints        |
| Linear Regression (10D)  | >100 samples/sec       | Moderate complexity, realistic use case |
| Hierarchical (50 params) | >10 samples/sec        | Complex multi-level model               |

### Parallel Efficiency

Expected scaling for parallel chains:

| **Chains** | **Expected Speedup** | **Efficiency**            |
| ---------- | -------------------- | ------------------------- |
| 2 chains   | 1.8-1.9x             | 90-95%                    |
| 4 chains   | 3.2-3.6x             | 80-90%                    |
| 8 chains   | 4.0-6.0x             | 50-75% (depends on cores) |

### Configuration Guidance

Benchmark results help choose optimal NUTS settings:

- **`max_tree_depth`**: Balance between exploration and computation cost
  - Depth 5-6: Good default for most problems
  - Depth 8-10: For complex, multi-modal distributions
  - Depth >10: Rarely beneficial, high computational cost

- **`step_size`**: Affects acceptance rate and per-iteration cost
  - 0.1-0.3: Typical range after adaptation
  - <0.05: May indicate poorly conditioned problem
  - > 0.5: Risk of poor exploration or divergences

## Benchmark Implementation Details

### Memory Efficiency Testing

The benchmarks include specific tests for memory allocation patterns:

- **Pool reuse**: Validates that repeated sampling reuses allocated memory
- **High dimensional scaling**: Ensures memory usage scales appropriately
- **Warmup vs sampling**: Confirms minimal allocations after adaptation phase

### Model Complexity Progression

Models are designed to stress different aspects of NUTS:

1. **Simple models**: Test overhead and basic trajectory building
2. **Medium complexity**: Real-world representative cases
3. **High complexity**: Stress test memory, computation, and numerical stability

### Reproducibility Guarantees

All benchmarks use:

- Fixed model parameters and synthetic data
- Deterministic initial conditions
- Consistent NUTS configuration across runs
- Controlled random number generation where needed

## Performance Regression Detection

The benchmark suite is designed to detect performance regressions:

- **Absolute thresholds**: Fail if performance drops below acceptable levels
- **Relative comparisons**: Track changes against baseline measurements
- **Memory allocation**: Monitor for unexpected allocation patterns
- **Scaling behavior**: Verify parallel efficiency remains within expected ranges

## Contributing New Benchmarks

When adding benchmarks, follow these principles:

1. **Clear purpose**: Each benchmark should test a specific performance characteristic
2. **Realistic models**: Use representative probabilistic programs, not artificial cases
3. **Actionable results**: Provide insights that help users or developers make decisions
4. **Comprehensive documentation**: Explain the design rationale and expected results
5. **Consistent methodology**: Follow existing patterns for timing and measurement

Example benchmark structure:

```rust
/// Benchmark [specific functionality].
///
/// # Design Rationale
/// Explain why this benchmark is needed and what it measures.
///
/// # Performance Expectations
/// State expected results and what they indicate.
fn bench_specific_feature(c: &mut Criterion) {
    let mut group = c.benchmark_group("feature_name");
    group.sample_size(appropriate_size);

    // Clear, well-documented test cases
    // ...

    group.finish();
}
```

## Troubleshooting Common Issues

### Benchmark Timeouts

If benchmarks run too slowly:

- Reduce sample sizes for expensive operations
- Use `group.sample_size(N)` with smaller N
- Consider shorter warmup periods for complex models

### Inconsistent Results

For unstable measurements:

- Check system load during benchmarking
- Verify models are deterministic
- Increase `group.measurement_time()` for more stable results

### Memory Issues

For high dimensional models:

- Monitor system memory during execution
- Consider reducing maximum dimensions tested
- Use profiling tools to identify allocation hotspots

This benchmark suite provides comprehensive coverage of NUTS performance characteristics while maintaining focus on real-world usability and actionable insights.
