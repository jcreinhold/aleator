# Aleator Profiling Guide

This guide explains how to profile Aleator to identify performance bottlenecks using flamegraphs and stack analysis.

## Philosophy: Profiling vs Benchmarking

This module focuses on **profiling** - answering "WHERE is time spent?" through:

- Flamegraphs showing call stack hierarchies
- Statistical sampling of CPU usage
- Identifying unexpected bottlenecks
- Guiding optimization efforts

For **benchmarking** ("HOW FAST is it?"), see the `benchmarks/` directory.

## Setup

### Prerequisites

1. **Install samply** (v0.13):

   ```bash
   curl --proto '=https' --tlsv1.2 -LsSf https://github.com/mstange/samply/releases/download/samply-v0.13.1/samply-installer.sh | sh
   ```

2. **macOS Setup**: Run once after installation:

   ```bash
   samply setup
   ```

3. **Linux Setup**: Grant perf access:
   ```bash
   echo '-1' | sudo tee /proc/sys/kernel/perf_event_paranoid
   ```

### Build Profile

The workspace includes an optimized `profiling` profile that enables release optimizations with debug symbols:

```toml
[profile.profiling]
debug = true
inherits = "release"
```

## Quick Start

1. **Build profiling binaries**:

   ```bash
   cargo build --profile profiling -p aleator-profiling
   ```

2. **Run quick test to verify setup**:

   ```bash
   samply record ./target/profiling/profile_quick_test
   ```

3. **Profile Metropolis-Hastings MCMC**:
   ```bash
   samply record ./target/profiling/profile_metropolis_hastings
   ```

## Available Profiling Binaries

### Core Profiling Tools

#### `profile_hot_path` (RECOMMENDED STARTING POINT)

Profiles the absolute hot path: MCMC proposal evaluation loop.

- Runs 1M iterations of the core evaluation
- Minimal noise for clean flamegraphs
- Shows Distribution::sample(), log_prob(), and trace overhead
- Best for identifying optimization opportunities

#### `profile_metropolis_hastings`

Profiles the complete MH algorithm with realistic workloads:

- Multiple model complexities to identify scaling issues
- Shows full algorithm overhead including initialization
- Good for understanding end-to-end performance

#### `profile_quick_test`

A minimal profiling binary for testing samply setup. Runs a simple coin flip model with 1000 warmup and 2000 samples.

#### `profile_forward_sampling`

Profiles the forward sampling algorithm with various model complexities and sample sizes.

### Advanced Analysis Tools

#### `profile_comparative`

⚠️ Note: This is more of a benchmark than a profiler. It measures performance
metrics rather than generating focused flamegraphs. Consider moving to benchmarks/
for cleaner separation of concerns.

#### `profile_memory_allocation`

Tracks memory allocation patterns using a custom allocator:

- Allocations per sample
- Total memory usage
- String allocation overhead analysis
- Hierarchical vs simple model comparison

#### `profile_scaling`

Analyzes performance scaling characteristics:

- MCMC scaling with parameter count (1 to 100 parameters)
- Forward sampling scaling with model size
- Distribution complexity impact
- Performance degradation analysis

#### `profile_distribution_sampling`

Raw distribution sampling benchmarks:

- Samples per second for each distribution type
- Log probability calculation performance
- Identifies slowest distributions (Beta)

## Using Samply

### Basic Commands

```bash
# Profile any binary
samply record ./target/profiling/profile_metropolis_hastings

# Profile with cargo run
samply record cargo run --profile profiling --bin profile_metropolis_hastings

# Load existing profile
samply load profile.json
```

### Interpreting Results

When profiling completes, samply will:

1. Automatically open Firefox Profiler in your browser
2. Start a local server for symbol resolution
3. Display an interactive flame graph

Key areas to examine:

- **Flame Graph**: Wider bars indicate more CPU time
- **Call Tree**: Shows function hierarchy with timing
- **Timeline**: Shows sampling over time
- **Source View**: Double-click functions to see line-level sampling

### Performance Hotspots to Look For

1. **Distribution Operations** (usually 40-60% of time):
   - `Distribution::sample` implementations
   - `Distribution::log_prob` calculations
   - RNG state updates in `fastrand`

2. **MCMC Overhead** (20-30%):
   - Trace storage and lookup in HashMaps
   - Context reset between proposals
   - Log probability accumulation

3. **Address System** (10-20%):
   - String allocation if using dynamic addresses
   - HashMap key hashing and comparison
   - Should be ~0% with static addresses

4. **Memory Management**:
   - Unexpected allocations in hot loops
   - Vec reallocations if capacity not set
   - String formatting overhead

## Optimization Workflow

1. **Baseline**: Profile current implementation
2. **Identify**: Find hotspots in flame graph
3. **Optimize**: Apply targeted optimizations
4. **Verify**: Re-profile to confirm improvements

### Common Optimizations

Based on our analysis, key optimizations include:

1. **Inline hot path functions**:

   ```rust
   #[inline]
      fn sample<R: Rng>(&self, rng: &mut R) -> B::Tensor
   ```

2. **Cache distribution objects**:

   ```rust
   use once_cell::sync::OnceCell;
      cached_dist: OnceCell<RandNormal<f64>>
   ```

3. **Pre-allocate collections**:
   ```rust
   let mut chains: Vec<Vec<f64>> = Vec::with_capacity(n);
   ```

## Advanced Profiling

### Custom Profiling Binaries

To create a new profiling binary:

1. Add to `profiling/Cargo.toml`:

   ```toml
   [[bin]]
   name = "profile_my_algorithm"
   path = "src/bin/profile_my_algorithm.rs"
   ```

2. Create the binary with timing and iteration logic
3. Build and profile as usual

### Profile-Guided Optimization

Use samply results to guide optimization efforts:

1. Focus on functions taking >5% of total time
2. Look for unexpected allocations
3. Check for repeated computations
4. Identify cache misses in hot loops

## Text-Based Profiling Options

### 1. Simple Timing Profile

For a quick text-based performance overview without external tools:

```bash
./target/profiling/profile_with_timing
```

This provides:

- Total MCMC runtime
- Phase breakdown (initialization, warmup, sampling)
- Model comparison insights

### 2. Folded Stack Analysis

For detailed function-level analysis:

```bash
# Generate folded stacks using perf (Linux)
./profiling/scripts/profile_to_text.sh ./target/profiling/profile_metropolis_hastings

# Analyze the results
./target/profiling/analyze_profile profiling_results/stacks.folded
```

This provides:

- Top functions by exclusive time (self time)
- Top functions by inclusive time (total time)
- Aleator-specific hotspot analysis
- Percentage breakdown of time spent

### 3. Example Output

```
=== Aleator-Specific Hotspots ===
Distribution sampling:
  Inclusive: 23.4% (5821 samples)
  Exclusive: 8.2% (2041 samples)
    - Distribution::sample: 15.2%
    - Normal::sample: 8.2%

String formatting (addresses):
  Inclusive: 18.7% (4652 samples)
  Exclusive: 12.1% (3011 samples)
    - format!: 12.1%
    - Address::make_address: 6.6%
```

## Tips

- Always use `--profile profiling` for accurate results
- Profile realistic workloads, not micro-benchmarks
- Run multiple times to ensure consistent results
- Save interesting profiles with descriptive names
- Compare before/after profiles when optimizing
- Use text-based profiling for CI/automated analysis

## Troubleshooting

### Firefox Profiler doesn't open

- Check that port 3000 is available
- Try opening http://127.0.0.1:3000 manually
- Ensure Firefox is installed

### No symbols in profile

- Verify debug symbols: `debug = true` in profile
- Check that samply server is running
- Try rebuilding with fresh profile

### Permission errors on Linux

- Run: `echo '-1' | sudo tee /proc/sys/kernel/perf_event_paranoid`
- Or use: `sudo samply record ...`

### macOS code signing issues

- Run `samply setup` once after installation
- This self-signs the binary for process attachment
