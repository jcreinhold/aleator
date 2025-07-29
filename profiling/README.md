# Aleator Profiling

Focused profiling tools for identifying performance bottlenecks in Aleator using pprof-rs with system-optimized sampling rates, and tracy for nanosecond-precision profiling of ultra-optimized operations.

## Profiling vs Benchmarking

- **Profiling** (this module): WHERE is time spent? Generates flamegraphs to identify bottlenecks.
- **Benchmarking** (`benchmarks/`): HOW FAST is it? Measures latency, throughput, and compares with other libraries.

## Setup

### Traditional Profiling (pprof)

```bash
# First-time setup: tune sampling rate for your system
./scripts/setup_profiling.sh

# This will:
# 1. Build profiling binaries
# 2. Find optimal sampling frequency (removes profiler overhead)
# 3. Create profiling_config.toml with optimized settings
```

### Tracy Profiling (Nanosecond Precision)

```bash
# Build with tracy support
cargo build --features tracy --release

# Download Tracy GUI from: https://github.com/wolfpld/tracy/releases
# See TRACY_GUIDE.md for detailed instructions
```

## Quick Start

```bash
# Profile all targets with optimized settings
./scripts/profile.sh all

# Profile specific target
./scripts/profile.sh hot-path

# Available targets: all, hot-path, scaling, distribution, mh, trace, quick
```

## Profiling Targets

### pprof Binaries (Sampling-based)

Each binary focuses on a specific bottleneck:

1. **profile_hot_path**: Core MCMC proposal evaluation (1M iterations)
2. **profile_trace_overhead**: HashMap scaling with parameter count (100 params, 100K iterations)
3. **profile_distribution_sampling**: Beta distribution bottlenecks (10M samples)
4. **profile_metropolis_hastings**: Hierarchical model complexity (11K iterations)
5. **profile_scaling**: Large model stress test (100 params, 1000 variables)

### Tracy Binaries (Instrumentation-based)

For operations too fast for sampling profilers (6-20ns):

1. **profile_tracy_mcmc**: Complete MCMC instrumentation with nanosecond precision
2. **profile_tracy_comparison**: Side-by-side comparison showing why tracy is necessary

## Analyzing Results

Each profiling run generates three files in `profiling_results/`:

1. **`*_flamegraph.svg`**: Visual call stack (open in browser)
2. **`*.pb`**: Protobuf for `go tool pprof` analysis
3. **`*_stacks.txt`**: Debug output of stack traces

### Using pprof

```bash
# Interactive web UI
go tool pprof -http=:8080 profiling_results/hot_path.pb

# Text-based analysis
go tool pprof -text profiling_results/hot_path.pb
go tool pprof -top profiling_results/hot_path.pb
go tool pprof -list='aleator' profiling_results/hot_path.pb
```

### Expected Profile

A well-optimized Aleator profile should show:

- 40-60% in distribution operations (sample/log_prob)
- 20-30% in MCMC bookkeeping (trace, context)
- <5% in address system
- <5% in memory allocation

## Sampling Rate Optimization

The profiling system automatically finds the optimal sampling frequency for your system:

- **Too high**: Profiler overhead dominates measurements
- **Too low**: Miss important stack traces
- **Optimal**: Maximizes stack diversity while minimizing contamination

```bash
# Re-tune if system changes (new hardware, OS updates)
./target/profiling/tune_sampling_rate

# View current configuration
cat profiling_config.toml
```

The tuning process tests frequencies from 10Hz to 5kHz, measuring overhead and profiler contamination to find the sweet spot.

## Performance Engineering Best Practices

### What Makes Good Profiling

1. **Single Focus**: Each binary targets ONE specific bottleneck
2. **Long Runtime**: Millions of iterations for statistical significance
3. **Minimal Variation**: Same workload repeated to reduce flamegraph noise
4. **No Output During Profiling**: Print only before/after to avoid syscall overhead

### Reading Flamegraphs

When analyzing results:

- **Width = Time**: Wider bars consume more CPU cycles
- **Height = Call Depth**: Deep stacks may indicate inefficiency
- **Look for Patterns**: Repeated allocations, unexpected functions
- **Compare Before/After**: Profile impact of optimizations

## The Profiler Contamination Crisis

After delta optimization, Aleator operations complete in 6-20ns—too fast for sampling profilers:

- **Problem**: 0 samples captured at any reasonable sampling rate
- **Root Cause**: Operations complete between sampling interrupts
- **Solution**: Tracy instrumentation for nanosecond-precision profiling

See `profiling_results/comprehensive_profiling_analysis.md` for detailed analysis.

## Strategic Value

This module enables data-driven optimization by:

- Proving WHERE time is actually spent (not guessing)
- Validating optimization impact with before/after profiles
- Identifying unexpected bottlenecks before production
- Demonstrating professional performance engineering practices
- Measuring nanosecond-scale operations with tracy
