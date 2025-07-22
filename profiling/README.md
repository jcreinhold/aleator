# Aleator Profiling

Performance profiling suite for the Aleator probabilistic programming library.

## Quick Start

```bash
# Build profiling binaries
cargo build --profile profiling -p aleator-profiling

# Profile Metropolis-Hastings MCMC
samply record ./target/profiling/profile_metropolis_hastings

# Quick test to verify setup
samply record ./target/profiling/profile_quick_test
```

## What's Here

- `src/bin/` - Profiling binaries for different algorithms
- `scripts/` - Helper scripts for profiling workflows
- `PROFILING.md` - Detailed profiling guide

## Key Findings

Our profiling has identified several optimization opportunities:

1. **Distribution caching**: ~10-15% speedup by caching distribution objects
2. **Inline annotations**: ~5-10% speedup on hot path functions
3. **Pre-allocation**: ~2-5% speedup in result processing
4. **Address interning**: ~10-15% speedup for hierarchical models (in progress)

## Firefox Profiler

Samply uses Firefox Profiler for visualization. After running `samply record`, it will:

- Open Firefox automatically with the profile
- Start a local server for symbol resolution
- Show interactive flame graphs and timelines

Double-click any function in the profiler to see line-level sampling data!
