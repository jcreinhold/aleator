# Profiling Scripts

This directory contains scripts for profiling Aleator's performance using various tools.

## Available Scripts

### `setup_profiling.sh`

Initial setup script that:

- Checks for required tools (Go for pprof analysis)
- Builds profiling binaries
- Runs sampling rate tuning if needed
- Creates results directory

**Usage:**

```bash
./scripts/setup_profiling.sh
```

### `profile.sh`

Main profiling script that runs various profiling targets and generates flamegraphs.

**Usage:**

```bash
# Run all profiling targets
./scripts/profile.sh all

# Run specific target
./scripts/profile.sh hot-path
./scripts/profile.sh mh
./scripts/profile.sh smc
```

**Available targets:**

- `all` - Run all profiling targets
- `hot-path` - MCMC hot path (core performance bottleneck)
- `scaling` - Large model scaling (100+ parameters)
- `mh` - Metropolis-Hastings hierarchical model
- `smc` - Sequential Monte Carlo
- `delta` - Delta trace optimization
- `collapsed` - Collapsed sampling
- `replay` - In-place replay
- `quick` - Quick test for verification

### `analyze_profile.sh`

Generates text-based analysis reports from pprof protobuf files.

**Usage:**

```bash
# Analyze default hot path profile
./scripts/analyze_profile.sh

# Analyze specific profile
./scripts/analyze_profile.sh profiling_results/smc.pb
```

**Generates:**

- Cumulative stack report
- Flat profile
- Call tree
- Aleator-specific function analysis
- Hash computation bottleneck analysis

### `profile_with_samply.sh`

Uses samply (Firefox Profiler) for interactive profiling visualization.

**Usage:**

```bash
./scripts/profile_with_samply.sh
```

**Note:** Requires samply to be installed (`cargo install samply`).

## Workflow

1. **Initial Setup**:

   ```bash
   ./scripts/setup_profiling.sh
   ```

2. **Run Profiling**:

   ```bash
   # Profile specific component
   ./scripts/profile.sh hot-path

   # Or profile everything
   ./scripts/profile.sh all
   ```

3. **Analyze Results**:

   ```bash
   # Generate text reports
   ./scripts/analyze_profile.sh profiling_results/hot_path.pb

   # Or view interactively
   go tool pprof -http=:8080 profiling_results/hot_path.pb
   ```

4. **Alternative: Use Samply**:
   ```bash
   ./scripts/profile_with_samply.sh
   ```

## Output Files

All profiling results are saved to `profiling_results/`:

- `*.pb` - pprof protobuf files
- `*_flamegraph.svg` - Flamegraph visualizations
- `*_cumulative.txt` - Cumulative stack reports
- `*_flat.txt` - Flat profile reports
- `*_tree.txt` - Call tree reports

## Requirements

- **Rust**: With profiling build profile configured
- **Go**: For pprof analysis (`go tool pprof`)
- **samply** (optional): For Firefox Profiler integration

## Tips

1. Always run `setup_profiling.sh` first to ensure proper configuration
2. Use `quick` target to verify setup before running longer profiles
3. The sampling rate tuning finds optimal settings for your specific system
4. Flamegraphs are best viewed in a web browser (SVG format)
5. For interactive exploration, use `go tool pprof -http=:8080 <profile.pb>`
