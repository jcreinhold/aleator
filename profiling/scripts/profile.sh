#!/bin/bash
# Unified profiling script for Aleator
# Generates flamegraphs and protobuf profiles for analysis with pprof

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Default to all profiling targets
TARGETS="${1:-all}"

echo "Aleator Performance Profiling"
echo "============================"
echo ""

# Build profiling binaries
echo "Building profiling binaries..."
cd "$PROJECT_ROOT"
cargo build --profile profiling -p aleator-profiling

# Ensure results directory exists
mkdir -p profiling_results

# Function to run a profiling binary
run_profile() {
    local binary=$1
    local description=$2
    echo ""
    echo "Running: $description"
    echo "-----------------------------------"
    "../target/profiling/$binary"
}

# Run requested profiles
case "$TARGETS" in
    all)
        run_profile profile_hot_path "MCMC Hot Path (core performance bottleneck)"
        run_profile profile_scaling "Large Model Scaling (100+ parameters)"
        run_profile profile_distribution_sampling "Beta Distribution (slowest sampler)"
        run_profile profile_metropolis_hastings "Hierarchical Model MCMC"
        run_profile profile_trace_overhead "Trace Storage Overhead"
        ;;
    hot-path|hot_path)
        run_profile profile_hot_path "MCMC Hot Path"
        ;;
    scaling)
        run_profile profile_scaling "Large Model Scaling"
        ;;
    distribution|dist)
        run_profile profile_distribution_sampling "Beta Distribution Sampling"
        ;;
    mh|metropolis)
        run_profile profile_metropolis_hastings "Metropolis-Hastings"
        ;;
    trace)
        run_profile profile_trace_overhead "Trace Storage Overhead"
        ;;
    quick|test)
        run_profile profile_quick_test "Quick Test"
        ;;
    *)
        echo "Usage: $0 [all|hot-path|scaling|distribution|mh|trace|quick]"
        exit 1
        ;;
esac

echo ""
echo "Profiling complete!"
echo ""
echo "Results saved to: profiling_results/"
echo ""
echo "To analyze with pprof:"
echo "  go tool pprof -http=:8080 profiling_results/<name>.pb"
echo ""
echo "To view flamegraphs:"
echo "  open profiling_results/<name>_flamegraph.svg"
