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
        run_profile profile_metropolis_hastings "Hierarchical Model MCMC"
        run_profile profile_smc "Sequential Monte Carlo"
        run_profile profile_delta_optimization "Delta Trace Optimization"
        run_profile profile_collapsed_sampling "Collapsed Sampling"
        run_profile profile_inplace_replay "In-place Replay"
        ;;
    hot-path|hot_path)
        run_profile profile_hot_path "MCMC Hot Path"
        ;;
    scaling)
        run_profile profile_scaling "Large Model Scaling"
        ;;
    mh|metropolis)
        run_profile profile_metropolis_hastings "Metropolis-Hastings"
        ;;
    smc)
        run_profile profile_smc "Sequential Monte Carlo"
        ;;
    delta)
        run_profile profile_delta_optimization "Delta Trace Optimization"
        ;;
    collapsed)
        run_profile profile_collapsed_sampling "Collapsed Sampling"
        ;;
    replay)
        run_profile profile_inplace_replay "In-place Replay"
        ;;
    quick|test)
        run_profile profile_quick_test "Quick Test"
        ;;
    *)
        echo "Usage: $0 [all|hot-path|scaling|mh|smc|delta|collapsed|replay|quick]"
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
