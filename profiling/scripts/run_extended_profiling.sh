#!/bin/bash

# Extended profiling runner script
# This script demonstrates how to run the extended profilers for better sampling coverage

set -e

echo "Extended Profiling Suite for Aleator"
echo "===================================="
echo

# Create results directory if it doesn't exist
mkdir -p profiling_results

# Function to run a profiler and check results
run_profiler() {
    local name=$1
    local binary=$2

    echo "Running $name..."
    echo "----------------------------------------"

    if cargo run --bin "$binary" --release; then
        echo "✓ $name completed successfully"
        echo
    else
        echo "✗ $name failed"
        return 1
    fi
}

# Run extended hot path profiling
echo "1. Extended Hot Path Profiling"
echo "   This runs millions of iterations to capture comprehensive performance data"
echo "   beyond setup/teardown phases."
echo
run_profiler "Extended Hot Path" "profile_hot_path_extended"

# Run extended collapsed sampling profiling
echo "2. Extended Collapsed Sampling Profiling"
echo "   This compares exact vs proposal sampling with extensive MCMC runs"
echo "   to identify performance differences."
echo
run_profiler "Extended Collapsed Sampling" "profile_collapsed_extended"

# Summary
echo "Profiling Results"
echo "================="
echo
echo "Flamegraphs generated:"
ls -la profiling_results/*.svg 2>/dev/null || echo "No SVG files found"
echo
echo "Profile data files:"
ls -la profiling_results/*.pb 2>/dev/null || echo "No protobuf files found"
echo
echo "To analyze the results interactively:"
echo "  go tool pprof -http=:8080 profiling_results/<profile>.pb"
echo
echo "Key insights to look for:"
echo "  - In hot_path_extended: Look for distribution operations dominating"
echo "  - In collapsed_extended: Compare exact vs proposal sampling paths"
echo "  - Check for unexpected allocations or address interning overhead"
