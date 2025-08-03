#!/bin/bash
# Enhanced samply profiling script for Aleator MH variants
# Provides high-quality profiling with Firefox Profiler integration

set -e

TARGET="${1:-quick}"

echo "Aleator Samply Profiling"
echo "========================"
echo "Target: $TARGET"
echo "The Firefox Profiler will open automatically when profiling completes."
echo "Press Ctrl+C to stop the local server after viewing the profile."
echo ""

# Ensure profiling binaries are built with optimizations
echo "Building optimized profiling binaries..."
export RUSTFLAGS="-C target-cpu=native"
cargo build --profile profiling -p aleator-profiling

# Verify binary exists before running
verify_and_run() {
    local binary=$1
    local description=$2
    
    if [ ! -x "./target/profiling/$binary" ]; then
        echo "❌ Binary not found: ./target/profiling/$binary"
        echo "Run 'cargo build --profile profiling -p aleator-profiling' first"
        exit 1
    fi
    
    echo "Starting samply profiling: $description"
    echo "Binary: $binary"
    echo ""
    
    samply record "./target/profiling/$binary"
}

# Run requested target with samply
case "$TARGET" in
    quick|test)
        verify_and_run profile_quick_test "Quick Test (Baseline)"
        ;;
    mh-standard|standard)
        verify_and_run profile_metropolis_hastings "Standard Random Scan MH"
        ;;
    mh-adaptive|adaptive)
        verify_and_run profile_adaptive_ram "Adaptive Multivariate MH (RAM)"
        ;;
    mh-auto|auto)
        verify_and_run profile_auto_tuned "Auto-tuned Adaptive MH"
        ;;
    mh-comparative|comparative)
        verify_and_run profile_comparative "Comparative MH Analysis"
        ;;
    hot-path|hot)
        verify_and_run profile_hot_path "MCMC Hot Path"
        ;;
    scaling)
        verify_and_run profile_scaling "Large Model Scaling"
        ;;
    smc)
        verify_and_run profile_smc "Sequential Monte Carlo"
        ;;
    memory|memory-allocation)
        verify_and_run profile_memory_allocation "Memory Allocation Analysis"
        ;;
    *)
        echo "Usage: $0 [TARGET]"
        echo ""
        echo "Available targets:"
        echo "  quick              - Quick test (default)"
        echo "  mh-standard        - Standard random scan MH"
        echo "  mh-adaptive        - Adaptive multivariate MH (RAM)"
        echo "  mh-auto            - Auto-tuned adaptive MH"
        echo "  mh-comparative     - Comparative MH analysis"
        echo "  hot-path           - MCMC hot path analysis"
        echo "  scaling            - Large model scaling"
        echo "  smc                - Sequential Monte Carlo"
        echo "  memory             - Memory allocation profiling"
        echo ""
        echo "Note: samply provides high-quality browser-based profiling"
        echo "Alternative: Use './scripts/profile.sh' for pprof-based profiling"
        exit 1
        ;;
esac
