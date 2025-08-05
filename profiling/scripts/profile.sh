#!/bin/bash
# Unified profiling script for Aleator with performance engineering optimizations
# Generates flamegraphs and protobuf profiles for analysis with pprof
#
# Performance engineering features:
# - Native CPU optimization (target-cpu=native)
# - Link-time optimization (LTO)
# - Build verification and timing
# - Comprehensive MH variant coverage
# - Organized profiling categories

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Default to all profiling targets
TARGETS="${1:-all}"

echo "Aleator Performance Profiling (Optimized Build)"
echo "==============================================="
echo "Building with: target-cpu=native, LTO, optimization level 3"
echo ""

# Performance engineering: Optimized build with native CPU features
echo "Building profiling binaries with performance optimizations..."
cd "$PROJECT_ROOT"

# Set environment variables for maximum performance
# Note: lld not available on macOS, use default linker
if [[ "$OSTYPE" == "darwin"* ]]; then
    echo ""
    #export RUSTFLAGS="-C target-cpu=native"
else
    export RUSTFLAGS="-C target-cpu=native -C link-arg=-fuse-ld=lld"
fi

# Build with performance optimizations
echo "Compiling with native CPU optimizations and LTO..."
time cargo build --profile profiling -p aleator-profiling

# Verify build succeeded
if [ $? -ne 0 ]; then
    echo "❌ Build failed. Cannot proceed with profiling."
    exit 1
fi

echo "✓ Optimized build completed successfully"

# Ensure results directory exists
mkdir -p profiling_results

# Function to run a profiling binary with performance validation
run_profile() {
    local binary=$1
    local description=$2
    local category=$3

    echo ""
    echo "[$category] Running: $description"
    echo "-----------------------------------"

    # Verify binary exists
    if [ ! -x "../target/profiling/$binary" ]; then
        echo "❌ Binary not found: ../target/profiling/$binary"
        return 1
    fi

    # Run with timing
    echo "Starting profiling: $binary"
    time "../target/profiling/$binary"

    if [ $? -eq 0 ]; then
        echo "✓ Profiling completed successfully: $description"
    else
        echo "❌ Profiling failed: $description"
        return 1
    fi
}

# Run requested profiles with organized categories
case "$TARGETS" in
    all)
        echo "Running comprehensive profiling suite..."
        echo "======================================="

        # Metropolis-Hastings Variants (Core Algorithms)
        echo ""
        echo "=== METROPOLIS-HASTINGS ALGORITHM VARIANTS ==="
        run_profile profile_metropolis_hastings "Standard Random Scan MH (Baseline)" "MH-CORE"
        run_profile profile_adaptive_ram "Adaptive Multivariate MH (RAM)" "MH-ADAPTIVE"
        run_profile profile_auto_tuned "Auto-tuned Adaptive MH (Full Automation)" "MH-AUTO"
        run_profile profile_comparative "Comparative MH Analysis (All Variants)" "MH-COMPARISON"

        # Core Performance Infrastructure
        echo ""
        echo "=== CORE PERFORMANCE INFRASTRUCTURE ==="
        run_profile profile_hot_path "MCMC Hot Path (Core Bottlenecks)" "CORE"
        run_profile profile_scaling "Large Model Scaling (100+ parameters)" "SCALING"

        # Alternative Inference Methods
        echo ""
        echo "=== ALTERNATIVE INFERENCE METHODS ==="
        run_profile profile_smc "Sequential Monte Carlo" "SMC"

        # Autodiff Systems
        echo ""
        echo "=== AUTODIFF SYSTEMS ==="
        run_profile profile_tape_autodiff_simple "Tape-based Autodiff" "AUTODIFF"
        run_profile profile_invisible_autodiff_simple "Invisible JIT Autodiff" "AUTODIFF"
        run_profile profile_autodiff_comparison_simple "Autodiff Comparison" "AUTODIFF"

        # NUTS with Autodiff Integration
        echo ""
        echo "=== NUTS WITH AUTODIFF ==="
        run_profile profile_nuts_tape_simple "NUTS with Tape-based Autodiff" "NUTS"
        run_profile profile_nuts_invisible_simple "NUTS with Invisible Autodiff" "NUTS"

        # Implementation Optimizations
        echo ""
        echo "=== IMPLEMENTATION OPTIMIZATIONS ==="
        run_profile profile_delta_optimization "Delta Trace Optimization" "OPTIMIZATION"
        run_profile profile_collapsed_sampling "Collapsed Sampling" "OPTIMIZATION"
        run_profile profile_inplace_replay "In-place Replay" "OPTIMIZATION"

        # Memory Analysis
        echo ""
        echo "=== MEMORY ALLOCATION ANALYSIS ==="
        run_profile profile_memory_allocation "Memory Usage Comparison (All Variants)" "MEMORY"

        # Statistical Analysis
        echo ""
        echo "=== STATISTICAL SIGNIFICANCE TESTING ==="
        run_profile profile_statistical_significance "Statistical Significance Analysis (All Variants)" "STATISTICS"
        ;;

    # Metropolis-Hastings specific categories
    mh-all|mh_all)
        echo "Running all Metropolis-Hastings variants..."
        run_profile profile_metropolis_hastings "Standard Random Scan MH" "MH-CORE"
        run_profile profile_adaptive_ram "Adaptive Multivariate MH (RAM)" "MH-ADAPTIVE"
        run_profile profile_auto_tuned "Auto-tuned Adaptive MH" "MH-AUTO"
        run_profile profile_comparative "Comparative MH Analysis" "MH-COMPARISON"
        ;;
    mh-standard|mh_standard)
        run_profile profile_metropolis_hastings "Standard Random Scan MH" "MH-CORE"
        ;;
    mh-adaptive|mh_adaptive)
        run_profile profile_adaptive_ram "Adaptive Multivariate MH (RAM)" "MH-ADAPTIVE"
        ;;
    mh-auto|mh_auto)
        run_profile profile_auto_tuned "Auto-tuned Adaptive MH" "MH-AUTO"
        ;;
    mh-comparative|mh_comparative)
        run_profile profile_comparative "Comparative MH Analysis" "MH-COMPARISON"
        ;;

    # Legacy single targets (maintained for compatibility)
    hot-path|hot_path)
        run_profile profile_hot_path "MCMC Hot Path" "CORE"
        ;;
    scaling)
        run_profile profile_scaling "Large Model Scaling" "SCALING"
        ;;
    mh|metropolis)
        run_profile profile_metropolis_hastings "Standard Metropolis-Hastings" "MH-CORE"
        ;;
    smc)
        run_profile profile_smc "Sequential Monte Carlo" "SMC"
        ;;

    # Autodiff profiling targets
    autodiff|autodiff-all)
        echo "Running all autodiff profiling targets..."
        run_profile profile_tape_autodiff_simple "Tape-based Autodiff (Simple)" "AUTODIFF"
        run_profile profile_invisible_autodiff_simple "Invisible Autodiff (Simple)" "AUTODIFF"
        run_profile profile_autodiff_comparison_simple "Autodiff Comparison (Simplified)" "AUTODIFF"
        ;;
    autodiff-tape|tape)
        run_profile profile_tape_autodiff_simple "Tape-based Autodiff" "AUTODIFF"
        ;;
    autodiff-invisible|invisible)
        run_profile profile_invisible_autodiff_simple "Invisible JIT Autodiff" "AUTODIFF"
        ;;
    autodiff-comparison|autodiff-compare)
        run_profile profile_autodiff_comparison_simple "Autodiff Comparison" "AUTODIFF"
        ;;

    # NUTS profiling targets
    nuts|nuts-all)
        echo "Running all NUTS profiling targets..."
        run_profile profile_nuts_tape_simple "NUTS with Tape-based Autodiff" "NUTS"
        run_profile profile_nuts_invisible_simple "NUTS with Invisible Autodiff" "NUTS"
        ;;
    nuts-tape)
        run_profile profile_nuts_tape_simple "NUTS with Tape-based Autodiff" "NUTS"
        ;;
    nuts-invisible)
        run_profile profile_nuts_invisible_simple "NUTS with Invisible Autodiff" "NUTS"
        ;;

    delta)
        run_profile profile_delta_optimization "Delta Trace Optimization" "OPTIMIZATION"
        ;;
    collapsed)
        run_profile profile_collapsed_sampling "Collapsed Sampling" "OPTIMIZATION"
        ;;
    replay)
        run_profile profile_inplace_replay "In-place Replay" "OPTIMIZATION"
        ;;
    memory|memory-allocation)
        run_profile profile_memory_allocation "Memory Allocation Analysis" "MEMORY"
        ;;
    stats|statistical|significance)
        run_profile profile_statistical_significance "Statistical Significance Testing" "STATISTICS"
        ;;
    quick|test)
        run_profile profile_quick_test "Quick Test" "TEST"
        ;;
    *)
        echo "Usage: $0 [TARGET]"
        echo ""
        echo "Available targets:"
        echo ""
        echo "  Comprehensive:"
        echo "    all                    - Run all profiling targets"
        echo ""
        echo "  Metropolis-Hastings Variants:"
        echo "    mh-all                 - All MH variants"
        echo "    mh-standard            - Standard random scan MH (baseline)"
        echo "    mh-adaptive            - Adaptive multivariate MH (RAM)"
        echo "    mh-auto                - Auto-tuned adaptive MH"
        echo "    mh-comparative         - Comparative analysis of all variants"
        echo ""
        echo "  Core Infrastructure:"
        echo "    hot-path               - MCMC hot path analysis"
        echo "    scaling                - Large model scaling"
        echo ""
        echo "  Alternative Methods:"
        echo "    smc                    - Sequential Monte Carlo"
        echo ""
        echo "  Autodiff Systems:"
        echo "    autodiff               - All autodiff profiling targets"
        echo "    autodiff-tape          - Tape-based autodiff only"
        echo "    autodiff-invisible     - Invisible JIT autodiff only"
        echo "    autodiff-comparison    - Direct comparison of both systems"
        echo ""
        echo "  Implementation:"
        echo "    delta                  - Delta trace optimization"
        echo "    collapsed              - Collapsed sampling"
        echo "    replay                 - In-place replay"
        echo ""
        echo "  Analysis & Testing:"
        echo "    memory                 - Memory allocation profiling (all variants)"
        echo "    stats                  - Statistical significance testing (rigorous)"
        echo "    quick                  - Quick validation test"
        echo ""
        exit 1
        ;;
esac

echo ""
echo "🎯 Profiling Complete! 🎯"
echo "========================="
echo ""
echo "Results saved to: profiling_results/"
echo ""
echo "Performance Analysis Workflow:"
echo "-----------------------------"
echo ""
echo "1. Quick Visual Analysis (Flamegraphs):"
echo "   open profiling_results/*_flamegraph.svg"
echo ""
echo "2. Interactive Analysis (pprof):"
echo "   go tool pprof -http=:8080 profiling_results/<name>.pb"
echo ""
echo "3. Comparative Analysis (MH variants):"
echo "   # View comparative analysis report"
echo "   cat profiling_results/comparative_analysis.txt"
echo ""
echo "4. Text-based Reports:"
echo "   cat profiling_results/*_analysis.txt"
echo "   cat profiling_results/*_cumulative.txt"
echo "   cat profiling_results/*_flat.txt"
echo ""
echo "Performance Engineering Focus Areas:"
echo "-----------------------------------"
echo "• Standard MH: Baseline performance, address system, core MCMC loop"
echo "• Adaptive RAM: Linear algebra overhead, covariance adaptation costs"
echo "• Auto-tuned: Pilot run efficiency, dual averaging, automation overhead"
echo "• Comparative: Cost-benefit analysis, when to use each variant"
echo ""
echo "Key Metrics to Monitor:"
echo "---------------------"
echo "• Iterations per second (computational efficiency)"
echo "• ESS per second (statistical efficiency)"
echo "• Acceptance rates (convergence quality)"
echo "• Memory allocation patterns (scalability)"
echo ""
echo "Next Steps:"
echo "----------"
echo "1. Identify bottlenecks in flamegraphs"
echo "2. Compare adaptive vs standard efficiency"
echo "3. Optimize critical paths found in analysis"
echo "4. Re-run comparative profiling to measure improvements"
