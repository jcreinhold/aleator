#!/bin/bash
# Comprehensive HMC profiling using both pprof-rs (CPU) and dhat-rs (memory)
# Generates complete performance analysis with actionable optimization recommendations

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
BASE_OUTPUT_DIR="${1:-$PROJECT_ROOT/profiling_results}"
CPU_OUTPUT_DIR="$BASE_OUTPUT_DIR/cpu"
MEMORY_OUTPUT_DIR="$BASE_OUTPUT_DIR/memory"

echo "🚀 Aleator HMC Comprehensive Profiling Analysis"
echo "==============================================="
echo "CPU profiling output: $CPU_OUTPUT_DIR"
echo "Memory profiling output: $MEMORY_OUTPUT_DIR"
echo ""

# Ensure output directories exist
mkdir -p "$CPU_OUTPUT_DIR"
mkdir -p "$MEMORY_OUTPUT_DIR"

# Build both profiling binaries
echo "🔨 Building profiling binaries..."
cd "$PROJECT_ROOT/.."
cargo build --profile profiling --bin profile_hmc_pprof --bin profile_hmc_dhat

echo ""
echo "⚡ Phase 1: CPU Profiling with pprof-rs"
echo "========================================"
cd "$CPU_OUTPUT_DIR"
"$PROJECT_ROOT/../target/profiling/profile_hmc_pprof"

echo ""
echo "🧠 Phase 2: Memory Profiling with dhat-rs"
echo "=========================================="
cd "$MEMORY_OUTPUT_DIR"
"$PROJECT_ROOT/../target/profiling/profile_hmc_dhat"

echo ""
echo "📊 Comprehensive Analysis Complete!"
echo "=================================="

# Generate comprehensive analysis report
cat > "$BASE_OUTPUT_DIR/ANALYSIS_REPORT.md" << 'EOF'
# HMC Performance Analysis Report

## Generated Files

### CPU Profiling (pprof-rs)
- **Location**: `cpu/`
- **Protobuf files** (*.pb): For web-based interactive analysis
- **Flamegraph files** (*.svg): For visual CPU hotspot identification

### Memory Profiling (dhat-rs)
- **Location**: `memory/`
- **DHAT JSON files** (dhat-*.json): For heap allocation analysis

## Analysis Instructions

### CPU Analysis with pprof
1. **Interactive Web Interface**:
   ```bash
   pprof -http=:8080 cpu/<model>_profile.pb
   ```
   Then open: http://localhost:8080

2. **Flamegraph Analysis**:
   - Open .svg files in web browser
   - Look for wide blocks (high CPU usage)
   - Focus on functions >5% of total time

### Memory Analysis with DHAT
1. **Web Viewer**:
   - Download: https://nnethercote.github.io/dh_view/dh_view.html
   - Load the dhat-heap.json file

2. **Key Metrics to Track**:
   - Total bytes allocated
   - Peak heap usage
   - Allocation lifetime patterns
   - Memory per sample ratios

## Performance Bottleneck Investigation

### Primary CPU Bottlenecks (Expected)
1. **Gradient Computation**: Burn autodiff operations
2. **Leapfrog Integration**: Numerical integration loops
3. **Parameter Transforms**: Log/logit transforms and Jacobians
4. **Distribution Operations**: log_prob calculations
5. **Backend Operations**: Tensor arithmetic

### Primary Memory Bottlenecks (Expected)
1. **Tensor Allocations**: Burn backend temporary tensors
2. **String Allocation**: Parameter name formatting
3. **Sample Storage**: Result vector growth
4. **Context State**: Execution trace overhead
5. **Transform Storage**: Parameter constraint handling

## Optimization Strategy

### High Impact Optimizations
- [ ] Cache gradient computations across leapfrog steps
- [ ] Optimize parameter addressing (avoid string formatting)
- [ ] Reduce tensor allocations in hot loops
- [ ] Implement gradient checkpointing for memory efficiency

### Medium Impact Optimizations
- [ ] Vectorize distribution operations
- [ ] Optimize transform/untransform operations
- [ ] Reduce context state overhead
- [ ] Improve sample storage efficiency

### Analysis Tools Used
- **pprof-rs v0.15.0**: CPU profiling with sampling
- **dhat-rs v0.3.2**: Heap allocation tracking
- **Burn Autodiff Backend**: For HMC gradient computation
EOF

echo ""
echo "📁 Generated Files Summary:"
echo "==========================="
echo ""
echo "📊 CPU Profiling Results:"
for file in "$CPU_OUTPUT_DIR"/*.pb "$CPU_OUTPUT_DIR"/*.svg; do
    if [ -f "$file" ]; then
        size=$(du -h "$file" | cut -f1)
        echo "  • $(basename "$file") ($size)"
    fi
done

echo ""
echo "🧠 Memory Profiling Results:"
for file in "$MEMORY_OUTPUT_DIR"/dhat-*.json; do
    if [ -f "$file" ]; then
        size=$(du -h "$file" | cut -f1)
        echo "  • $(basename "$file") ($size)"
    fi
done

echo ""
echo "📋 Analysis Report:"
echo "  • ANALYSIS_REPORT.md - Comprehensive analysis guide"

echo ""
echo "🔍 Next Steps:"
echo "=============="
echo "1. 🌐 Web Analysis:"
if command -v pprof >/dev/null 2>&1; then
    echo "   ✅ Run: pprof -http=:8080 $CPU_OUTPUT_DIR/<file>.pb"
else
    echo "   ⚠️  Install pprof: go install github.com/google/pprof@latest"
fi

echo "   📊 Load DHAT files in: https://nnethercote.github.io/dh_view/dh_view.html"

echo ""
echo "2. 🎯 Focus Areas:"
echo "   • CPU functions consuming >10% time"
echo "   • Memory allocations scaling with samples"
echo "   • Repeated computations in hot paths"
echo "   • Transform overhead vs computation ratio"

echo ""
echo "3. 📈 Performance Metrics to Track:"
echo "   • Samples/second throughput"
echo "   • Memory per sample efficiency"
echo "   • Gradient computation bottlenecks"
echo "   • Parameter addressing overhead"

echo ""
echo "✅ Comprehensive profiling analysis saved to: $BASE_OUTPUT_DIR"
echo "🚀 Ready for performance optimization based on profiling data!"
