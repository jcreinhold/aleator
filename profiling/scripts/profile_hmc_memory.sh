#!/bin/bash
# Comprehensive HMC memory allocation profiling using dhat-rs
# Generates DHAT JSON files for detailed memory allocation analysis

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
OUTPUT_DIR="${1:-$PROJECT_ROOT/profiling_results/memory}"

echo "🧠 Aleator HMC Memory Profiling with dhat-rs"
echo "============================================="
echo "Output directory: $OUTPUT_DIR"
echo ""

# Ensure output directory exists
mkdir -p "$OUTPUT_DIR"

# Build the profiling binary with optimizations
echo "🔨 Building memory profiling binary..."
cd "$PROJECT_ROOT/.."
cargo build --profile profiling --bin profile_hmc_dhat

echo ""
echo "🚀 Running HMC memory profiling..."
cd "$OUTPUT_DIR"

# Run the dhat profiling binary
# Note: dhat-heap.json will be created in the current directory
"$PROJECT_ROOT/../target/profiling/profile_hmc_dhat"

echo ""
echo "📊 Memory Profiling Complete!"
echo "============================="

# Check for generated DHAT files
echo ""
echo "📁 Generated Files:"
for file in dhat-*.json; do
    if [ -f "$file" ]; then
        size=$(du -h "$file" | cut -f1)
        records=$(grep -o '"total_lifetimes":[0-9]*' "$file" 2>/dev/null | cut -d: -f2 || echo "unknown")
        echo "  • $file ($size, $records allocation records)"
    fi
done

echo ""
echo "🌐 Analysis Instructions:"
echo "------------------------"

# Check if Firefox is available for DHAT viewer
if command -v firefox >/dev/null 2>&1; then
    echo "✅ Firefox available for DHAT analysis"
else
    echo "⚠️  Firefox recommended for DHAT viewer analysis"
fi

echo ""
echo "🔍 DHAT Web Analysis:"
echo "  1. Download DHAT viewer: https://valgrind.org/downloads/dh_view.html"
echo "  2. Open dh_view.html in Firefox"
echo "  3. Load the dhat-heap.json file"
echo ""
echo "  Or use online viewer:"
echo "  1. Go to: https://nnethercote.github.io/dh_view/dh_view.html"
echo "  2. Load the dhat-heap.json file"

echo ""
echo "🎯 Key Memory Analysis Areas:"
echo "  1. 🔥 Peak heap usage patterns"
echo "  2. 🔥 Tensor allocations from Burn backend"
echo "  3. 🔥 String allocations from parameter addressing"
echo "  4. 🔥 Vector allocations from sample storage"
echo "  5. 🔥 Gradient computation temporary allocations"
echo "  6. 🔥 Context and trace data structures"

echo ""
echo "⚡ Memory Optimization Targets:"
echo "  • Allocations that scale with sample count"
echo "  • Repeated allocations in hot loops"
echo "  • Excessive temporary allocations"
echo "  • Memory not freed between samples"
echo "  • String formatting overhead"

echo ""
echo "📈 Memory Analysis Metrics to Track:"
echo "  • Total bytes allocated during HMC"
echo "  • Peak heap usage"
echo "  • Bytes per sample ratio"
echo "  • Allocation lifetime patterns"
echo "  • Memory fragmentation indicators"

# Generate a simple summary if jq is available
if command -v jq >/dev/null 2>&1; then
    echo ""
    echo "📋 Quick Summary:"
    echo "=================="
    for file in dhat-*.json; do
        if [ -f "$file" ]; then
            echo "📄 $file:"
            total_bytes=$(jq -r '.total_bytes // "unknown"' "$file" 2>/dev/null || echo "unknown")
            total_blocks=$(jq -r '.total_blocks // "unknown"' "$file" 2>/dev/null || echo "unknown")
            max_bytes=$(jq -r '.max_bytes // "unknown"' "$file" 2>/dev/null || echo "unknown")
            max_blocks=$(jq -r '.max_blocks // "unknown"' "$file" 2>/dev/null || echo "unknown")

            echo "  Total allocated: $total_bytes bytes in $total_blocks blocks"
            echo "  Peak heap usage: $max_bytes bytes in $max_blocks blocks"
            echo ""
        fi
    done
else
    echo ""
    echo "💡 Tip: Install jq for automatic JSON summary analysis"
    echo "      brew install jq"
fi

echo ""
echo "✅ Memory profiling analysis saved to: $OUTPUT_DIR"
