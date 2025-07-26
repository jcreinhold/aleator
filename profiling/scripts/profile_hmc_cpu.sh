#!/bin/bash
# Comprehensive HMC CPU profiling using pprof-rs
# Generates protobuf files and flamegraphs for detailed CPU analysis

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
OUTPUT_DIR="${1:-$PROJECT_ROOT/profiling_results/cpu}"

echo "🔥 Aleator HMC CPU Profiling with pprof-rs"
echo "==========================================="
echo "Output directory: $OUTPUT_DIR"
echo ""

# Ensure output directory exists
mkdir -p "$OUTPUT_DIR"

# Build the profiling binary with optimizations
echo "🔨 Building profiling binary..."
cd "$PROJECT_ROOT/.."
cargo build --profile profiling --bin profile_hmc_pprof

echo ""
echo "🚀 Running HMC CPU profiling..."
cd "$OUTPUT_DIR"

# Run the pprof profiling binary
"$PROJECT_ROOT/../target/profiling/profile_hmc_pprof"

echo ""
echo "📊 CPU Profiling Complete!"
echo "=========================="

# List generated files
echo ""
echo "📁 Generated Files:"
for file in *.pb *.svg; do
    if [ -f "$file" ]; then
        size=$(du -h "$file" | cut -f1)
        echo "  • $file ($size)"
    fi
done

echo ""
echo "🌐 Analysis Instructions:"
echo "------------------------"

# Check if pprof is available
if command -v pprof >/dev/null 2>&1; then
    echo "✅ pprof is available for web analysis"
    echo ""
    echo "🔍 Interactive Web Analysis:"
    for pb_file in *.pb; do
        if [ -f "$pb_file" ]; then
            echo "  pprof -http=:8080 $PWD/$pb_file"
        fi
    done
else
    echo "⚠️  pprof not found. Install with: go install github.com/google/pprof@latest"
    echo "   Or use: brew install gperftools"
fi

echo ""
echo "🔥 Flamegraph Analysis:"
echo "  Open .svg files in a web browser"
echo "  Look for wide blocks indicating CPU hotspots"

echo ""
echo "🎯 Key CPU Analysis Areas:"
echo "  1. Gradient computation (autodiff operations)"
echo "  2. Leapfrog integration loops"
echo "  3. Parameter transform overhead"
echo "  4. Distribution log_prob calculations"
echo "  5. Backend tensor operations"
echo "  6. Memory allocation patterns"

echo ""
echo "⚡ CPU Optimization Priorities:"
echo "  • Functions consuming >10% CPU time"
echo "  • Repeated computations in tight loops"
echo "  • Inefficient autodiff operations"
echo "  • Transform/untransform overhead"

echo ""
echo "✅ CPU profiling analysis saved to: $OUTPUT_DIR"
