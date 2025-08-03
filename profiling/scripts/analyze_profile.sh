#!/bin/bash
# Generate text-based stack count reports from pprof protobuf files

set -e

PROFILE="${1:-profiling_results/hot_path.pb}"
OUTPUT_DIR="profiling_results"

if [ ! -f "$PROFILE" ]; then
    echo "Error: Profile file not found: $PROFILE"
    echo "Usage: $0 [profile.pb]"
    exit 1
fi

# Extract base name without extension
BASE=$(basename "$PROFILE" .pb)

echo "Analyzing profile: $PROFILE"
echo "================================"

# Check if go tool pprof is available
if ! command -v go &> /dev/null; then
    echo "Error: go tool pprof not found. Please install Go."
    exit 1
fi

# Generate text-based reports
echo ""
echo "Generating stack count report..."
go tool pprof -text -cum -nodecount=30 "$PROFILE" > "$OUTPUT_DIR/${BASE}_cumulative.txt"
echo "✓ Cumulative report: $OUTPUT_DIR/${BASE}_cumulative.txt"

echo ""
echo "Generating flat profile..."
go tool pprof -text -flat -nodecount=30 "$PROFILE" > "$OUTPUT_DIR/${BASE}_flat.txt"
echo "✓ Flat profile: $OUTPUT_DIR/${BASE}_flat.txt"

echo ""
echo "Generating call tree..."
go tool pprof -tree -nodecount=20 "$PROFILE" > "$OUTPUT_DIR/${BASE}_tree.txt"
echo "✓ Call tree: $OUTPUT_DIR/${BASE}_tree.txt"

echo ""
echo "Performance Analysis Summary:"
echo "============================"
echo ""

# Detect profile type from filename for targeted analysis
if [[ "$BASE" == *"adaptive"* ]]; then
    echo "🔧 ADAPTIVE MH ANALYSIS:"
    echo "Linear algebra (nalgebra) overhead:"
    go tool pprof -text -flat -nodecount=5 -focus="nalgebra" "$PROFILE" | tail -n +3
    echo ""
    echo "Covariance adaptation costs:"
    go tool pprof -text -flat -nodecount=5 -focus="adapt|covar" "$PROFILE" | tail -n +3
    echo ""
elif [[ "$BASE" == *"auto"* ]]; then
    echo "🤖 AUTO-TUNED MH ANALYSIS:"
    echo "Auto-tuning overhead:"
    go tool pprof -text -flat -nodecount=5 -focus="tune|pilot|adapt" "$PROFILE" | tail -n +3
    echo ""
    echo "Dual averaging costs:"
    go tool pprof -text -flat -nodecount=5 -focus="dual|average" "$PROFILE" | tail -n +3
    echo ""
elif [[ "$BASE" == *"comparative"* ]]; then
    echo "📊 COMPARATIVE ANALYSIS:"
    echo "Combined profile of all MH variants - see comparative_analysis.txt for detailed comparison"
    echo ""
elif [[ "$BASE" == *"standard"* ]] || [[ "$BASE" == *"metropolis"* ]]; then
    echo "📏 STANDARD MH ANALYSIS:"
    echo "Core MCMC loop efficiency:"
    go tool pprof -text -flat -nodecount=5 -focus="sample_chain|metropolis" "$PROFILE" | tail -n +3
    echo ""
fi

echo "🎯 ALL PROFILES - Core aleator functions:"
go tool pprof -text -flat -nodecount=10 -focus="aleator::" "$PROFILE" | tail -n +3

echo ""
echo "🏃 Address system performance:"
go tool pprof -text -flat -nodecount=5 -focus="auto|address" "$PROFILE" | tail -n +3

echo ""
echo "🧮 Distribution operations:"
go tool pprof -text -flat -nodecount=5 -focus="normal|gamma|beta|log_prob" "$PROFILE" | tail -n +3

echo ""
echo "🗂️ Memory allocation patterns:"
go tool pprof -text -flat -nodecount=5 -focus="alloc|vec|hash" "$PROFILE" | tail -n +3

echo ""
echo "For interactive analysis:"
echo "  go tool pprof -http=:8080 $PROFILE"
echo ""
echo "For specific function analysis:"
echo "  go tool pprof -http=:8080 -focus='function_name' $PROFILE"
