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
echo "Hot path (aleator functions and their critical dependencies):"
echo "All aleator functions:"
go tool pprof -text -flat -nodecount=10 -focus="aleator::" "$PROFILE" | tail -n +3

echo ""
echo "Hash computation bottlenecks:"
go tool pprof -text -flat -nodecount=5 -focus="hash" "$PROFILE" | tail -n +3

echo ""
echo "For interactive analysis:"
echo "  go tool pprof -http=:8080 $PROFILE"
