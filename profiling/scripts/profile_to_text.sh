#!/bin/bash
# Generate text-based profiling reports using perf and inferno

set -e

BINARY_PATH="${1:-./target/profiling/profile_metropolis_hastings}"
OUTPUT_DIR="${2:-./profiling_results}"

if [ ! -f "$BINARY_PATH" ]; then
    echo "Error: Binary not found at $BINARY_PATH"
    echo "Usage: $0 [binary_path] [output_dir]"
    exit 1
fi

echo "Setting up profiling output directory..."
mkdir -p "$OUTPUT_DIR"

echo "Recording performance data with perf..."
# Record with call graph information
perf record -g --call-graph dwarf -o "$OUTPUT_DIR/perf.data" "$BINARY_PATH"

echo "Converting to folded stack format..."
# Convert perf data to folded format
perf script -i "$OUTPUT_DIR/perf.data" | \
    inferno-collapse-perf > "$OUTPUT_DIR/stacks.folded"

echo "Generating flame graph SVG..."
# Also generate a flamegraph for visual inspection
cat "$OUTPUT_DIR/stacks.folded" | \
    inferno-flamegraph > "$OUTPUT_DIR/flamegraph.svg"

echo "Creating text summary report..."
# Create a simple text report of top functions
echo "=== Top 20 Functions by Sample Count ===" > "$OUTPUT_DIR/summary.txt"
echo "" >> "$OUTPUT_DIR/summary.txt"

# Sort and aggregate the folded stacks
awk '{
    # Split on last space to get count
    n = split($0, parts, " ")
    count = parts[n]
    # Get everything except the count
    stack = substr($0, 1, length($0) - length(parts[n]) - 1)
    # Split stack into frames
    split(stack, frames, ";")
    # Count samples per function
    for (i in frames) {
        if (frames[i] != "") {
            func_counts[frames[i]] += count
        }
    }
}
END {
    # Sort and print top functions
    for (func in func_counts) {
        print func_counts[func] " " func
    }
}' "$OUTPUT_DIR/stacks.folded" | \
    sort -rn | \
    head -20 >> "$OUTPUT_DIR/summary.txt"

echo ""
echo "Profiling complete! Results saved to: $OUTPUT_DIR"
echo "- stacks.folded: Raw folded stack data (parseable)"
echo "- flamegraph.svg: Visual flame graph"
echo "- summary.txt: Top functions by sample count"
echo "- perf.data: Raw perf recording"
