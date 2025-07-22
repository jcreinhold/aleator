#!/bin/bash
# Simple profiling using cargo-flamegraph (if available)
# This generates both flamegraph and captures the folded format

set -e

BINARY="${1:-profile_metropolis_hastings}"
OUTPUT_DIR="${2:-./profiling_results}"

echo "Creating output directory..."
mkdir -p "$OUTPUT_DIR"

# Check if cargo-flamegraph is installed
if ! command -v cargo-flamegraph &> /dev/null; then
    echo "cargo-flamegraph not found. Installing..."
    cargo install flamegraph
fi

echo "Profiling $BINARY..."

# Run flamegraph and capture the intermediate folded output
cd ../  # Go to workspace root
CARGO_PROFILE_RELEASE_DEBUG=true cargo flamegraph \
    --profile profiling \
    --bin "$BINARY" \
    -o "$OUTPUT_DIR/flamegraph.svg" \
    --verbose 2>&1 | tee "$OUTPUT_DIR/flamegraph.log"

# The folded stacks are usually in a temp file, try to find it
FOLDED_FILE=$(find /tmp -name "*.folded" -mmin -5 2>/dev/null | head -1)

if [ -n "$FOLDED_FILE" ] && [ -f "$FOLDED_FILE" ]; then
    echo "Found folded stacks, copying..."
    cp "$FOLDED_FILE" "$OUTPUT_DIR/stacks.folded"
else
    echo "Warning: Could not find folded stack file"
fi

echo ""
echo "Profiling complete!"
echo "Flamegraph: $OUTPUT_DIR/flamegraph.svg"
if [ -f "$OUTPUT_DIR/stacks.folded" ]; then
    echo "Folded stacks: $OUTPUT_DIR/stacks.folded"
    echo ""
    echo "To analyze the results:"
    echo "  cargo run --bin analyze_profile -- $OUTPUT_DIR/stacks.folded"
fi
