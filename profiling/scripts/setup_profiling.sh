#!/bin/bash
# Setup profiling environment for Aleator
# This script tunes sampling rate and prepares for profiling

set -e

echo "Aleator Profiling Setup"
echo "======================"
echo ""

# Check if Go is available for text analysis
if ! command -v go &> /dev/null; then
    echo "⚠️  Go not found. Install Go for text-based profile analysis:"
    echo "   On macOS: brew install go"
    echo "   On Linux: sudo apt install golang"
    echo ""
fi

# Build profiling binaries
echo "Building profiling binaries..."
cargo build --profile profiling --bin tune_sampling_rate
cargo build --profile profiling -p aleator-profiling

# Ensure results directory exists
mkdir -p profiling_results

# Check if we need to tune sampling rate
if [ ! -f "profiling_config.toml" ]; then
    echo ""
    echo "No profiling configuration found. Running sampling rate tuning..."
    echo "This will take a few minutes to find optimal settings for your system."
    echo ""

    ./target/profiling/tune_sampling_rate

    echo ""
    echo "✓ Sampling rate optimization complete."
    echo ""
else
    echo "✓ Using existing profiling configuration."
    FREQ=$(grep "sampling_frequency = " profiling_config.toml | cut -d' ' -f3)
    echo "  Current sampling frequency: ${FREQ}Hz"
    echo ""
fi

echo "Profiling environment ready!"
echo ""
echo "Usage:"
echo "  # Run all profiling targets"
echo "  ./scripts/profile.sh all"
echo ""
echo "  # Run specific target"
echo "  ./scripts/profile.sh hot-path"
echo ""
echo "  # Re-tune sampling rate if needed"
echo "  ./target/profiling/tune_sampling_rate"
echo ""
echo "Available targets:"
echo "  Comprehensive: all"
echo "  MH Variants: mh-all, mh-standard, mh-adaptive, mh-auto, mh-comparative"
echo "  Core: hot-path, scaling"
echo "  Methods: smc"
echo "  Implementation: delta, collapsed, replay"
echo "  Testing: quick"
