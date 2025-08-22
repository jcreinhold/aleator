#!/bin/bash

# Memory leak detection script using valgrind (Linux) or leaks (macOS)
#
# Usage: ./scripts/check_memory_leaks.sh

set -e

echo "Building test binary in release mode..."
cargo build --release --test stress_test_memory

TEST_BINARY="../../target/release/deps/stress_test_memory-*"

# Detect platform
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    echo "Running valgrind memory check on Linux..."
    
    if ! command -v valgrind &> /dev/null; then
        echo "valgrind not found. Please install: sudo apt-get install valgrind"
        exit 1
    fi
    
    valgrind \
        --leak-check=full \
        --show-leak-kinds=all \
        --track-origins=yes \
        --verbose \
        --log-file=valgrind_report.txt \
        $TEST_BINARY test_rapid_graph_lifecycle
    
    echo "Valgrind report saved to valgrind_report.txt"
    
    # Check for leaks
    if grep -q "definitely lost: 0 bytes" valgrind_report.txt && \
       grep -q "indirectly lost: 0 bytes" valgrind_report.txt; then
        echo "✅ No memory leaks detected!"
    else
        echo "⚠️  Potential memory leaks found. Check valgrind_report.txt for details."
        grep "definitely lost\|indirectly lost" valgrind_report.txt
    fi
    
elif [[ "$OSTYPE" == "darwin"* ]]; then
    echo "Running leaks check on macOS..."
    
    # Run the test binary in background
    $TEST_BINARY test_rapid_graph_lifecycle &
    PID=$!
    
    # Give it time to start
    sleep 1
    
    # Check for leaks
    if leaks $PID > leaks_report.txt 2>&1; then
        echo "✅ No memory leaks detected!"
    else
        echo "⚠️  Potential memory leaks found. Check leaks_report.txt for details."
        cat leaks_report.txt | head -20
    fi
    
    # Clean up
    kill $PID 2>/dev/null || true
    wait $PID 2>/dev/null || true
    
else
    echo "Unsupported platform: $OSTYPE"
    echo "Manual memory leak detection required."
    exit 1
fi

echo ""
echo "Additional checks you can run:"
echo "1. Run with RUST_BACKTRACE=1 for debugging"
echo "2. Use cargo-miri for undefined behavior detection: cargo +nightly miri test"
echo "3. Use AddressSanitizer: RUSTFLAGS='-Zsanitizer=address' cargo +nightly test"