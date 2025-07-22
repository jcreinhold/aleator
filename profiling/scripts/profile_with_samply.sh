#!/bin/bash
# Script to run profiling with samply

echo "Starting samply profiling..."
echo "The Firefox Profiler will open automatically when profiling completes."
echo "Press Ctrl+C to stop the local server after viewing the profile."
echo ""

# Run samply with the quick test first
samply record ./target/profiling/profile_quick_test
