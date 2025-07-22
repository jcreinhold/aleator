#!/bin/bash
# Profile MCMC inference methods

set -e

echo "=================================="
echo "Aleator MCMC Profiling with Samply"
echo "=================================="
echo ""

# Build the profiling binaries first
echo "Building profiling binaries..."
cargo build --profile profiling --bin profile_metropolis_hastings

echo ""
echo "Starting profiling session..."
echo "Firefox Profiler will open automatically when complete."
echo ""

# Profile Metropolis-Hastings
echo "Profiling Metropolis-Hastings MCMC..."
samply record ./target/profiling/profile_metropolis_hastings

echo ""
echo "Profiling complete! Check the Firefox Profiler for results."
