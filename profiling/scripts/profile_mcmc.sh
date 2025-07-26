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
cargo build --profile profiling --bin profile_hmc_single
cargo build --profile profiling --bin profile_hmc_parallel

echo ""
echo "Starting profiling session..."
echo "Firefox Profiler will open automatically when complete."
echo ""

# Profile Metropolis-Hastings
echo "Profiling Metropolis-Hastings MCMC..."
samply record ./target/profiling/profile_metropolis_hastings

echo ""
echo "Profiling single-chain HMC (bottleneck analysis)..."
samply record ./target/profiling/profile_hmc_single

echo ""
echo "Profiling parallel HMC (scaling analysis)..."
samply record ./target/profiling/profile_hmc_parallel

echo ""
echo "Profiling complete! Check the Firefox Profiler for results."
