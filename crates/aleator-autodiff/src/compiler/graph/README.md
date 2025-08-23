# Graph Module

Immutable compilation graphs for safe caching of expensive compilation work.

## Files

### Core Graph Structure
- **mod.rs** - Main module exports for compilation graph and related types.
- **compilation_graph.rs** - Immutable compilation result containing all expensive compilation work.

## Design Philosophy

Following "Simple Made Easy" principles:
- **Simple**: Pure data structure with no side effects
- **Not Complected**: Compilation work separate from execution contexts  
- **Deep Module**: Complex optimization hidden behind simple data structure

## Compilation Graph

### Purpose
The `CompilationGraph` represents the result of expensive compilation work in a pure data structure that can be safely cached and shared across threads without memory corruption risk.

### Key Components

#### Optimization Metadata
- **Passes applied**: Which optimization passes were run
- **Nodes eliminated**: How many nodes were removed by optimization
- **Operations simplified**: Count of simplified operations
- **Estimated speedup**: Multiplicative performance improvement factor
- **Optimization time**: Time spent on optimization passes

#### Complexity Score
- **Base complexity**: Graph size (nodes + parameters weighted)
- **Optimization complexity**: Benefit from optimization passes
- **Time complexity**: Compilation time component
- Used for intelligent cache eviction decisions

#### Core Data
- **Model signature**: Unique identifier for the model structure
- **IR graph**: Optimized intermediate representation
- **Compilation metadata**: When compiled, duration, statistics
- **Additional statistics**: Extensible key-value metrics

## Safety Guarantees

### Previous Dangerous Design
- Cached `CompiledFunction` objects containing JIT function pointers
- Shared function pointers via `Arc` - memory corruption affected all contexts
- Mutable state in cached objects led to race conditions

### New Safe Design
- **Pure data only**: No function pointers, no mutable state
- **Immutable sharing**: Safe to share via `Arc` across threads
- **Complete compilation work**: Contains all expensive optimization results
- **Fast context creation**: JIT from cached graph ~10x faster than full compilation

## Cache Integration

### Eviction Strategy
The complexity score helps the cache make intelligent eviction decisions:
- Keep expensive compilations (high complexity score)
- Evict cheap compilations first
- Consider optimization benefit when making decisions

### Memory Estimation
- Rough memory usage estimation for cache management
- Based on graph size, metadata, and statistics
- Helps prevent memory pressure in production

## Performance Benefits

- **Compilation caching**: Avoid recompiling identical models
- **Optimization preservation**: Keep expensive optimization results
- **Fast context creation**: ~10x faster than full compilation
- **Memory safety**: No corruption vectors from shared data

## Purpose

This module provides the foundation for safe, high-performance compilation caching by separating expensive compilation work from execution contexts. The immutable design eliminates memory corruption while preserving all optimization benefits.