# Cache Module

Safe caching of compilation graphs instead of dangerous JIT function pointers. This eliminates the memory corruption vector that caused illegal instruction errors.

## Files

### Core Caching
- **mod.rs** - Main module exports for smart cache and weighted LRU components.
- **smart_cache.rs** - Smart compilation cache implementation. Caches `CompilationGraph` objects (pure data) instead of function pointers.
- **weighted_lru.rs** - Weighted LRU cache for intelligent eviction. Considers item "weight" (compilation cost) when making eviction decisions.

## Design Philosophy

Following "Simple Made Easy" principles:
- **Simple**: Cache only pure data, never function pointers
- **Not Complected**: Caching separate from execution safety  
- **Deep Module**: Complex cache management hidden behind simple API

## Safety Guarantees

### Previous Dangerous Design
- Cached `CompiledFunction` objects containing JIT function pointers
- Memory corruption in one context affected all contexts using cached functions
- Arc sharing of corrupted function pointers caused illegal instructions

### New Safe Design
- Caches `CompilationGraph` objects (pure immutable data)
- No function pointers, no mutable state
- Safe to share via `Arc` across threads
- Fast JIT recompilation from cached graphs (~10x faster than full compilation)

## Cache Features

### Smart Compilation Cache
- Thread-safe with RwLock protection
- Multiple eviction policies (LRU, WeightedLRU, WeightPriority)
- Comprehensive statistics and monitoring
- Background maintenance for optimization
- Configuration presets (production, development, benchmarking)

### Weighted LRU Implementation
- Considers compilation cost when evicting items
- Keeps expensive compilations cached longer
- Usage pattern analysis for adaptive caching
- Performance statistics and hit rate monitoring
- Configurable capacity limits (entries and total weight)

## Configuration Options

- **Production**: Conservative settings for stability (50 entries, 5MB weight)
- **Development**: Aggressive caching for fast iteration (200 entries, 20MB weight)  
- **Benchmarking**: Maximum performance (1000 entries, 100MB weight)

## Performance Impact

- Cache lookups: ~100ns
- Cache hits avoid recompilation: ~10-100ms saved
- Memory overhead: ~1KB per cached graph
- Background maintenance: Every 60-300 seconds

## Purpose

This cache design provides the performance benefits of compilation caching while eliminating the memory safety issues that caused system crashes in the previous architecture.