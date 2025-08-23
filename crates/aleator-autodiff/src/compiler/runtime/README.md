# Runtime Module

Runtime execution support for compiled autodiff functions with caching and memory pooling.

## Files

### Core Runtime Infrastructure
- **mod.rs** - Main module exports for runtime support
- **cache.rs** - Thread-safe LRU caching for compiled gradient functions
- **memory.rs** - Memory pooling for efficient gradient computation

## Design Philosophy

Following "Simple Made Easy" principles:
- **Simple**: Clean separation of caching and memory concerns
- **Not Complected**: Cache and memory pools operate independently
- **Deep Module**: Complex eviction and allocation logic hidden behind simple interface

## Runtime Architecture

### Why This Design

The runtime module provides efficient execution infrastructure for compiled autodiff functions:
- **Function caching**: Avoid expensive recompilation of frequently used models
- **Memory pooling**: Eliminate allocations in hot gradient computation paths
- **Performance monitoring**: Statistics tracking for cache effectiveness

### Core Algorithm

1. **Cache-First Strategy**: Check function cache before any compilation
2. **LRU Eviction**: Remove least recently used functions when memory limits reached
3. **Workspace Reuse**: Pool pre-allocated memory for gradient vectors
4. **Global Access**: Thread-safe global instances for process-wide efficiency

## Function Caching

### ModelSignature

Unique identifier for compiled functions capturing all compilation-affecting factors:
- **Graph structure**: Hash of computation graph nodes and operations
- **Parameter count**: Number of model parameters
- **Optimization level**: Compilation optimization settings
- **Metadata**: Additional compilation-affecting configuration

### Cache Mechanics

- **Thread-safe access**: RwLock for concurrent read/write access
- **Size-based eviction**: LRU eviction when total cached size exceeds limit
- **Statistics tracking**: Hit/miss ratios and eviction metrics
- **Global instance**: Process-wide shared cache (configurable via ALEATOR_CACHE_SIZE_MB)

### Cache Features

- **Signature-based lookup**: Fast retrieval using model structure hash
- **Memory management**: Automatic eviction based on function size
- **Performance monitoring**: Hit rate tracking and statistics
- **Environment configuration**: Configurable cache size via environment variable

## Memory Pooling

### Workspace Management

Efficient memory allocation for gradient computation:
- **Pre-allocated vectors**: Gradient, Jacobian, and temporary storage
- **Capacity management**: Dynamic resizing based on model requirements
- **Generation tracking**: Detect stale workspace usage
- **RAII cleanup**: Automatic return to pool via WorkspaceGuard

### Pool Configuration

- **Initial workspaces**: Pre-allocated workspace count (default: 4)
- **Maximum workspaces**: Upper limit for pool size (default: 16)
- **Initial capacity**: Starting gradient vector capacity (default: 1000)

### Memory Features

- **Zero allocation**: Reuse existing workspaces for repeated computations
- **Automatic sizing**: Workspaces grow as needed for larger models
- **Thread safety**: Mutex-protected workspace distribution
- **Global access**: Process-wide shared pool for efficiency

## Performance Features

### Cache Optimization

- **LRU eviction**: Intelligent removal of least recently used functions
- **Size tracking**: Memory usage monitoring with atomic operations
- **Batch operations**: Efficient bulk eviction when memory pressure high
- **Fast lookup**: Hash-based signature matching

### Memory Optimization

- **Workspace reuse**: Eliminate allocations in gradient computation hot paths
- **Capacity growth**: Gradual expansion for larger models
- **Pool limits**: Prevent unbounded memory growth
- **Generation tracking**: Detect and prevent stale workspace usage

## Error Handling

### Cache Error Recovery

- **Poisoned mutex handling**: Clear error messages for lock failures
- **Compilation errors**: Proper propagation of compilation failures
- **Memory pressure**: Graceful eviction when cache size limits exceeded

### Memory Pool Safety

- **Workspace validation**: Generation tracking prevents stale usage
- **Lock management**: Proper error handling for poisoned mutexes
- **Capacity management**: Safe growth and shrinking of workspace storage

## Threading Model

- **Read-write locks**: Efficient concurrent access to cached functions
- **Mutex protection**: Thread-safe workspace distribution
- **Atomic operations**: Lock-free statistics and size tracking
- **Global singletons**: Process-wide shared instances with proper initialization

## Integration Points

### Compilation Pipeline

- **Cache integration**: Direct integration with compilation pipeline
- **Signature generation**: Automatic model signature creation from graphs
- **Statistics reporting**: Performance metrics for cache effectiveness

### Gradient Computation

- **Workspace allocation**: Efficient memory for gradient vectors
- **Automatic cleanup**: RAII-based workspace return to pool
- **Capacity management**: Dynamic sizing based on model requirements

## Purpose

This module provides production-ready runtime infrastructure for compiled autodiff functions. The design prioritizes performance through intelligent caching and memory reuse while maintaining thread safety and proper resource management for high-throughput gradient computation workloads.