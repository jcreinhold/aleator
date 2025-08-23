# Pipeline Module

Optimized compilation pipeline for graph-to-context conversion with parallel compilation, caching, and error recovery.

## Files

### Core Pipeline
- **mod.rs** - Complete compilation pipeline orchestrating all compilation components

## Design Philosophy

Following "Simple Made Easy" principles:
- **Simple**: Single orchestrating pipeline manages all compilation complexity
- **Not Complected**: Clear separation of caching, compilation, and execution concerns
- **Deep Module**: Complex retry logic, parallel processing, and optimization hidden behind simple interface

## Pipeline Architecture

### Why This Design

The pipeline orchestrates all compilation components to provide:
- **Fast graph-to-context conversion**: Optimized for NUTS sampling workloads
- **Efficient caching and memory reuse**: Smart cache integration with compilation graphs
- **Parallel compilation for throughput**: Multiple compilation tasks when beneficial
- **Error recovery for reliability**: Exponential backoff retry logic

### Core Algorithm

1. **Cache Check**: First attempt to retrieve cached compilation graph
2. **Cache Hit**: Create gradient function from cached optimized graph (~10x faster than full compilation)
3. **Cache Miss**: Full compilation with retry logic and exponential backoff
4. **Cache Update**: Store successful compilation results for future reuse
5. **Statistics**: Track performance metrics for monitoring and optimization

## Configuration

### Pipeline Configurations

#### Production Configuration
- **Parallel compilation**: Enabled with CPU-count workers
- **Background precompilation**: Enabled for latency optimization
- **Cache**: Large cache (500 entries, 100k weight limit)
- **Retry**: Aggressive retry (5 attempts, exponential backoff)
- **Pool**: Large context pool (4-32 contexts)

#### Development Configuration  
- **Parallel compilation**: Disabled for simpler debugging
- **Background precompilation**: Disabled to reduce resource usage
- **Cache**: Small cache (50 entries, 5k weight limit)
- **Retry**: Minimal retry (2 attempts, fast backoff)
- **Pool**: Small context pool (1-4 contexts)

### Retry Configuration

Exponential backoff retry logic:
- **Base delay**: Starting delay between retry attempts
- **Max delay**: Upper bound on retry delay
- **Backoff multiplier**: Exponential growth factor
- **Max attempts**: Total retry limit before giving up

## Performance Features

### Smart Caching Integration

- **Cache-first strategy**: Always check cache before compilation
- **Compilation graph caching**: Cache pure data structures (no function pointers)
- **Fast recompilation**: ~10x faster gradient function creation from cached graphs
- **Automatic cache management**: LRU eviction with complexity scoring

### Parallel Compilation

- **Multiple JIT compilers**: Parallel compilation tasks with isolated JIT modules
- **CPU-count scaling**: Automatically scale to available hardware threads
- **Memory isolation**: Each compilation task has isolated memory context

### Background Precompilation

- **Latency optimization**: Compile expensive graphs before they're needed
- **Async processing**: Background threads handle precompilation
- **Cache warming**: Proactively populate cache with likely-needed compilations

### Memory Pressure Adaptation

- **Dynamic pool sizing**: Adjust context pool size based on memory pressure
- **Safety level adaptation**: More conservative validation under memory pressure
- **Resource cleanup**: Proactive cleanup when memory becomes constrained

## Statistics and Monitoring

### Performance Metrics

- **Compilation counts**: Attempted, succeeded, failed compilations
- **Cache performance**: Hit/miss ratios for cache effectiveness
- **Timing metrics**: Average compilation time tracking
- **Retry statistics**: Retry attempts and success rates

### Adaptive Optimization

- **Safety configuration**: Records execution metrics for adaptive safety tuning
- **Memory adaptation**: Responds to memory pressure with resource adjustments
- **Performance monitoring**: Continuous statistics collection for optimization

## Error Handling

### Compilation Failure Recovery

- **Exponential backoff**: Intelligent retry delays to handle transient failures
- **Isolated failures**: Compilation failures don't affect cached results
- **Error propagation**: Clear error reporting with context for debugging
- **Graceful degradation**: System continues operating with partial failures

### Memory Management

- **Context pool cleanup**: Proactive cleanup of execution contexts
- **Cache management**: Automatic eviction under memory pressure
- **Resource isolation**: Each compilation task isolated from others

## Integration Points

### Cache Integration

- **Smart cache**: Integration with WeightedLRU cache for optimal eviction
- **Compilation graphs**: Caches pure data structures for safety
- **Signature-based lookup**: Fast cache retrieval using model signatures

### Execution Context Pool

- **Pool management**: Efficient allocation and reuse of execution contexts
- **Dynamic sizing**: Adapts pool size to workload and memory pressure
- **RAII cleanup**: Automatic resource management with proper cleanup

### Safety Configuration

- **Adaptive safety**: Integration with adaptive safety level management
- **Performance recording**: Feeds execution metrics to safety configuration
- **Dynamic adjustment**: Safety levels adjust based on system performance

## Threading Model

- **Thread-safe design**: All operations safe for concurrent access
- **Background tasks**: Async precompilation in background threads
- **Isolated compilation**: Each parallel compilation task fully isolated
- **Statistics locking**: Read-write lock for efficient statistics access

## Purpose

This module provides a production-ready compilation pipeline that orchestrates all components of the safe JIT compilation system. The design prioritizes reliability, performance, and memory safety while providing comprehensive monitoring and adaptive optimization capabilities for NUTS sampling workloads.