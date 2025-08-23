# Service Module

Safe compilation service orchestrating the JIT compilation pipeline for NUTS sampling.

## Files

### Core Service Infrastructure
- **mod.rs** - Primary interface for safe JIT compilation with caching and validation

## Design Philosophy

Following "Simple Made Easy" principles:
- **Simple**: Single orchestrating service manages all compilation complexity
- **Not Complected**: Clear separation of compilation, caching, and validation concerns
- **Deep Module**: Complex pipeline orchestration hidden behind simple interface

## Service Architecture

### Why This Design

The service module provides the primary interface for safe JIT compilation:
- **NUTS optimization**: Specifically configured for NUTS sampling workloads
- **Memory isolation**: Each compilation creates isolated executable functions
- **Cache management**: Intelligent caching of compilation graphs (not function pointers)
- **Safety validation**: Adaptive validation based on performance requirements

### Core Algorithm

1. **Signature Creation**: Generate unique signature from computation graph
2. **Cache Lookup**: Check for existing compilation graph in cache
3. **Cache Hit**: Create new executable function from cached graph (memory isolation)
4. **Cache Miss**: Perform full compilation and cache the compilation graph
5. **Execution**: Run compiled function with parameter/result validation

## Safe Compilation Service

### Compilation Strategy

**SafeCompilationService** provides the main interface for JIT compilation:
- **Graph-based caching**: Cache `CompilationGraph` objects, not dangerous function pointers
- **Memory isolation**: Each execution gets a fresh `CompiledFunction` instance
- **Adaptive safety**: Dynamic validation level based on performance metrics
- **NUTS optimization**: Configuration optimized for NUTS sampling patterns

### Key Safety Features

- **Function isolation**: No shared JIT memory between different executions
- **Parameter validation**: NaN/infinity checking based on safety level
- **Result validation**: Output validation to catch computation errors
- **Error propagation**: Clear error types for different failure modes

### Configuration

#### NUTS-Optimized Configuration
- **Cache**: 100 entries, 1000.0 weight limit for typical NUTS models
- **Eviction**: WeightedLRU based on compilation cost
- **Safety**: Production level with 1% overhead limit
- **Maintenance**: 60-second cache maintenance intervals

## Error Handling

### Structured Error Types

**ServiceError** provides comprehensive error handling:
- **CompilationFailed**: JIT compilation errors
- **ValidationError**: Parameter/result validation failures
- **ExecutionError**: Runtime execution failures
- **AutodiffError**: Automatic differentiation errors

### Validation Strategy

Safety validation based on adaptive safety level:
- **Production**: Minimal validation for maximum performance
- **Development**: Parameter validation, result checking
- **Paranoid**: Full NaN/infinity validation on all values

## Memory Safety

### Isolation Strategy

- **Graph caching**: Only pure data structures (CompilationGraph) are cached
- **Function isolation**: Each execution gets a separate CompiledFunction instance
- **Memory ownership**: Clear ownership boundaries prevent corruption
- **RAII cleanup**: Automatic resource management

### Cache Safety

- **No function pointers**: Eliminates the primary corruption vector
- **Signature-based lookup**: Safe key-based retrieval
- **Weight-based eviction**: Intelligent memory management
- **Thread safety**: Concurrent access protection

## Performance Features

### Compilation Optimization

- **Cache-first strategy**: Always check cache before compilation
- **Fast recompilation**: ~10x faster function creation from cached graphs
- **NUTS tuning**: Configuration optimized for NUTS sampling patterns
- **Background maintenance**: Periodic cache cleanup and statistics

### Execution Optimization

- **Minimal validation**: Production mode skips expensive checks
- **Adaptive safety**: Dynamic validation based on performance metrics
- **Efficient result format**: Direct NUTS-compatible output [log_prob, grad...]
- **Zero-copy where possible**: Efficient parameter and result handling

## Integration Points

### NUTS Integration

- **Direct compatibility**: Result format matches NUTS expectations
- **Performance tuning**: Configuration optimized for NUTS sampling loads
- **Adaptive behavior**: Safety level adjusts based on NUTS performance requirements

### Caching Integration

- **SmartCompilationCache**: Integration with intelligent cache management
- **ModelSignature**: Consistent signature generation from computation graphs
- **Statistics**: Performance monitoring for cache effectiveness

### Safety Integration

- **AdaptiveSafetyConfig**: Dynamic safety level management
- **Validation**: Configurable parameter and result validation
- **Error handling**: Clear error propagation for debugging

## Thread Safety

- **Concurrent compilation**: Thread-safe compilation service
- **Cache protection**: Concurrent access to cached compilation graphs
- **Isolated execution**: Each thread gets isolated function instances
- **Statistics**: Thread-safe performance monitoring

## Purpose

This module provides the primary interface for safe JIT compilation in the aleator-autodiff system. The design prioritizes memory safety through isolation while maximizing performance for NUTS sampling workloads. The service orchestrates the entire compilation pipeline while hiding complexity behind a simple interface.