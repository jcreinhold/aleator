# Shared Module

Shared infrastructure for all differentiation algorithms with common IR, mathematical functions, and code generation utilities.

## Files

### Core Module Structure
- **mod.rs** - Main module exports for shared infrastructure components

### Intermediate Representation
- **ir/mod.rs** - Common computation graph representation for all differentiation algorithms
- **ir/types.rs** - Core types (NodeId, Constraint, OpType, Distribution) for IR construction

### Mathematical Functions
- **math/mod.rs** - Mathematical operations and special functions with derivative support
- **math/approximations.rs** - Fast polynomial approximations for performance-critical functions
- **math/distributions.rs** - Distribution implementations for automatic differentiation (placeholder)
- **math/special.rs** - Special mathematical functions (gamma, digamma) (placeholder)

### Code Generation Utilities
- **codegen/mod.rs** - Code generation infrastructure for different backends
- **codegen/cranelift.rs** - Cranelift IR generation helpers (placeholder)
- **codegen/native.rs** - Native function integration utilities (placeholder)
- **codegen/simd.rs** - SIMD optimization strategies (placeholder)

### Safety and Performance Utilities
- **safety_helpers.rs** - Safe wrappers for unsafe operations with bounds checking
- **sufficient_stats.rs** - Efficient batch observation processing using sufficient statistics

## Design Philosophy

Following "Simple Made Easy" principles:
- **Simple**: Common abstractions eliminate duplication across differentiation algorithms
- **Not Complected**: Clear separation of IR, math, codegen, and safety concerns
- **Deep Module**: Complex implementation details hidden behind simple interfaces

## Shared Architecture

### Why This Design

The shared module provides common infrastructure used across all differentiation algorithms:
- **IR consistency**: Single graph representation prevents algorithm-specific impedance mismatches
- **Code reuse**: Mathematical functions and safety utilities shared across strategies
- **Performance**: Common optimizations (approximations, sufficient statistics) benefit all algorithms
- **Safety**: Centralized unsafe operation wrappers reduce risk surface area

## Intermediate Representation

### Graph Structure

**Graph** provides the core computation graph representation:
- **Node types**: Parameters, constants, and operations with clear semantics
- **Computation patterns**: DirectOutput vs LogProbAccumulation for different use cases
- **Dependency tracking**: Automatic edge management for gradient flow
- **Validation**: Cycle detection and structural validation

### Core Types

- **NodeId**: Unique identifier for graph nodes
- **Constraint**: Parameter constraints (Unconstrained, Positive, UnitInterval)
- **OpType**: Comprehensive operation types (unary, binary, special functions)
- **Distribution**: Prior distributions (Normal, Gamma, Beta, Uniform)

### Graph Features

- **Builder pattern**: Incremental graph construction with validation
- **Topological ordering**: Dependency-respecting node ordering
- **Required node analysis**: Optimization for unused parameter elimination
- **Pattern matching**: Different gradient flow patterns for different model types

## Mathematical Functions

### Function Traits

**MathFunction** and **SpecialFunction** provide consistent interfaces:
- **Function evaluation**: Core mathematical operations
- **Derivative computation**: Automatic differentiation support
- **Domain validation**: Input range checking for numerical stability
- **Fast approximations**: Optional high-performance variants

### Elementary Functions

Pre-implemented mathematical functions with proper derivative support:
- **Exponential/Logarithm**: With overflow protection
- **Trigonometric**: Standard and hyperbolic functions
- **Sigmoid**: Numerically stable implementation
- **Square root**: With domain validation

### Fast Approximations

Performance-optimized versions of expensive functions:
- **Polynomial approximations**: Trading accuracy for speed
- **Range reduction**: Numerical stability for extreme inputs
- **Softplus**: Log(1 + exp(x)) with stability
- **Error function**: Abramowitz and Stegun approximation
- **Gamma function**: Stirling's approximation with corrections

## Safety Infrastructure

### Safe Operation Wrappers

**safety_helpers.rs** provides validated wrappers for unsafe operations:
- **Vectorized operations**: Bounds-checked array processing
- **Pointer validation**: Safe conversion to slices with alignment checks
- **Chunk processing**: SIMD-friendly operation patterns
- **Error handling**: Structured error types for safety violations

### Safety Features

- **Bounds validation**: Automatic array size verification
- **Alignment checking**: Debug assertions for proper memory layout
- **Null pointer detection**: Runtime validation of pointer parameters
- **Chunk size validation**: Ensuring SIMD operation preconditions

## Sufficient Statistics

### Batch Optimization

**SufficientStats** enables efficient batch observation processing:
- **Distribution families**: Normal, Gamma, Beta, Bernoulli, Uniform, Categorical
- **Minimal information**: Only statistics needed for likelihood computation
- **Performance gains**: O(1) vs O(n) for repeated parameter updates
- **Memory efficiency**: Compact representation independent of observation count

### Statistical Types

- **Normal**: Count, sum, sum of squares for mean/variance estimation
- **Gamma**: Count, sum, sum of logs for shape/rate estimation
- **Beta**: Count, sum of logs, sum of log complements for alpha/beta estimation
- **Categorical**: Count per category for multinomial likelihood

## Code Generation Support

### Backend Abstraction

Placeholder infrastructure for different compilation backends:
- **Cranelift helpers**: IR generation utilities
- **Native integration**: Function registration and calling conventions
- **SIMD strategies**: Platform-specific optimization selection

### Future Expansion

The codegen infrastructure provides extensibility points for:
- **Multiple backends**: Support for different JIT compilers
- **Platform optimization**: Architecture-specific code generation
- **Function registration**: Dynamic linking of native optimizations

## Error Handling

### Structured Errors

- **GraphError**: Structural validation failures (cycles, missing nodes)
- **SafetyError**: Memory safety violations (null pointers, size mismatches)
- **Domain errors**: Mathematical function domain violations

### Validation Strategy

- **Construction-time**: Graph structure validation during building
- **Runtime safety**: Dynamic validation of array operations
- **Debug assertions**: Development-time checks for performance

## Integration Points

### Algorithm Integration

- **Common IR**: All differentiation algorithms use the same graph representation
- **Shared mathematics**: Consistent function implementations across algorithms
- **Safety utilities**: Common unsafe operation patterns

### Performance Integration

- **Fast approximations**: Optional high-speed mathematical functions
- **Sufficient statistics**: Batch processing optimization
- **SIMD support**: Vectorization infrastructure

## Purpose

This module provides the foundation for all automatic differentiation algorithms in aleator-autodiff. The design prioritizes code reuse, safety, and performance while maintaining clear separation of concerns. The shared infrastructure eliminates duplication while allowing each algorithm to optimize for its specific characteristics.