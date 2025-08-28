# Aleator Autodiff Architecture

## Overview

The aleator-autodiff crate provides automatic differentiation for probabilistic programming. It supports both forward and reverse mode AD, with JIT compilation via Cranelift for high performance gradient computation.

## Design Principles

Following the project's "Simple Made Easy" philosophy:

1. **Deep Modules**: Complex implementation details are hidden behind simple APIs
2. **Immutable Graph IR**: Computation graphs are immutable data structures, safe to share
3. **Explicit Over Implicit**: Parameter registry explicitly tracks parameter nodes
4. **Fail Fast**: Graph invariants catch issues immediately after optimization

## Core Components

### Graph IR (`infrastructure/ir/`)

The intermediate representation is the heart of the system:

- **Node Types**: Parameters, Constants, and Operations
- **Parameter Registry**: BTreeMap for deterministic O(log n) parameter lookups
- **Invariant Checking**: Validates graph consistency after transformations
- **Debug Support**: Optional debug names for development

### Compilation Pipeline (`compilation/`)

1. **Graph Building**: Convert probabilistic programs to IR
2. **Optimization**: CSE, dead code elimination, algebraic simplification
3. **JIT Compilation**: Generate native code via Cranelift

### Optimization System (`compilation/optimization/`)

#### Common Subexpression Elimination (CSE)

**Key Innovation**: Distribution-aware CSE that preserves semantic context.

**Problem Solved**: Standard CSE would merge duplicate computations like `1/tau` that appear in multiple `normal(mu, 1/tau)` distributions, breaking gradient computation.

**Solution**: Skip merging nodes that are inputs to distribution operations, preserving their distinct contexts.

#### Tree Balancing and Batch Operations

**Key Innovation**: Automatic detection and optimization of deep expression trees into batch operations.

**Problem Solved**: Deep chains of associative operations (e.g., x₁ + x₂ + ... + x₁₀₀₀) cause stack overflow and poor performance.

**Solution**:
- Detect chains of associative operations (Add, Mul) with depth ≥ 8
- Transform deep binary trees into balanced trees (O(n) → O(log n) depth)
- Convert chains of simple values into batch operations (Sum, Product) when beneficial
- Batch operations enable SIMD-friendly code generation and reduce memory usage by ~50%

### Forward Mode (`jit/ir_compiler/forward_mode/`)

Computes directional derivatives by propagating tangents forward through the graph:

- One pass per parameter (O(n) complexity)
- Simpler implementation than reverse mode
- Handles constraint transformations correctly

### Reverse Mode (`jit/ir_compiler/reverse_mode/`)

Computes gradients via backpropagation:

- Single pass for all parameters (O(1) complexity)
- More complex but more efficient for many parameters
- Standard approach for MCMC/HMC applications

## Key Design Decisions

### 1. Parameter Registry

**Problem**: HashMap iteration is non-deterministic, causing parameter ordering issues.

**Solution**: Added explicit `parameter_registry: BTreeMap<usize, NodeId>` that:

- Provides deterministic iteration in parameter index order
- O(log n) lookups by index
- Maintains consistency through graph transformations

### 2. Distribution-Aware CSE

**Problem**: CSE merged shared computations used by different distributions, causing gradient mixups.

**Solution**: CSE now checks if nodes are inputs to distributions and skips merging them, preserving semantic context.

### 3. Graph Invariants

**Problem**: Optimizations could silently break graph consistency.

**Solution**: Invariant checking after each optimization pass:

- Parameter count and indices preserved
- All node references valid
- Graph remains acyclic

## Error Handling

- **Compilation Errors**: Use `thiserror` for structured error types
- **Runtime Errors**: Check domains, catch NaN/Inf early
- **Debug Support**: Thread-local error context in debug builds

## Performance Considerations

1. **Memory**: Parameter registry adds small overhead (BTreeMap vs HashMap)
2. **CSE**: Slightly more conservative but maintains correctness
3. **Invariant Checking**: Only in debug/development builds

## Testing Strategy

### Unit Tests

- Graph construction and manipulation
- Individual optimization passes
- Constraint transformations

### Integration Tests

- End-to-end gradient computation
- Forward vs reverse mode equivalence
- Optimization level consistency

### Property Tests

- Gradient correctness across random inputs
- Optimization invariant preservation

## Future Improvements

1. **Smarter CSE**: Track parameter flow to enable safe merging
2. **Enhanced Batch Operations**: Extend to more operation types (Min, Max, LogSumExp)
3. **Memory Pooling**: Reuse allocations across gradient computations
4. **Profile-Guided Optimization**: Adapt based on runtime patterns
5. **Vectorization**: Generate SIMD instructions for batch operations

## Lessons Learned

1. **Explicit is Better**: The parameter registry eliminated subtle ordering bugs
2. **Test Everything**: The CSE bug was caught by comprehensive gradient tests
3. **Invariants Save Time**: Early detection prevents debugging complex issues
4. **Simple Solutions Work**: Distribution-aware CSE is simple but effective
