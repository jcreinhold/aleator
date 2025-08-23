# Algorithms Module

Complete automatic differentiation strategies from model definition to gradient computation. Each algorithm provides a self-contained pipeline.

## Files

### Core Module
- **mod.rs** - Main module with trait definitions. Defines `DifferentiationAlgorithm` trait and `AlgorithmSelector`.
- **dynamic.rs** - Dynamic dispatch for differentiation algorithms. Allows runtime switching between strategies.
- **selector.rs** - Automatic algorithm selection based on model complexity and performance requirements.

### Algorithm Implementations

#### Reverse Mode
- **reverse_mode/mod.rs** - Primary NUTS strategy. JIT compilation for many-to-one mappings (many params, single log prob).
- **reverse_mode/compile.rs** - JIT compilation using Cranelift
- **reverse_mode/execute.rs** - Execution engine for compiled functions
- **reverse_mode/optimize.rs** - Graph optimization passes
- **reverse_mode/trace.rs** - Graph tracing from execution

#### Forward Mode
- **forward_mode/mod.rs** - Optimal for few inputs, many outputs. Uses dual numbers for directional derivatives.

#### Tape Based
- **tape_based/mod.rs** - Simple fallback algorithm. No JIT compilation, direct interpretation.
- **tape_based/tape.rs** - Operation recording tape
- **tape_based/replay.rs** - Tape replay for gradient computation

#### Symbolic
- **symbolic/mod.rs** - Analytical differentiation (not yet implemented). For closed-form derivatives.

### Test Files
- **tests.rs** - Algorithm integration tests

## Algorithm Selection Strategy

The selector chooses optimal algorithms based on:

1. **Simple models** (< 10 params, < 50 ops): Tape-based for fast compilation
2. **Medium models** (10-100 params): Reverse-mode with moderate optimization  
3. **Large models** (> 100 params): Reverse-mode with aggressive optimization
4. **Symbolic models**: Analytical differentiation when possible

## Performance Characteristics

- **Reverse Mode**: O(n_outputs * n_ops), optimal for NUTS (single output)
- **Forward Mode**: O(n_params * n_ops), optimal for few parameters
- **Tape Based**: Reliable fallback, no compilation overhead
- **Symbolic**: Fastest when applicable, limited scope

## Purpose

This modular design allows:
- Easy addition of new differentiation strategies
- Performance optimization for different model types  
- Graceful fallback when advanced strategies fail
- Clear separation of concerns between algorithms