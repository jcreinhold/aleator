# Autodiff Module Structure

This module provides efficient reverse-mode automatic differentiation optimized for NUTS sampling using a trace-compile-execute approach.

## Directory Structure

```
autodiff/
├── README.md           # This file
├── mod.rs              # Main module, public API
├── error.rs            # Error types for autodiff
├── nuts_adapter.rs     # NUTS integration adapter
│
├── context.rs          # GradientContext (user-facing)
├── engine.rs           # GradientEngine (orchestration)
├── signature.rs        # Structural signatures for caching
├── debug.rs            # Debug utilities and error context
├── safe_math.rs        # Safe mathematical operations
│
├── compilation/        # JIT compilation infrastructure
│   ├── compiler.rs     # Cranelift JIT compiler
│   ├── ir.rs          # Intermediate representation
│   └── trace.rs       # Trace recording
│
├── memory/            # Memory management
│   ├── pool.rs        # Memory pooling
│   └── safety.rs      # Safe memory operations
│
├── optimizations/     # Compilation optimizations
│   ├── cse.rs         # Common subexpression elimination
│   ├── fusion.rs      # Operation fusion (FMA, etc.)
│   └── vectorize.rs   # SIMD vectorization
│
└── transforms/        # Parameter space transformations
    ├── context.rs     # Transform context extensions
    └── implementations.rs # Transform implementations
```

## Design Philosophy

The structure follows "Simple Made Easy" principles:

- **Core API** (`context.rs`, `engine.rs`): User-facing interface
- **Infrastructure** (`compilation/`, `memory/`, `optimizations/`): Implementation details
- **Integration** (`nuts_adapter.rs`): Clean bridge to NUTS sampling
- **Safety** (`safe_math.rs`, `debug.rs`): Robust error handling

## Key Components

### User API

- `GradientContext`: Context for gradient computation, handles tracing
- `GradientEngine`: Manages compilation and caching of gradient functions

### Compilation Pipeline

- **Trace**: Record operations during model execution
- **IR**: Convert trace to intermediate representation
- **Compile**: Generate optimized machine code via Cranelift
- **Execute**: Run compiled code for fast gradient computation

### Optimizations

- **CSE**: Eliminate redundant computations
- **Fusion**: Combine operations (e.g., multiply-add → FMA)
- **Vectorization**: Use SIMD instructions when available

### Transforms

- Automatic handling of constrained parameters (Beta, Gamma distributions)
- Jacobian adjustments for correct gradients

## Performance

The trace-compile-execute approach achieves 10-100x speedup over tape-based autodiff for NUTS sampling by:

1. Amortizing compilation cost across thousands of gradient evaluations
2. Generating optimized machine code specific to the model structure
3. Eliminating interpreter overhead and dynamic dispatch
4. Enabling aggressive optimizations (inlining, vectorization, etc.)
