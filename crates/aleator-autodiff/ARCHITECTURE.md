# Aleator Autodiff Architecture

## Overview

The aleator-autodiff crate implements automatic differentiation using a **vertical slice architecture** where each differentiation strategy is self-contained and complete from model definition to gradient computation.

## Core Design Principles

1. **Simple Made Easy**: Each component has a single, clear responsibility
2. **Screamingly Obvious**: The architecture is so clear that its correctness is obvious
3. **Performance by Default**: Fast path optimizations are automatic
4. **Graceful Degradation**: Fallback strategies when primary methods fail

## Directory Structure

```
aleator-autodiff/
├── src/
│   ├── api/                     # User-facing API
│   │   ├── context.rs           # GradientContext for model definition
│   │   ├── distributions/       # Distribution wrappers
│   │   └── values/              # Value type for autodiff operations
│   │
│   ├── compiler/
│   │   ├── slices/              # Vertical differentiation slices
│   │   │   ├── reverse_mode/    # Primary NUTS strategy (JIT-compiled)
│   │   │   │   ├── trace.rs     # Graph construction from context
│   │   │   │   ├── compile.rs   # JIT compilation via Cranelift
│   │   │   │   ├── execute.rs   # Safe execution of compiled functions
│   │   │   │   └── optimize.rs  # Graph-level optimizations
│   │   │   │
│   │   │   └── tape_based/      # Fallback & debugging strategy
│   │   │       ├── tape.rs      # Operation recording
│   │   │       └── replay.rs    # Backward pass execution
│   │   │
│   │   ├── shared/              # Shared infrastructure
│   │   │   └── ir/              # Common graph representation
│   │   │       ├── mod.rs       # Graph and Node types
│   │   │       └── types.rs     # Core types (NodeId, OpType, etc.)
│   │   │
│   │   ├── runtime/             # Execution support
│   │   │   └── cache.rs         # LRU function cache
│   │   │
│   │   ├── jit/                 # Cranelift JIT compiler
│   │   └── graphs/              # (Deprecated - internal only)
│   │
│   ├── infrastructure/          # Error handling and utilities
│   └── runtime/                 # Memory management
│       └── memory/              # Arena allocators and pools
```

## Vertical Slice Architecture

Each slice implements the `DifferentiationSlice` trait:

```rust
trait DifferentiationSlice {
    fn trace(&mut self, ctx: &mut GradientContext) -> Result<Trace>;
    fn compile(&mut self, trace: Trace) -> Result<Compiled>;
    fn execute(&self, compiled: &Compiled, params: &[f64]) -> Result<(f64, Vec<f64>)>;
}
```

### Reverse-Mode Slice (Primary)

**Purpose**: Optimized for NUTS sampling with many parameters but single output.

**Pipeline**:
1. **Trace**: Extract computation graph from GradientContext
2. **Optimize**: Apply graph optimizations (CSE, constant folding, etc.)
3. **Compile**: Generate native code via Cranelift JIT
4. **Cache**: Store compiled functions for reuse
5. **Execute**: Run compiled function with parameter vectors

**Performance**:
- Compilation: < 10ms for moderate models
- Execution: Within 2x of hand-written code
- Memory: Zero allocations in hot path

### Tape-Based Slice (Fallback)

**Purpose**: Simple, reliable fallback for debugging and edge cases.

**Pipeline**:
1. **Record**: Build tape of operations during forward pass
2. **Replay**: Execute backward pass for gradients

**Use Cases**:
- Debugging gradient computations
- Models that fail JIT compilation
- Reference implementation for testing

## Key Components

### GradientContext

The main API for defining probabilistic models:
- Records all sampling and observation operations
- Builds computation graphs automatically
- Supports both execution and recording modes

### Intermediate Representation (IR)

Shared graph representation used by all slices:
- `Graph`: Container for nodes and edges
- `Node`: Parameters, constants, or operations
- `OpType`: All supported mathematical operations
- `Constraint`: Parameter space transformations

### Function Cache

LRU cache for compiled functions:
- Avoids recompilation for repeated models
- Thread-safe with read-write locks
- Size-based eviction policy

## Integration with NUTS

The autodiff system integrates with NUTS sampling through:
1. Model implements `Program<GradientContext>` trait
2. External adapter wraps model with autodiff
3. Adapter provides `log_prob_and_gradient` for NUTS
4. Compiled functions cached across chains

## Performance Optimizations

1. **Graph Optimizations**:
   - Constant folding
   - Common subexpression elimination
   - Dead code elimination
   - Algebraic simplification
   - Strength reduction

2. **Memory Management**:
   - Arena allocators for temporary values
   - Object pools for Value instances
   - 32-parameter inline capacity

3. **JIT Compilation**:
   - Native code generation via Cranelift
   - SIMD operations where beneficial
   - Stack allocation for temporaries

## Migration Status

### Completed ✅
- Vertical slice architecture implementation
- Reverse-mode slice with JIT compilation
- Tape-based fallback slice
- NEW: Direct IR-based Cranelift compiler (IrCraneliftCompiler)
- NEW: Removed dependency on legacy graph format
- NEW: All slices now use shared IR representation
- Function caching system
- New IR replacing old ComputationGraph in API
- Graph optimization pipeline

### Pending 🚧
- Full Cranelift rewrite to use new IR directly
- Forward-mode slice for Jacobian computation
- Symbolic differentiation slice

## Usage Example

```rust
use aleator_autodiff::{GradientContext, ReverseModeSlice, DifferentiationSlice};
use aleator_autodiff::api::distributions::normal;

// Define model
struct MyModel;
impl Program<GradientContext> for MyModel {
    fn sample(&self, ctx: &mut GradientContext, params: &[f64]) -> Result<f64> {
        let x = ctx.sample_value("x", &normal(params[0], 1.0))?;
        ctx.observe("obs", &normal(0.0, 1.0), x.into_f64())?;
        Ok(0.0)
    }
}

// Use with vertical slice
let mut slice = ReverseModeSlice::new(Default::default());
let mut ctx = GradientContext::new_recording();
let model = MyModel;

// Trace model
model.sample(&mut ctx, &[0.0])?;
let trace = slice.trace(&mut ctx)?;

// Compile once
let compiled = slice.compile(trace)?;

// Execute many times
for params in parameter_samples {
    let (log_prob, gradients) = slice.execute(&compiled, &params)?;
    // Use gradients for NUTS...
}
```

## Future Work

1. **Remove Legacy Code**: Complete removal of old graphs module after Cranelift rewrite
2. **Additional Slices**: Forward-mode and symbolic differentiation
3. **GPU Support**: CUDA/Metal backends for parallel chains
4. **Profile-Guided Optimization**: Adaptive compilation based on runtime patterns