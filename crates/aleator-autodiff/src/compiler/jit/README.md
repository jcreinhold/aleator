# JIT Module

Backend code generation for automatic differentiation using Cranelift JIT compilation.

## Files

### Core Compilation Infrastructure
- **mod.rs** - Main JIT module exports and backend types.
- **ir_compiler/mod.rs** - Direct graph-to-Cranelift compiler for automatic differentiation.
- **ir_compiler/analysis.rs** - Parameter analysis and SIMD optimization planning.
- **ir_compiler/forward.rs** - Forward pass emission for value computation.
- **ir_compiler/backward.rs** - Backward pass for gradient computation.
- **ir_compiler/forward_mode.rs** - Forward-mode AD implementation for few parameters/many outputs.
- **ir_compiler/transforms.rs** - Constraint transformations (positive, unit interval).
- **ir_compiler/distributions.rs** - Distribution operations and gradient calculations for graph-based compilation.

### Mathematical Functions
- **math.rs** - High-accuracy mathematical function implementations using optimized polynomial approximations.
- **distributions.rs** - Graph-based distribution operations for JIT compilation.

### Native Integration
- **native_bridge.rs** - Bridge between JIT compiler and native transform functions.
- **native_math.rs** - Native mathematical function implementations.
- **stack_slot_pool.rs** - Stack slot pool for efficient memory management in JIT functions.
- **safe_ffi.rs** - Safe FFI interface for JIT-compiled functions.

## Design Philosophy

Following "Simple Made Easy" principles:
- **Simple**: Direct graph-to-Cranelift compilation avoids intermediate representations
- **Not Complected**: Mathematical functions separated from compilation infrastructure
- **Deep Module**: Complex optimization and safety hidden behind simple compilation interface

## Compilation Strategy

### Why Direct Graph-to-Cranelift

We chose direct graph-to-Cranelift compilation over alternatives:
- **Intermediate bytecode**: Would add complexity without performance benefit
- **LLVM**: Too heavyweight for our needs, longer compile times  
- **Interpreter**: Orders of magnitude slower for gradient computation

This approach gives us fast compilation and near-native performance.

### Differentiation Modes

- **Reverse-mode AD**: Efficient for many parameters, single output (NUTS sampling)
- **Forward-mode AD**: Efficient for few parameters, many outputs (Jacobian computation)

### Mathematical Foundation

#### High-Accuracy Mathematical Functions

All mathematical functions use precision-optimized polynomial approximations:
- **Accuracy**: 10-15 decimal places for all functions
- **Performance**: 4-10x faster than external library calls (5-10ns per operation)
- **Algorithms**: Based on proven implementations (fdlibm, Boost Math)

#### Key Functions

- **Logarithm**: fdlibm algorithm with range reduction and minimax polynomials
- **Exponential**: Remez minimax polynomial for fractional part
- **Log-gamma**: Stirling's approximation with Bernoulli corrections
- **Digamma**: Boost Math algorithm with range-specific rational approximations
- **Trigamma**: Second-order derivatives for Hessian computation

## Safety Guarantees

### JIT Function Safety

- **Type-safe wrappers**: JIT functions wrapped in safe Rust interfaces
- **Memory isolation**: Each compilation context owns its memory exclusively
- **Function pointer validation**: All JIT code pointers validated before wrapper creation

### Native Function Integration

- **C ABI compatibility**: All native functions use extern "C" calling convention
- **Pointer validation**: Comprehensive safety checks for all pointer operations
- **Memory alignment**: Proper alignment guarantees for all f64 operations

## Performance Optimizations

### SIMD Batch Processing

- **Batch operations**: exp_batch, sigmoid_batch for parameter transforms
- **Threshold-based dispatch**: SIMD for runs >= threshold, scalar for small runs
- **Memory locality**: Optimized parameter processing order

### Stack Slot Pool

- **Efficient allocation**: Reusable stack slots for JIT function locals
- **Memory pressure reduction**: Prevents stack slot exhaustion
- **Generation tracking**: Safe reuse across compilation contexts

### Native Bridge

- **Direct calls**: JIT compiler calls pre-compiled native functions
- **Overhead elimination**: Avoids generating 31-43 IR instructions per transform
- **Single call instruction**: Emits optimal machine code

## Error Handling

All mathematical functions handle edge cases gracefully:
- **Domain errors**: NaN/infinity for invalid inputs
- **Numerical stability**: Clamping and range reduction for overflow/underflow
- **Pole detection**: Proper handling of gamma function poles

## Integration Points

### Graph Compilation

1. **Parameter analysis**: Identify SIMD opportunities and batch runs
2. **Forward pass**: Compute values and accumulate log probability
3. **Backward pass**: Compute gradients via reverse-mode backpropagation

### Constraint Transforms

- **Positive transform**: log/exp with log-Jacobian adjustment
- **Unit interval**: logit/sigmoid with log-Jacobian adjustment
- **Batch processing**: SIMD-optimized transform runs

## Purpose

This module provides the foundation for high-performance automatic differentiation by compiling computation graphs directly to machine code. The design prioritizes mathematical correctness, numerical stability, and performance while maintaining memory safety through careful abstraction boundaries.