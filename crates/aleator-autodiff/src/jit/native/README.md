# Native Module

High-performance native transforms for zero compilation overhead.

## Files

### Core Integration
- **mod.rs** - Main module exports for native transforms and integration
- **integration.rs** - Integration layer between Cranelift compiler and native transforms

### Transform Implementations
- **transforms/mod.rs** - Exports for scalar and SIMD batch transform processing
- **transforms/scalar.rs** - Optimized scalar mathematical transforms with fused Jacobian computations
- **transforms/batch/mod.rs** - Batch processing interface with SIMD selection
- **transforms/batch/aarch64.rs** - ARM64/NEON SIMD implementations for Apple Silicon
- **transforms/batch/x86_64.rs** - x86_64/AVX2 SIMD implementations for Intel/AMD processors

## Design Philosophy

Following "Simple Made Easy" principles:
- **Simple**: Pre-optimized transforms eliminate IR generation overhead
- **Not Complected**: Platform-specific optimizations separated from business logic
- **Deep Module**: Complex SIMD implementations hidden behind simple interface

## Performance Strategy

### Zero Compilation Overhead

This module provides pre-compiled, highly optimized mathematical transforms that eliminate the need for JIT compilation overhead:

- **Traditional approach**: Generate IR instructions → Compile to machine code → Execute
- **Native approach**: Direct function call to pre-optimized code

### Fused Jacobian Computations

Key insight: When both value and Jacobian are needed (common in autodiff), compute them together for 2x speedup:

#### Exponential Transform
```text
Without fusion:  let value = x.exp(); let jacobian = value.ln();  // Two expensive operations
With fusion:     let (value, jacobian) = (x.exp(), x);           // One expensive operation
```

#### Sigmoid Transform  
```text
Without fusion:  let sig = sigmoid(x); let jac = sig.ln() + (1-sig).ln();  // Redundant sigmoid computation
With fusion:     Compute sigmoid once, derive jacobian from same values      // Single sigmoid computation
```

### SIMD Acceleration

- **Scalar transforms**: Optimized for single-value computations
- **Batch transforms**: SIMD-accelerated for processing multiple values in parallel
- **Platform selection**: Automatically chooses best implementation (ARM NEON, x86_64 AVX2)

## Mathematical Foundation

### Transform Functions

#### Exponential Transform (Positive Constraint)
- **Forward**: `y = exp(x)`
- **Jacobian**: `dy/dx = exp(x) = y`  
- **Log-Jacobian**: `log|dy/dx| = log(exp(x)) = x`

#### Sigmoid Transform (Unit Interval Constraint)
- **Forward**: `y = 1/(1 + exp(-x))`
- **Jacobian**: `dy/dx = y(1-y)`
- **Log-Jacobian**: `log|dy/dx| = log(y) + log(1-y)`

### Numerical Stability

- **Input clamping**: Prevents overflow in exponential computations
- **Output clamping**: Ensures sigmoid ∈ (ε, 1-ε) to prevent log(0)
- **Edge case handling**: Graceful handling of extreme values

## Architecture

### Integration Layer

**TransformIntegration** provides the bridge between constraint types and native implementations:
- Maps constraint types to appropriate transform functions
- Handles unconstrained case (identity transform)
- Returns fused (value, log_jacobian) tuples

### Scalar Transforms

**ScalarTransforms** provides highly optimized single-value computations:
- Fused value+jacobian computation for exponential and sigmoid
- Numerical stability through epsilon clamping
- Batch processing variants for arrays

### SIMD Batch Processing

**BatchTransforms** provides vectorized implementations:
- Platform detection and optimal SIMD selection
- Fallback to scalar implementations when SIMD unavailable
- Delegates basic operations to aleator-simd for code reuse

## Platform Support

### ARM64/Apple Silicon (NEON)
- Always available on ARM64 architecture
- 2-wide f64 vector operations
- Optimized for Apple Silicon performance characteristics

### x86_64 (AVX2 + FMA)
- Runtime feature detection for optimal instruction selection
- 4-wide f64 vector operations with fused multiply-add
- Fallback to scalar for older processors

### Fallback Support
- Pure scalar implementations for unsupported architectures
- Identical mathematical behavior across all platforms
- No performance penalty for single-value operations

## Error Handling

All transform functions handle edge cases gracefully:
- **Overflow protection**: Input clamping prevents exp() overflow
- **Underflow protection**: Output clamping prevents log(0) in jacobians  
- **NaN propagation**: Proper handling of invalid inputs
- **Finite checks**: Validation that jacobians remain finite

## Integration Points

### JIT Compiler Bridge
- Native functions registered as external symbols in Cranelift
- Direct calls from JIT-compiled code to native implementations
- Eliminates 31-43 IR instruction overhead per transform

### Constraint Processing
- Used in parameter transformation during graph compilation
- Batch processing for runs of identical constraint types
- SIMD acceleration when batch size exceeds threshold

## Testing

Comprehensive test coverage includes:
- **Mathematical correctness**: Verification against analytical solutions
- **Numerical stability**: Edge case handling and finite jacobians
- **Batch consistency**: Scalar vs batch result equivalence
- **Cross-platform**: Identical behavior across SIMD implementations

## Purpose

This module eliminates JIT compilation overhead for common mathematical transforms while providing maximum performance through platform-specific optimizations. The design prioritizes mathematical correctness and numerical stability while achieving significant performance improvements over traditional IR generation approaches.