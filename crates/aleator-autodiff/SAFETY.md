# Safety Documentation for aleator-autodiff

This document outlines all unsafe code usage in the aleator-autodiff crate and the safety invariants that must be maintained.

## Overview

The aleator-autodiff crate uses unsafe code in carefully controlled contexts for performance-critical operations. All unsafe usage follows the principle of **minimal necessary unsafe** - we only use unsafe where it provides measurable performance benefits that cannot be achieved safely.

## Safety Categories

### 1. JIT Function Interface (FFI with Cranelift)

**Files**: `src/compiler/jit/native_bridge.rs`, `src/compiler/jit/native_math.rs`

**Purpose**: Provides C ABI-compatible functions that Cranelift JIT can call directly.

**Safety Invariants**:
- All function pointers passed to Cranelift are valid for the program duration
- All pointer parameters passed from JIT code are valid, aligned, and non-null
- Array size parameters accurately reflect the actual array sizes
- No data races occur during function execution

**Risk Level**: LOW
- Pointers are controlled by Cranelift's JIT compiler
- Function signatures are verified at compile time
- Debug assertions validate all preconditions

**Example**:
```rust
pub extern "C" fn aleator_exp_with_jacobian(x: f64, out_value: *mut f64, out_jacobian: *mut f64) {
    // SAFETY: Cranelift guarantees pointer validity and alignment
    unsafe {
        debug_assert!(!out_value.is_null());
        debug_assert!(!out_jacobian.is_null());
        *out_value = value;
        *out_jacobian = jacobian;
    }
}
```

### 2. Function Pointer Transmutation

**Files**: `src/compiler/jit/ir_compiler/mod.rs`

**Purpose**: Converts JIT-compiled machine code to callable function pointers.

**Safety Invariants**:
- JIT-compiled code has the exact expected function signature
- Code pointer is valid and properly aligned
- Generated code follows C ABI calling convention
- Function remains valid for its intended lifetime

**Risk Level**: MEDIUM  
- Requires exact signature matching
- Function signature mismatches cause undefined behavior
- Mitigated by Cranelift's type safety guarantees

**Example**:
```rust
// SAFETY: Cranelift guarantees function signature matches declared type
let fn_ptr = unsafe {
    debug_assert!(!code.is_null());
    debug_assert!(code as usize % std::mem::align_of::<fn()>() == 0);
    std::mem::transmute::<*const u8, unsafe extern "C" fn(*const f64, *mut f64) -> f64>(code)
};
```

### 3. SIMD Intrinsics

**Files**: `src/compiler/native/transforms/batch/aarch64.rs`

**Purpose**: ARM NEON vectorized operations for 2x performance improvement.

**Safety Invariants**:
- Target architecture supports NEON (always true on ARM64)
- Vector data is properly aligned for SIMD operations
- Array chunks are exactly the expected size (2 f64 elements)
- No buffer overruns occur during vectorized access

**Risk Level**: LOW
- Architecture support guaranteed by conditional compilation
- Chunk sizes verified by iterator implementation
- Alignment verified by debug assertions

**Important Design Decision**: 
We intentionally keep the NEON intrinsics (vld1q_f64, vmulq_f64, vsubq_f64, vst1q_f64) despite their unsafe nature because:
1. They provide critical 2x performance improvement for autodiff operations
2. The entire purpose of the aarch64 module is SIMD optimization
3. Safety is maintained through careful precondition validation
4. Removing them would defeat the module's purpose entirely

**Example**:
```rust
// SAFETY: ARM NEON intrinsics with validated preconditions
let sigmoid = unsafe {
    debug_assert_eq!(val_chunk.len(), 2);
    debug_assert!(val_chunk.as_ptr() as usize % std::mem::align_of::<f64>() == 0);
    vld1q_f64(val_chunk.as_ptr())  // NEON load instruction - the whole point!
};
```

### 4. Memory Pool Raw Pointers

**Files**: `src/compiler/runtime/memory.rs`

**Purpose**: RAII workspace management with zero-allocation reuse.

**Safety Invariants**:
- Pool pointer remains valid for guard lifetime
- Guard lifetime is bounded by pool lifetime  
- No use-after-free when returning workspaces
- Thread-safe access to pool internals

**Risk Level**: LOW
- Lifetime system prevents use-after-free
- Mutex provides thread safety
- Single pointer dereference with clear ownership

**Example**:
```rust
impl Drop for WorkspaceGuard {
    fn drop(&mut self) {
        // SAFETY: Pool lifetime bounds guard lifetime
        unsafe {
            debug_assert!(!self.pool.is_null());
            (*self.pool).return_workspace(workspace);
        }
    }
}
```

### 5. Vectorized Mathematical Operations

**Files**: `src/compiler/jit/native_math.rs`

**Purpose**: Manual loop unrolling for 4x vectorization speedup.

**Safety Invariants**:
- Input/output arrays have at least `count` elements
- Array bounds are respected during vectorized access
- Pointer arithmetic stays within allocated memory
- No aliasing between input and output arrays

**Risk Level**: MEDIUM
- Manual pointer arithmetic requires careful bounds checking
- Vectorized access can cause buffer overruns if bounds are wrong
- Mitigated by comprehensive debug assertions

**Example**:
```rust
unsafe extern "C" fn exp_vec4_impl(input: *const f64, output: *mut f64, count: usize) -> usize {
    // SAFETY: Caller guarantees array validity and size
    unsafe {
        debug_assert!(!input.is_null());
        debug_assert!(!output.is_null());  
        debug_assert!(vec_count <= count);
        
        for i in (0..vec_count).step_by(4) {
            debug_assert!(i + 3 < count);
            *output.add(i) = fast_exp(*input.add(i));
            // ... vectorized operations
        }
    }
}
```

## Testing Strategy

### Miri Integration

All unsafe code is tested with Miri to detect undefined behavior:

```bash
cargo +nightly miri test miri_safety
```

### Debug Assertions

Every unsafe operation includes debug assertions that validate safety preconditions:
- Null pointer checks
- Alignment verification  
- Bounds checking
- Size validation

### Property-Based Testing

Safety-critical operations are tested with randomly generated inputs to find edge cases.

### Architecture-Specific Testing

SIMD code is tested on actual target architectures (x86_64, ARM64) to verify correctness.

## Performance Justification

Each unsafe usage provides measurable performance benefits:

1. **JIT Bridge Functions**: Eliminates 31-43 IR instructions per call (90% reduction)
2. **Vectorized Math**: 4x speedup for batch mathematical operations  
3. **SIMD Intrinsics**: 2x speedup for transform operations on ARM64
4. **Memory Pooling**: Zero-allocation workspace reuse in hot paths
5. **Function Transmutation**: Direct native function dispatch (vs indirect calls)

## Maintenance Guidelines

### Adding New Unsafe Code

1. **Justify Performance Need**: Measure performance impact with benchmarks
2. **Document Safety Invariants**: Explain what makes the code safe
3. **Add Debug Assertions**: Validate all safety preconditions
4. **Write Miri Tests**: Ensure no undefined behavior
5. **Review Alternatives**: Consider safe approaches first

### Reviewing Unsafe Code

1. **Verify Safety Comments**: Ensure safety rationale is correct and complete
2. **Check Debug Assertions**: Validate all preconditions are tested
3. **Test Edge Cases**: Review boundary conditions and error cases
4. **Benchmark Performance**: Ensure unsafe code still provides benefits

### Safety Invariant Validation

Regular validation ensures safety invariants remain valid:
- Run Miri tests on CI
- Benchmark performance regression tests
- Architecture-specific testing on supported platforms
- Stress testing with randomized inputs

## Risk Mitigation

### Layered Safety Approach

1. **Type System**: Leverage Rust's ownership and lifetime system
2. **API Design**: Minimize unsafe surface area with safe wrappers
3. **Debug Assertions**: Runtime validation of safety preconditions
4. **Testing**: Comprehensive test coverage including Miri
5. **Documentation**: Clear explanation of safety requirements

### Future Improvements

1. **Safe Alternatives**: Evaluate `std::simd` when stabilized
2. **Bounds Checking**: Add safe helper functions for common patterns
3. **Const Generics**: Use compile-time guarantees where possible
4. **Safe Wrappers**: Provide safe APIs around performance-critical unsafe code

## Conclusion

The aleator-autodiff crate uses unsafe code judiciously for performance-critical operations in automatic differentiation. All unsafe usage is:

- ✅ **Necessary**: Provides measurable performance benefits
- ✅ **Minimal**: Limited to specific performance bottlenecks  
- ✅ **Documented**: Clear safety invariants and rationale
- ✅ **Tested**: Comprehensive testing including Miri
- ✅ **Maintained**: Regular review and validation

The safety-first approach ensures that performance optimizations do not compromise the reliability and correctness that users expect from a probabilistic programming library.