# Python-Rust Context Bridging Implementation Plan

## Executive Summary

This document outlines the plan to implement proper Python-Rust context bridging for HMC (Hamiltonian Monte Carlo) in aleator-py using an enum-based dynamic dispatch approach. This will replace the current temporary hardcoded model implementation with a solution that allows Python functions to be executed within Rust's HMC sampler while maintaining performance, safety, and idiomatic code.

## Background and Motivation

### Current State
- HMC is implemented in Rust and requires gradient computation via the burn backend
- Python bindings expose HMC but use hardcoded models instead of executing Python callables
- This limitation exists because of complex lifetime constraints when passing Rust contexts to Python

### The Core Challenge
1. **Lifetime Constraints**: Rust's `Program::call` receives `&mut Context<B>` with a limited lifetime that cannot be easily wrapped in PyO3 objects
2. **Generic Type Limitations**: PyO3 doesn't support generic Python classes, but Rust's Context is generic over backend types
3. **Backend Type Safety**: Different backends (Native vs Burn) require different distribution method calls

### Why This Matters
- Users expect to define models in Python and have them work with HMC
- The current hardcoded approach is not maintainable or user-friendly
- Proper bridging enables the full power of gradient-based inference in Python

## Proposed Solution: Enum-Based Dynamic Dispatch

### Architecture Overview

```rust
#[pyclass(name = "MCMCContext")]
pub struct PyMCMCContext {
    backend_type: BackendType,
    ctx_ptr: *mut std::ffi::c_void,  // Opaque pointer, cast based on backend_type
    // Safety: Track validity to prevent use-after-free
    is_valid: bool,
}

enum BackendType {
    Native,
    Burn,
}
```

### Why This Approach?

1. **Single Python Interface**: Users see one `MCMCContext` class regardless of backend
2. **Minimal Performance Impact**: Only one enum match per method call (1-2 CPU cycles)
3. **Type Safety**: Backend type is tracked and checked at runtime
4. **Extensibility**: Easy to add new backends without changing the Python API
5. **Proven Pattern**: Similar to how Python distributions already handle multiple backends

### Performance Considerations

The enum dispatch overhead is negligible compared to:
- Python function call overhead (~100s of cycles)
- Distribution sampling computation (~1000s of cycles)  
- Gradient computation in HMC (~10,000s of cycles)

## Implementation Plan

### Phase 1: Create Unified PyMCMCContext

**Goal**: Implement a single PyMCMCContext that works with both Native and Burn backends.

1. **Rename existing PyMCMCContext**
   - Move current implementation to a backup or remove if not needed
   - This allows us to create the new unified version

2. **Implement new PyMCMCContext**
   ```rust
   #[pyclass(name = "MCMCContext")]
   pub struct PyMCMCContext {
       backend_type: BackendType,
       ctx_ptr: *mut std::ffi::c_void,
       backend_ptr: *mut std::ffi::c_void,  // For observe operations
       is_valid: bool,
   }
   ```

3. **Add constructor variants**
   - `from_native_context(ctx: *mut MCMCContext<NativeBackend<f64>>)`
   - `from_burn_context(ctx: *mut Context<BurnBackend<...>>)`

4. **Implement unified methods**
   - `sample()`: Dispatch to appropriate distribution method based on backend_type
   - `observe()`: Handle value tensor creation for the correct backend
   - `enter_scope()` / `exit_scope()`: Work identically for both backends
   - `backend()`: Return appropriate PyNativeBackend or PyBurnBackend

5. **Add safety mechanisms**
   - Check `is_valid` flag before any operation
   - Set `is_valid = false` when context lifetime ends
   - Clear pointers to prevent accidental reuse

### Phase 2: Update PyBurnProgram

**Goal**: Make PyBurnProgram execute Python callables with the proper context.

1. **Modify PyBurnProgram::call**
   ```rust
   fn call(&self, ctx: &mut Context<BurnBackend<...>>) -> Result<(), ContextError> {
       Python::with_gil(|py| {
           // Create PyMCMCContext wrapping the Rust context
           let py_ctx = PyMCMCContext::from_burn_context(ctx as *mut _);
           
           // Call Python function
           let result = self.callable.call1(py, (py_ctx,))?;
           
           // Invalidate the context to prevent use after return
           py_ctx.invalidate();
           
           Ok(())
       })
   }
   ```

2. **Handle Python exceptions**
   - Catch Python exceptions and convert to ContextError
   - Ensure context is invalidated even on error

3. **Extract parameter information**
   - After model execution, extract parameter names from trace
   - Store for use in result conversion

### Phase 3: Fix Distribution Integration

**Goal**: Ensure distributions work correctly with the unified context.

1. **Update distribution backend detection**
   - When context.backend() is called, return correct backend type
   - Ensure distributions initialize with matching backend

2. **Handle tensor conversions**
   - Native backend: Use `TensorOps::as_scalar()` for f64 values
   - Burn backend: Use proper tensor conversion methods

3. **Test all distribution types**
   - Normal, Beta, Uniform, Gamma, Bernoulli, Categorical
   - Ensure each works with both backends

### Phase 4: Update HMC Result Processing

**Goal**: Properly extract results from HMC sampling with multiple parameters.

1. **Track parameter names**
   - Store parameter names during model execution
   - Map parameter positions to names

2. **Convert MCMCResult<Vec<f64>> to Python dict**
   - Each Vec<f64> contains all parameters for one sample
   - Split by parameter index and create dict with parameter names

3. **Handle hierarchical parameters**
   - Support scoped parameter names (e.g., "group_0/mean")

### Phase 5: Testing and Validation

**Goal**: Ensure the implementation is robust and correct.

1. **Unit tests**
   - Test context creation and invalidation
   - Test each method with both backends
   - Test error cases (invalid context, wrong backend)

2. **Integration tests**
   - Run actual HMC with Python-defined models
   - Test various model types (single param, multi param, hierarchical)
   - Verify results match expected distributions

3. **Performance benchmarks**
   - Measure overhead of dynamic dispatch
   - Compare with hardcoded implementation
   - Ensure performance is acceptable

### Phase 6: Cleanup and Documentation

**Goal**: Polish the implementation for production use.

1. **Remove temporary code**
   - Delete hardcoded models from PyBurnProgram
   - Remove ModelType enum and related logic
   - Clean up thread-local parameter tracking

2. **Run clippy after each file change**
   - Learn and apply repository coding standards
   - Fix all warnings with proper solutions
   - Use `#[allow(...)]` only when justified with comments

3. **Add comprehensive documentation**
   - Document WHY design decisions were made
   - Explain lifetime constraints and safety measures
   - Provide examples of proper usage

4. **Update Python type stubs**
   - Ensure MCMCContext methods are properly typed
   - Add protocol definition for model functions

## Technical Considerations

### Safety and Lifetime Management

The key insight is using the "borrowed context" pattern:
1. During `Program::call`, create a temporary Python object with raw pointers
2. This object is only valid for the duration of the call
3. Python code can use it normally, but it becomes invalid after returning
4. The GIL ensures single-threaded access during the call

### Why Not Alternative Approaches?

1. **Generic PyClass**: Not supported by PyO3
2. **Trait Objects**: Distribution trait is not object-safe
3. **Multiple Classes**: Confusing API for users
4. **Arc<Mutex<Context>>**: Would require changing Rust API

### Error Handling Strategy

1. Check `is_valid` flag on every method call
2. Convert Python exceptions to Rust errors appropriately
3. Ensure cleanup happens even on panic (using drop guards if needed)

## Success Criteria

1. **Functionality**: Python models work correctly with HMC
2. **Performance**: Overhead is less than 1% of total sampling time
3. **Safety**: No segfaults or use-after-free errors
4. **Maintainability**: Code is well-documented and follows repo standards
5. **User Experience**: API is intuitive and Pythonic

## Risks and Mitigations

1. **Risk**: Use-after-free if Python holds context reference
   - **Mitigation**: is_valid flag and runtime checks

2. **Risk**: Performance regression from dynamic dispatch
   - **Mitigation**: Benchmark and optimize hot paths

3. **Risk**: Complex error handling across language boundary
   - **Mitigation**: Comprehensive error conversion and testing

## Timeline Estimate

- Phase 1: 2-3 hours (Create unified PyMCMCContext)
- Phase 2: 2-3 hours (Update PyBurnProgram)
- Phase 3: 1-2 hours (Fix distribution integration)
- Phase 4: 1-2 hours (Update HMC result processing)
- Phase 5: 2-3 hours (Testing and validation)
- Phase 6: 1-2 hours (Cleanup and documentation)

Total: 9-15 hours of focused development

## Conclusion

This plan provides a path to implement proper Python-Rust context bridging that is:
- **Performant**: Minimal overhead from dynamic dispatch
- **Safe**: Careful lifetime management prevents memory errors
- **Maintainable**: Single code path for both backends
- **Idiomatic**: Follows Rust and Python best practices

The enum-based dynamic dispatch approach balances all requirements while providing a clean API for users.