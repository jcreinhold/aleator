# Autodiff System Cleanup Plan

## Overview
Remove the old register-based autodiff system and supporting functionality that is no longer needed with the direct compiler approach.

## Files to Remove

### 1. Old Compilation System
- [ ] `src/autodiff/compilation/` (entire directory)
  - `adapter.rs`
  - `backward_v2.rs` 
  - `compiler/` (entire subdirectory)
  - `compiler_v2.rs`
  - `ir.rs`
  - `ir_v2.rs`
  - `trace.rs`

### 2. Old Adapter System
- [ ] `src/autodiff/nuts_adapter.rs`

### 3. Unused Optimizations
- [ ] `src/autodiff/optimizations/` (entire directory)
  - `cse.rs`
  - `fusion.rs`
  - `vectorize.rs`

### 4. Unused Infrastructure
- [ ] `src/autodiff/parameter_registry.rs`
- [ ] `src/autodiff/parameter_space.rs`
- [ ] `src/autodiff/signature.rs`
- [ ] `src/autodiff/engine.rs`
- [ ] `src/autodiff/memory/` (entire directory)
- [ ] `src/autodiff/safe_math.rs`
- [ ] `src/autodiff/stable_accumulation.rs`
- [ ] `src/autodiff/sufficient_stats.rs`

### 5. Files to Keep (Direct Compiler)
- [x] `src/autodiff/direct/` (entire directory) - **KEEP**
- [x] `src/autodiff/context.rs` - **KEEP** (but clean up old imports)
- [x] `src/autodiff/error.rs` - **KEEP**
- [x] `src/autodiff/debug.rs` - **KEEP** (if used)

### 6. Tests to Remove/Update
- [ ] Remove tests that only test old system
- [ ] Update integration tests to use direct compiler only

## Module Updates Required

### `src/autodiff/mod.rs`
- Remove exports for deleted modules
- Update documentation 
- Clean up API exports

### `src/autodiff/context.rs`
- Remove imports from deleted modules
- Clean up any old system integration

### `src/nuts/algorithm.rs`
- Already using direct compiler - no changes needed

## Verification Steps
1. [ ] Run all tests to ensure nothing breaks
2. [ ] Check that NUTS still works with direct compiler
3. [ ] Verify unified interface still works
4. [ ] Check that no old system code paths are used

## Benefits
- Simplified codebase 
- Eliminated register synchronization bugs permanently
- Reduced maintenance burden
- Clearer architecture following "Simple Made Easy"