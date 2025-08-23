# Implementation Plan: Safe, Performant Autodiff for NUTS

## Overview

Complete rewrite of aleator-autodiff to eliminate memory safety issues while maintaining high performance for NUTS sampling. No backward compatibility concerns - this is pre-release software.

## Core Requirements

1. **Memory Safety**: No shared JIT pointers, isolated execution contexts
2. **Performance**: <1% regression vs current implementation
3. **Simplicity**: Minimal code, clear architecture, obvious organization
4. **NUTS Focus**: Optimize specifically for reverse-mode autodiff for NUTS

## Implementation Phases

### Phase 1: Safety Foundation (In Progress)

**Goal**: Eliminate Arc<CompiledFunction> pattern causing memory corruption

**Tasks**:

- [x] Remove Arc<CompiledFunction> from CompiledModel
- [x] Update SafeCompilationService to return only CompilationGraph
- [x] Modify NUTS adapter to create fresh execution contexts
- [ ] Validate no Arc<CompiledFunction> remains in codebase
- [ ] Run tests to ensure functionality preserved

**Status**: Core changes complete, need validation

### Phase 2: Delete Dangerous Code (1 day)

**Goal**: Remove all unsafe caching and redundant implementations

**Tasks**:

- [ ] Delete src/runtime/cache/ entirely
- [ ] Delete src/compiler/runtime/cache.rs
- [ ] Remove all function pointer caching
- [ ] Delete placeholder files in shared/
- [ ] Remove unused algorithm implementations

### Phase 3: Simplify Memory (2 days)

**Goal**: Replace custom allocators with standard Rust collections

**Tasks**:

- [ ] Delete all custom arena allocators
- [ ] Remove stack slot pools
- [ ] Replace with Vec/Box throughout
- [ ] Delete runtime/memory/ directory
- [ ] Consolidate to single memory strategy

### Phase 4: Clean Architecture (2 days)

**Goal**: Reorganize into clear, simple structure

**New Structure**:

```
src/
├── api/           # Public interface only
├── compilation/   # Graph compilation (pure, safe)
├── execution/     # Isolated execution contexts
└── jit/          # All unsafe code isolated here
```

**Tasks**:

- [ ] Create new directory structure
- [ ] Move files to proper locations
- [ ] Update all imports
- [ ] Delete old directories
- [ ] Minimize public API surface

### Phase 5: Isolate Unsafe (1 day)

**Goal**: Contain all unsafe code in jit module

**Tasks**:

- [ ] Move all unsafe blocks to jit/
- [ ] Create safe public interface
- [ ] Document safety invariants
- [ ] Remove unnecessary unsafe
- [ ] Ensure no unsafe leaks out

### Phase 6: Performance Validation (1 day)

**Goal**: Verify performance maintained

**Tasks**:

- [ ] Benchmark NUTS throughput
- [ ] Measure compilation times
- [ ] Check memory usage
- [ ] Stress test with extreme parameters
- [ ] Document performance results

## Key Design Decisions

### What We Keep

- Cranelift for JIT compilation
- CompilationGraph caching (safe)
- NUTS integration
- Core reverse-mode algorithm

### What We Delete

- ALL custom memory allocators
- ALL function pointer caching
- ALL placeholder/fake code
- Multiple algorithm variants
- Complex pooling systems
- Optional safety checks

### What We Simplify

- One cache (CompilationGraph only)
- One memory strategy (Rust's)
- One math implementation
- Always-on validation

## Success Metrics

### Safety

- Zero Arc<CompiledFunction> usage
- All unsafe in jit/ module only
- No custom allocators
- Mandatory validation
- No shared JIT pointers

### Performance

- NUTS: >950K samples/sec (current: 1M)
- Compilation: <100ms
- Memory: <12MB per context
- Cache hit rate: >90%

### Simplicity

- <5000 lines of code total
- <10 public API functions
- Single responsibility per module
- Clear module boundaries

## Current Status

### Completed

- Critical safety analysis
- Design coherence analysis
- Safety-first architecture design
- Phase 1 core changes (Arc elimination)

### In Progress

- Phase 1 validation
- Testing updated code

### Next Steps

1. Validate Arc<CompiledFunction> fully eliminated
2. Run comprehensive tests
3. Begin Phase 2 (delete dangerous code)

## Risk Mitigation

### Performance Risk

- Benchmark after each phase
- Keep old implementation available
- Profile hot paths
- Optimize only proven bottlenecks

### Correctness Risk

- Extensive testing at each phase
- Stress test with NUTS
- Validate gradients numerically
- Property-based testing

## Timeline

| Phase                 | Duration | Status      |
| --------------------- | -------- | ----------- |
| 1. Safety Foundation  | 1 day    | In Progress |
| 2. Delete Dangerous   | 1 day    | Pending     |
| 3. Simplify Memory    | 2 days   | Pending     |
| 4. Clean Architecture | 2 days   | Pending     |
| 5. Isolate Unsafe     | 1 day    | Pending     |
| 6. Validation         | 1 day    | Pending     |

**Total**: 8 days

## No Compromises

This implementation prioritizes:

1. **Safety** over premature optimization
2. **Simplicity** over flexibility
3. **Correctness** over features
4. **NUTS performance** over general use cases

The result will be a radically simpler, demonstrably safer autodiff compiler optimized specifically for NUTS sampling.
