# Thread-Local JIT Implementation Plan

## Overview

This document outlines the implementation of a thread-safe, performant JIT compilation system for NUTS sampling that isolates all unsafe code while minimizing compilation overhead.

## Core Problem

The current implementation suffers from:

1. **Memory corruption** from sharing JIT functions via `Arc<CompiledFunction>`
2. **Complex handle/registry system** that adds unnecessary overhead
3. **Excessive compilation** if we compile on every execution
4. **Thread safety issues** with shared mutable state

## Solution: Thread-Local JIT Caching

### Key Insights

1. **NUTS usage pattern**: Each thread (chain) evaluates the same model thousands of times
2. **Thread isolation**: Cranelift JITModule is not thread-safe, but thread-local storage is perfect
3. **One compilation per thread**: Compile once when first needed, reuse thousands of times
4. **No Arc needed**: Each thread owns its compiled functions exclusively

### Architecture

```
┌────────────────────────────────┐
│                  Public API Layer                   │
│         SafeCompilationService (immutable)          │
│              NUTSAdapter (immutable)                │
└────────────────────────────────┘
                           ↓
┌────────────────────────────────┐
│              Thread-Local Execution Layer           │
│                ThreadLocalExecutor                  │
│   - Thread-local cache of compiled functions        │
│   - One compilation per model per thread            │
│   - Automatic cleanup on thread exit                │
└────────────────────────────────┘
                           ↓
┌────────────────────────────────┐
│            JIT Module (Unsafe Isolated)             │
│   - All unsafe code contained here                  │
│   - Safe public interface only                      │
│   - Cranelift compilation                           │
│   - Function pointer management                     │
└────────────────────────────────┘
```

## Implementation Steps

### Step 1: Write Implementation Plan (This Document)

Define the complete architecture and implementation approach.

### Step 2: Clean Up Old Implementation

**Files to DELETE:**

```
crates/aleator-autodiff/src/
├── jit/
│   ├── handle.rs          # DELETE - overly complex handle system
│   └── executor.rs        # DELETE - registry-based executor
├── execution/
│   └── context.rs         # DELETE - obsolete IsolatedExecutionContext
```

**Why delete these:**

- `handle.rs`: JitHandle/JitRegistry adds unnecessary complexity
- `executor.rs`: JitExecutor with RefCell<Registry> doesn't work with Arc
- `context.rs`: IsolatedExecutionContext incompatible with new design

### Step 3: Implement Thread-Local Executor

**NEW FILE: `src/execution/thread_local.rs`**

```rust
//! Thread-local JIT function caching for high-performance execution.
//!
//! This module provides a thread-safe execution model where each thread
//! maintains its own cache of compiled functions, eliminating the need
//! for synchronization while ensuring memory safety.

use std::cell::RefCell;
use std::collections::HashMap;
use crate::compilation::CompilationGraph;
use crate::infrastructure::errors::AutodiffError;

thread_local! {
    static EXECUTOR: RefCell<ThreadLocalExecutor> =
        RefCell::new(ThreadLocalExecutor::new());
}

struct ThreadLocalExecutor {
    /// Cache mapping graph hash to compiled function
    cache: HashMap<u64, jit::OwnedJitFunction>,
    /// Statistics for monitoring
    stats: ExecutorStats,
}

struct ExecutorStats {
    compilations: usize,
    executions: usize,
    cache_hits: usize,
    cache_misses: usize,
}

impl ThreadLocalExecutor {
    pub fn execute(
        graph: &CompilationGraph,
        params: &[f64]
    ) -> Result<(f64, Vec<f64>), AutodiffError> {
        EXECUTOR.with(|executor| {
            let mut exec = executor.borrow_mut();

            // Get cached function or compile
            let hash = graph.content_hash();
            let function = match exec.cache.get(&hash) {
                Some(func) => {
                    exec.stats.cache_hits += 1;
                    func
                },
                None => {
                    exec.stats.cache_misses += 1;
                    exec.stats.compilations += 1;

                    // Compile and cache
                    let func = jit::compile_graph(graph)?;
                    exec.cache.entry(hash).or_insert(func)
                }
            };

            // Execute
            exec.stats.executions += 1;
            jit::execute_function(function, params)
        })
    }
}
```

### Step 4: Redesign JIT Module Interface

**UPDATE: `src/jit/mod.rs`**

```rust
//! JIT compilation module with all unsafe code isolated.
//!
//! This module provides a safe interface for JIT compilation while
//! keeping all unsafe operations internal.

// Private modules - no unsafe code leaks out
mod compiler;
mod safe_ffi;
mod owned;

// Only safe types exported
pub(crate) use owned::OwnedJitFunction;

/// Compile a computation graph into an owned JIT function.
pub(crate) fn compile_graph(
    graph: &CompilationGraph
) -> Result<OwnedJitFunction, CompilationError> {
    // Fresh compiler for each compilation (memory isolation)
    let mut compiler = compiler::create_compiler();
    compiler.compile(graph)
}

/// Execute a compiled function with parameters.
pub(crate) fn execute_function(
    function: &OwnedJitFunction,
    params: &[f64]
) -> Result<(f64, Vec<f64>), ExecutionError> {
    function.execute(params)
}
```

**NEW FILE: `src/jit/owned.rs`**

```rust
//! Owned JIT function wrapper that manages lifetime and safety.

use super::safe_ffi::JitFunction;
use cranelift_jit::JITModule;

/// Owns a JIT function and its executable memory.
pub(crate) struct OwnedJitFunction {
    function: JitFunction,
    _module: JITModule,  // Keeps memory alive
    param_count: usize,
}

impl OwnedJitFunction {
    pub(super) fn new(
        function: JitFunction,
        module: JITModule,
        param_count: usize
    ) -> Self {
        Self {
            function,
            _module: module,
            param_count,
        }
    }

    pub(crate) fn execute(
        &self,
        params: &[f64]
    ) -> Result<(f64, Vec<f64>), ExecutionError> {
        // Validate
        if params.len() != self.param_count {
            return Err(ExecutionError::ParameterCountMismatch);
        }

        // Execute (unsafe encapsulated)
        let mut gradients = vec![0.0; self.param_count];
        let log_prob = self.function.call(params, &mut gradients);

        // Validate results
        if !log_prob.is_finite() {
            return Err(ExecutionError::NonFiniteResult);
        }

        Ok((log_prob, gradients))
    }
}
```

### Step 5: Update Service Layer

**UPDATE: `src/orchestration/service.rs`**

```rust
impl SafeCompilationService {
    // Takes immutable &self - thread-safe!
    pub fn execute(
        &self,  // <- Changed from &mut self
        model: &CompiledModel,
        parameters: &[f64]
    ) -> Result<Vec<f64>, ServiceError> {
        // Validate
        Self::validate_parameters(parameters, self.safety_level)?;

        // Execute using thread-local caching
        let (log_prob, gradients) =
            ThreadLocalExecutor::execute(&model.graph, parameters)?;

        // Format result for NUTS
        let mut result = Vec::with_capacity(gradients.len() + 1);
        result.push(log_prob);
        result.extend_from_slice(&gradients);

        Ok(result)
    }
}
```

### Step 6: Update API Layers

**UPDATE: `src/api/reverse_mode.rs`**

Remove JitCompiler, simplify to just use ThreadLocalExecutor:

```rust
pub struct ReverseModeAlgorithm {
    config: ReverseModeConfig,
    tracer: GraphTracer,
    optimizer: GraphOptimizer,
    // Remove: compiler, executor
}

impl ReverseModeAlgorithm {
    pub fn compile(
        &mut self,
        mut trace: Graph
    ) -> Result<CompilationGraph, AutodiffError> {
        // Optimize if enabled
        if self.config.enable_jit_optimization {
            self.optimizer.optimize(&mut trace);
        }

        // Return compilation graph (actual JIT happens lazily)
        Ok(CompilationGraph::from(trace))
    }

    pub fn execute(
        &self,
        graph: &CompilationGraph,
        params: &[f64]
    ) -> Result<(f64, Vec<f64>), AutodiffError> {
        ThreadLocalExecutor::execute(graph, params)
    }
}
```

## Benefits of This Design

### Safety

- **All unsafe isolated**: Only in `jit/` module, never exposed
- **No Arc sharing**: Eliminates root cause of memory corruption
- **Thread isolation**: Each thread owns its memory exclusively
- **RAII cleanup**: Automatic when thread exits

### Performance

- **Minimal compilations**: One per model per thread (not per execution)
- **No synchronization**: Thread-local needs no locks
- **Fast lookup**: O(1) hash-based cache
- **Predictable**: First execution compiles, rest use cache

### Simplicity

- **No complex registry**: Just a HashMap in thread-local storage
- **No handle lifecycle**: Functions owned by thread
- **Clear boundaries**: Safe/unsafe separation obvious
- **Minimal code**: ~300 lines total implementation

## Testing Strategy

1. **Unit tests**
   - Thread-local caching behavior
   - Compilation happens once per thread
   - Cache invalidation on different graphs

2. **Integration tests**
   - NUTS with multiple chains
   - Verify each thread compiles once
   - Correct gradient computation

3. **Stress tests**
   - Extreme parameter values
   - Memory pressure scenarios
   - Thread spawn/exit patterns

4. **Benchmarks**
   - Measure compilation overhead
   - Compare to unsafe version
   - Verify <1% performance impact

## Success Metrics

- **Safety**: Zero unsafe code outside `jit/` module
- **Compilations**: Exactly 1 per model per thread
- **Performance**: <1% overhead vs current implementation
- **Code size**: <500 lines of new code
- **Memory**: No leaks, proper cleanup

## Timeline

1. **Hour 1-2**: Clean up old implementation
2. **Hour 3-4**: Implement thread-local executor
3. **Hour 5-6**: Redesign JIT module interface
4. **Hour 7-8**: Update service and API layers
5. **Hour 9-10**: Testing and validation

Total: ~10 hours of focused implementation work

## Risks and Mitigations

| Risk                    | Mitigation                       |
| ----------------------- | -------------------------------- |
| Thread-local overhead   | Benchmark to verify negligible   |
| Memory usage per thread | Add cache size limits if needed  |
| Compilation failures    | Graceful error propagation       |
| Cache invalidation      | Use content hash for correctness |

## Conclusion

This thread-local design provides the optimal balance of safety, performance, and simplicity for NUTS sampling. It eliminates the memory corruption issues while maintaining high performance through intelligent caching.
