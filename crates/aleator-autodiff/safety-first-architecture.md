# Safety-First Architecture for Aleator-Autodiff

## Executive Summary

This document presents a **radically simplified, safety-first architecture** for aleator-autodiff that eliminates unnecessary unsafe code while maintaining required performance for NUTS sampling. By applying Rust's ownership principles properly and avoiding premature optimization, we can achieve **true memory safety with <1% performance impact**.

## Core Safety Principles

### 1. Zero Shared JIT Pointers

**Never share JIT function pointers across contexts**. Each execution gets its own isolated memory space.

### 2. Minimize Unsafe Surface Area

**Isolate genuinely required unsafe code** in a single module with clear safety contracts.

### 3. Leverage Rust's Ownership

**Work with the borrow checker**, not against it. Use Vec, Box, and standard collections.

### 4. Cache Only Pure Data

**Cache immutable compilation graphs**, never executable code or function pointers.

### 5. Mandatory Safety Validation

**Always validate parameters** before JIT execution. No optional safety.

## Proposed Architecture

### Clean Directory Structure

```
crates/aleator-autodiff/src/
├── lib.rs                        # Public API exports only
│
├── api/                          # User-facing interface (minimal)
│   ├── mod.rs                    # Public gradient computation API
│   └── nuts_adapter.rs           # NUTS-specific integration
│
├── compilation/                  # Pure compilation logic (no execution)
│   ├── mod.rs                    # Compilation orchestration
│   ├── graph.rs                  # CompilationGraph (immutable, cacheable)
│   ├── optimizer.rs              # Graph optimization passes
│   └── cache.rs                  # ONLY CompilationGraph caching
│
├── execution/                    # Safe execution management
│   ├── mod.rs                    # Execution orchestration
│   ├── context.rs                # IsolatedExecutionContext (owned memory)
│   └── validator.rs              # Mandatory parameter validation
│
└── jit/                         # All unsafe code isolated here
    ├── mod.rs                    # Safe public interface ONLY
    ├── compiler.rs               # Cranelift integration (internal)
    ├── ffi.rs                    # FFI boundary management (internal)
    └── math.rs                   # Mathematical functions (internal)
```

### Key Design Decisions

#### What We're Keeping

- **Cranelift for JIT** - Proven, maintained, necessary for performance
- **CompilationGraph caching** - Safe, valuable optimization
- **Parameter validation** - Critical for preventing corruption
- **NUTS integration** - Core use case

#### What We're Deleting

- **All custom memory allocators** - Use Vec/Box
- **All function pointer caching** - Too dangerous
- **All placeholder/fake code** - No value
- **Multiple algorithm implementations** - Only reverse-mode for NUTS
- **Complex pooling systems** - Premature optimization
- **Optional safety** - Safety is mandatory

#### What We're Simplifying

- **One cache system** - Only for CompilationGraphs
- **One memory strategy** - Rust's standard allocator
- **One math implementation** - In JIT module
- **One validation approach** - Always on

## Component Specifications

### 1. Public API Layer

```rust
// lib.rs - Entire public API
pub use api::{compile_gradient, GradientFunction};
pub use api::nuts_adapter::NutsAdapter;

// api/mod.rs
/// Compile a computation graph into a gradient function.
/// This is the ONLY public compilation interface.
pub fn compile_gradient(graph: Graph) -> Result<GradientFunction, CompilationError> {
    let compilation_graph = compilation::compile(graph)?;
    Ok(GradientFunction::new(compilation_graph))
}

/// A compiled gradient function (safe wrapper).
pub struct GradientFunction {
    graph: Arc<CompilationGraph>,
}

impl GradientFunction {
    /// Compute gradients for parameters (creates isolated context internally).
    pub fn compute(&self, params: &[f64]) -> Result<(f64, Vec<f64>), ExecutionError> {
        // Create fresh isolated context for this computation
        let context = execution::create_context(&self.graph)?;

        // Validate parameters (mandatory)
        execution::validate_parameters(params)?;

        // Execute in isolated context
        context.compute(params)
    }
}
```

### 2. Compilation Layer (Pure, Safe)

```rust
// compilation/graph.rs
/// Immutable compilation result - safe to cache and share.
#[derive(Clone, Debug)]
pub struct CompilationGraph {
    signature: ModelSignature,
    optimized_ir: OptimizedIR,
    metadata: CompilationMetadata,
    // NO function pointers, NO unsafe fields
}

// compilation/mod.rs
/// Compile graph to CompilationGraph (pure function, no side effects).
pub fn compile(graph: Graph) -> Result<CompilationGraph, CompilationError> {
    // Check cache first
    let signature = graph.signature();
    if let Some(cached) = cache::get(&signature) {
        return Ok(cached);
    }

    // Optimization passes (pure transformations)
    let optimized = optimizer::optimize(graph)?;

    // Create compilation graph (pure data)
    let compilation_graph = CompilationGraph::new(signature, optimized);

    // Cache for future use
    cache::put(compilation_graph.clone());

    Ok(compilation_graph)
}

// compilation/cache.rs
/// Simple, safe cache for CompilationGraphs only.
struct CompilationCache {
    inner: Mutex<LruCache<ModelSignature, Arc<CompilationGraph>>>,
}

impl CompilationCache {
    pub fn get(&self, sig: &ModelSignature) -> Option<Arc<CompilationGraph>> {
        self.inner.lock().unwrap().get(sig).cloned()
    }

    pub fn put(&self, graph: CompilationGraph) {
        let sig = graph.signature.clone();
        self.inner.lock().unwrap().put(sig, Arc::new(graph));
    }
}
```

### 3. Execution Layer (Memory Isolation)

```rust
// execution/context.rs
/// Isolated execution context - owns its memory, cannot be shared.
pub struct IsolatedExecutionContext {
    // Private fields - no public access to internals
    jit_handle: jit::JitHandle,  // Opaque handle from JIT module
    generation: u64,              // For use-after-free detection
}

impl IsolatedExecutionContext {
    /// Compute with mandatory validation.
    pub fn compute(&self, params: &[f64]) -> Result<(f64, Vec<f64>), ExecutionError> {
        // Validation is NOT optional
        validator::validate(params)?;

        // Safe call through JIT module's public interface
        let result = self.jit_handle.execute(params)?;

        // Post-validation in debug mode
        #[cfg(debug_assertions)]
        validator::validate_result(&result)?;

        Ok(result)
    }
}

// execution/mod.rs
/// Create isolated context from compilation graph.
pub fn create_context(graph: &CompilationGraph) -> Result<IsolatedExecutionContext, ExecutionError> {
    // Get fresh JIT compilation (never cached/shared)
    let jit_handle = jit::compile_fresh(&graph.optimized_ir)?;

    Ok(IsolatedExecutionContext {
        jit_handle,
        generation: next_generation(),
    })
}

// execution/validator.rs
/// Mandatory parameter validation - cannot be disabled.
pub fn validate(params: &[f64]) -> Result<(), ValidationError> {
    for (i, &p) in params.iter().enumerate() {
        if !p.is_finite() {
            return Err(ValidationError::NonFinite { index: i, value: p });
        }
    }
    Ok(())
}
```

### 4. JIT Module (Isolated Unsafe Code)

```rust
// jit/mod.rs - ONLY public interface, all safe
/// Opaque handle to JIT-compiled code.
pub struct JitHandle {
    // Private implementation
    inner: JitHandleInner,
}

impl JitHandle {
    /// Execute compiled function safely.
    pub fn execute(&self, params: &[f64]) -> Result<(f64, Vec<f64>), JitError> {
        // All unsafe code hidden inside
        unsafe_impl::execute(&self.inner, params)
    }
}

/// Compile IR to executable code (creates fresh instance).
pub fn compile_fresh(ir: &OptimizedIR) -> Result<JitHandle, JitError> {
    // All unsafe Cranelift usage hidden inside
    unsafe_impl::compile(ir)
}

// jit/compiler.rs - Internal unsafe implementation
mod unsafe_impl {
    use cranelift::prelude::*;

    pub(super) unsafe fn compile(ir: &OptimizedIR) -> Result<JitHandleInner, JitError> {
        // Cranelift compilation - genuinely requires unsafe
        let mut module = JITModule::new(...);
        // ... compilation logic ...
        Ok(JitHandleInner { ... })
    }

    pub(super) unsafe fn execute(
        handle: &JitHandleInner,
        params: &[f64]
    ) -> Result<(f64, Vec<f64>), JitError> {
        // FFI call - genuinely requires unsafe
        let fn_ptr = handle.function_ptr;
        let result = (fn_ptr)(params.as_ptr(), gradients.as_mut_ptr());
        Ok((result, gradients))
    }
}

// No unsafe code leaks outside the jit module!
```

## Memory Management Strategy

### Use Rust's Allocator - It's Excellent

```rust
// ❌ DON'T: Custom arena allocator
struct Arena {
    nodes: Vec<MaybeUninit<Node>>,
    cursor: usize,
}

impl Arena {
    unsafe fn allocate(&mut self) -> *mut Node {
        // Complex, error-prone, unnecessary
    }
}

// ✅ DO: Just use Vec
let mut nodes: Vec<Node> = Vec::with_capacity(expected_size);
nodes.push(Node::new());  // Simple, safe, fast
```

### Why Standard Collections Are Sufficient

1. **Modern allocators are fast** - jemalloc/mimalloc are world-class
2. **Rust eliminates overhead** - No GC, deterministic deallocation
3. **Capacity hints work** - `Vec::with_capacity` prevents reallocation
4. **Simplicity wins** - Less code to maintain and debug

## Caching Strategy

### Cache Only CompilationGraphs

```rust
/// The ONLY cache in the system.
pub struct CompilationCache {
    graphs: LruCache<ModelSignature, Arc<CompilationGraph>>,
    // That's it. No function caching. No pointer caching.
}
```

### Why This Is Sufficient

- **Compilation is expensive** (10-100ms) - worth caching
- **Graphs are immutable** - safe to share via Arc
- **JIT from graph is fast** (<1ms) - no need to cache
- **Memory isolation preserved** - each execution gets fresh context

## Safety Validation Strategy

### Always On, Three Levels

```rust
pub enum ValidationLevel {
    /// Minimum: NaN/Inf checks only (<0.1% overhead)
    Fast,
    /// Standard: Fast + range checks (~1% overhead)
    Standard,
    /// Paranoid: Everything (~5% overhead)
    Paranoid,
}

// BUT: Cannot be disabled entirely!
impl Default for ValidationLevel {
    fn default() -> Self {
        ValidationLevel::Fast  // Always at least Fast
    }
}
```

### Validation Points

1. **Pre-execution** (mandatory) - Catch bad parameters
2. **Post-execution** (debug only) - Catch computation errors
3. **Cache boundaries** - Validate cache integrity

## Migration Strategy

### Phase 1: Stop the Bleeding (Week 1)

1. **Delete dangerous caches**

   ```bash
   rm -rf src/runtime/cache/
   rm src/compiler/runtime/cache.rs
   ```

2. **Fix SafeCompilationService**
   - Remove `Arc<CompiledFunction>` from CompiledModel
   - Return only CompilationGraph

3. **Update NUTS adapter**
   - Create fresh contexts per computation
   - No function sharing

### Phase 2: Simplify Memory (Week 2)

1. **Delete custom allocators**

   ```bash
   rm -rf src/runtime/memory/
   rm src/compiler/jit/stack_slot_pool.rs
   ```

2. **Replace with Vec/Box**
   - Simple, safe, sufficient

### Phase 3: Consolidate Unsafe (Week 3)

1. **Move all unsafe to jit/**
   - Clear boundary
   - Safe public interface

2. **Delete unnecessary unsafe**
   - Remove premature optimizations
   - Keep only FFI/JIT essentials

### Phase 4: Clean Architecture (Week 4)

1. **Reorganize directories**
   - Clear functional boundaries
   - No circular dependencies

2. **Simplify public API**
   - Minimal surface area
   - Hide complexity

## Performance Validation

### Benchmarks to Maintain

| Metric             | Current        | Target         | Acceptable       |
| ------------------ | -------------- | -------------- | ---------------- |
| NUTS throughput    | 1M samples/sec | 1M samples/sec | 950K samples/sec |
| Compilation time   | 50ms           | 50ms           | 100ms            |
| Memory per context | 10MB           | 8MB            | 12MB             |
| Cache hit rate     | 95%            | 95%            | 90%              |

### Performance Testing Strategy

```rust
#[bench]
fn bench_safe_vs_unsafe() {
    // Measure current unsafe implementation
    let unsafe_time = bench_current_implementation();

    // Measure new safe implementation
    let safe_time = bench_safe_implementation();

    // Ensure <1% regression
    assert!(safe_time < unsafe_time * 1.01);
}
```

## Success Criteria

### Safety Metrics

- ✅ Zero `Arc<CompiledFunction>` in codebase
- ✅ All unsafe isolated in `jit/` module
- ✅ No custom memory allocators
- ✅ Mandatory parameter validation
- ✅ No shared JIT pointers

### Simplicity Metrics

- ✅ Single cache implementation
- ✅ Single memory strategy (Rust's)
- ✅ Clear module boundaries
- ✅ Minimal public API
- ✅ < 5000 total lines of code

### Performance Metrics

- ✅ < 1% throughput regression
- ✅ No memory leaks
- ✅ Comparable compilation times
- ✅ Better cache efficiency

## Long-Term Benefits

### Safety

- **No memory corruption** - Impossible by design
- **No use-after-free** - Ownership prevents it
- **Clear error handling** - Result types throughout
- **Predictable behavior** - No hidden shared state

### Maintainability

- **Obvious code organization** - Clear where everything lives
- **Minimal cognitive load** - Simple mental model
- **Easy debugging** - Errors have clear sources
- **Confident refactoring** - Compiler catches mistakes

### Performance

- **Better cache locality** - Simpler memory patterns
- **Easier optimization** - Clear bottlenecks
- **Parallel-ready** - No shared mutable state
- **Future-proof** - Can adopt new Rust features

## Conclusion

This safety-first architecture achieves **true memory safety** without sacrificing performance by:

1. **Eliminating shared JIT pointers** - The root cause of corruption
2. **Embracing Rust's ownership** - Stop fighting the language
3. **Deleting premature optimizations** - Measure first, optimize later
4. **Isolating necessary unsafe code** - Clear boundaries and contracts
5. **Simplifying aggressively** - Less code = fewer bugs

The result is a **radically simpler, demonstrably safer** autodiff compiler that maintains the performance required for effective NUTS sampling while eliminating entire classes of memory safety bugs.

**This is not a compromise** - it's the correct architecture that should have been built from the start.
