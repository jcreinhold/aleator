# Autodiff JIT Compiler Vertical Slice Architecture - Implementation Plan

## Executive Summary

This document provides a comprehensive implementation plan for restructuring the aleator-autodiff JIT compiler from its current horizontal layered architecture to a **"screamingly obvious" vertical slice architecture**. Each vertical slice represents a complete, self-contained differentiation strategy from model definition to gradient computation.

## Background & Motivation

### Current State Problems

The existing autodiff compiler suffers from several architectural antipatterns:

1. **Horizontal Layering**: The current architecture follows layers (API → Compiler → Runtime) with unclear boundaries between phases. This makes it difficult to understand complete flows from input to output.

2. **Mixed Responsibilities**: Modules handle multiple concerns - e.g., `graph_compiler/mod.rs` handles graph traversal, IR generation, AND optimization in a single 500+ line file.

3. **Tight Coupling**: Forward/backward passes are tightly coupled to Cranelift internals, making it impossible to add alternative backends or strategies.

4. **Poor Error Recovery**: Extensive use of `panic!` and `unwrap()` with no graceful fallback when JIT compilation fails.

5. **Performance Issues**: No function caching, frequent allocations during graph construction, SIMD only for transforms (not gradient accumulation).

### Why Vertical Slices?

Vertical slice architecture provides several key benefits:

- **Comprehension**: Each slice tells a complete story from start to finish
- **Independence**: Slices can be developed, tested, and optimized in isolation
- **Extensibility**: New differentiation strategies are trivial to add
- **Fallback**: Natural degradation path when primary strategy fails
- **Performance**: Each slice can be optimized for its specific use case

## Design Principles

### 1. Simple Made Easy

Following Rich Hickey's philosophy, we maintain simple abstractions that do one thing well. Each slice has a single, clear responsibility.

### 2. Screamingly Obvious

The architecture should be so clear that its correctness is obvious. A new developer should understand any slice in under 10 minutes.

### 3. Fail Gracefully

Every slice should have a fallback path. If JIT compilation fails, fall back to tape-based. If that fails, use finite differences.

### 4. Performance by Default

The happy path should be fast. Optimizations should be automatic, not requiring user configuration.

## Architecture Overview

```
compiler/
├── slices/                    # Vertical slices - each is complete
│   ├── reverse_mode/          # Primary NUTS strategy
│   ├── forward_mode/          # For few-to-many mappings
│   ├── tape_based/           # Fallback & debugging
│   └── symbolic/             # Analytical gradients
│
├── shared/                    # Shared infrastructure
│   ├── ir/                   # Common graph representation
│   ├── codegen/              # Code generation utilities
│   └── math/                 # Mathematical functions
│
└── runtime/                   # Execution support
    ├── cache.rs              # Function caching
    └── memory.rs             # Memory pooling
```

## Phase 1: Foundation (✅ COMPLETED)

### What We Built

1. **Directory Structure**: Created the vertical slice architecture with clear separation between slices and shared components.

2. **Slice Interface**: Defined the `DifferentiationSlice` trait that all slices implement:

   ```rust
   trait DifferentiationSlice {
       fn trace(&mut self, ctx: &mut GradientContext) -> Result<Trace>;
       fn compile(&mut self, trace: Trace) -> Result<Compiled>;
       fn execute(&self, compiled: &Compiled, params: &[f64]) -> Result<(f64, Vec<f64>)>;
   }
   ```

3. **Tape-Based Fallback**: Implemented a complete tape-based autodiff slice that:
   - Records operations during forward pass
   - Replays tape backwards for gradients
   - Handles constraint transformations correctly
   - Serves as reference implementation for testing

4. **Shared Components**: Extracted mathematical functions and IR representation for reuse across slices.

### Lessons Learned

- **Trait Object Issues**: Initial design with `Box<dyn DifferentiationSlice>` caused issues. Better to use concrete types or enum dispatch.
- **Copy Semantics**: Made `Constraint` derive `Copy` to avoid move errors in graph traversal.
- **Test Early**: Writing tests for tape-based slice immediately caught gradient computation bugs.

## Phase 2: Reverse-Mode Vertical Slice (PENDING)

### Design Goals

The reverse-mode slice is the workhorse for NUTS sampling. It must be:

- **Fast**: JIT compilation to native code
- **Robust**: Handle numerical edge cases
- **Cacheable**: Reuse compiled functions across chains

### Implementation Plan

#### 2.1 Trace Module (`reverse_mode/trace.rs`)

**Purpose**: Convert GradientContext recordings into computation graphs.

**Key Components**:

```rust
pub struct GraphTracer {
    builder: GraphBuilder,
    parameter_map: HashMap<String, NodeId>,
    constant_cache: HashMap<OrderedFloat<f64>, NodeId>,
}

impl GraphTracer {
    pub fn trace_from_context(&mut self, ctx: &mut GradientContext) -> Result<Graph> {
        // 1. Extract graph from context
        // 2. Optimize graph structure (CSE, dead code elimination)
        // 3. Validate graph (no cycles, all deps satisfied)
    }
}
```

**Special Considerations**:

- Cache constants to avoid duplication
- Preserve parameter ordering for gradient output
- Track which nodes contribute to log probability

#### 2.2 Compile Module (`reverse_mode/compile.rs`)

**Purpose**: Generate Cranelift IR from computation graphs.

**Key Components**:

```rust
pub struct JitCompiler {
    cranelift: CraneliftGraphCompiler,
    optimization_level: OptLevel,
    native_functions: Option<NativeFunctionIds>,
}

impl JitCompiler {
    pub fn compile_graph(&mut self, graph: &Graph) -> Result<CompiledFunction> {
        // 1. Analyze parameter access patterns
        // 2. Generate forward pass (compute values)
        // 3. Generate backward pass (compute gradients)
        // 4. Link native math functions if available
        // 5. Finalize and return function pointer
    }
}
```

**Optimization Opportunities**:

- **Parameter Batching**: Process consecutive parameters with SIMD
- **Common Subexpression Elimination**: Reuse computed values
- **Stack Allocation**: Use stack slots for temporaries
- **Native Functions**: Link optimized math functions directly

**Practices to Avoid**:

- Don't generate IR for every constant - use immediate values
- Don't allocate heap memory in hot paths
- Don't emit bounds checks for validated indices

#### 2.3 Execute Module (`reverse_mode/execute.rs`)

**Purpose**: Safely execute compiled functions.

**Key Components**:

```rust
pub struct GradientExecutor {
    memory_pool: MemoryPool,
    thread_local_workspace: RefCell<Workspace>,
}

impl GradientExecutor {
    pub fn execute(
        &self,
        compiled: &CompiledFunction,
        params: &[f64]
    ) -> Result<(f64, Vec<f64>)> {
        // 1. Validate parameter count
        // 2. Acquire workspace from pool
        // 3. Call compiled function
        // 4. Check for NaN/Inf in results
        // 5. Return results, release workspace
    }
}
```

**Safety Considerations**:

- Validate all inputs before calling unsafe function pointer
- Use guard pages to catch stack overflows
- Check for numerical issues in outputs
- Clean up resources even on panic

#### 2.4 Optimize Module (`reverse_mode/optimize.rs`)

**Purpose**: Graph-level optimizations before compilation.

**Key Optimizations**:

```rust
pub fn optimize_graph(graph: &mut Graph) -> OptimizationStats {
    let mut stats = OptimizationStats::default();

    // 1. Constant folding
    stats.constants_folded = fold_constants(graph);

    // 2. Dead code elimination
    stats.dead_nodes_removed = eliminate_dead_code(graph);

    // 3. Common subexpression elimination
    stats.cse_merges = eliminate_common_subexpressions(graph);

    // 4. Algebraic simplification (x*1 → x, x+0 → x)
    stats.algebraic_simplifications = simplify_algebraic(graph);

    // 5. Strength reduction (x^2 → x*x, exp(log(x)) → x)
    stats.strength_reductions = reduce_strength(graph);

    stats
}
```

### Testing Strategy

1. **Gradient Correctness**: Compare against tape-based implementation
2. **Numerical Stability**: Test with extreme values, near-zero, near-infinity
3. **Performance Regression**: Benchmark against current implementation
4. **Memory Safety**: Run under valgrind/ASAN
5. **Thread Safety**: Test parallel chain execution

## Phase 3: Function Caching (PENDING)

### Design Goals

Cache compiled functions to avoid recompilation overhead, especially important for:

- Parallel chains running the same model
- Warm-start scenarios
- Hyperparameter tuning with similar models

### Implementation Plan

```rust
pub struct FunctionCache {
    cache: Arc<RwLock<LruCache<ModelSignature, Arc<CompiledFunction>>>>,
    max_size_bytes: usize,
    current_size_bytes: AtomicUsize,
}

impl FunctionCache {
    pub fn get_or_compile(
        &self,
        signature: &ModelSignature,
        compile_fn: impl FnOnce() -> Result<CompiledFunction>
    ) -> Result<Arc<CompiledFunction>> {
        // 1. Check cache for existing function
        // 2. If miss, compile and insert
        // 3. Evict LRU entries if over size limit
        // 4. Return Arc for shared ownership
    }
}
```

### Cache Key Design

The cache key must uniquely identify a model structure:

```rust
#[derive(Hash, Eq, PartialEq)]
pub struct ModelSignature {
    // Graph structure hash (topology + operations)
    structure_hash: u64,
    // Parameter constraints
    constraints: Vec<Constraint>,
    // Distribution types and parameters
    distributions: Vec<DistributionType>,
    // Optimization level
    opt_level: OptLevel,
}
```

### Eviction Strategy

- **LRU with Size Tracking**: Evict least recently used when cache exceeds size limit
- **Reference Counting**: Don't evict functions still in use (Arc strong count > 1)
- **TTL**: Optional time-to-live for development/debugging

## Phase 4: Advanced Slices (FUTURE)

### Forward-Mode Slice

**Use Cases**:

- Models with few parameters but many outputs
- Jacobian computation
- Sensitivity analysis

**Implementation Notes**:

- Use dual numbers for automatic differentiation
- Batch multiple directional derivatives
- Optimize for vectorized operations

### Mixed-Mode Slice

**Use Cases**:

- Models with specific sparsity patterns
- Hierarchical models with block structure
- Optimal for certain graph topologies

**Implementation Notes**:

- Analyze graph to determine optimal strategy per subgraph
- Use forward mode for fan-out, reverse for fan-in
- Coordinate between modes at boundaries

### Symbolic Slice

**Use Cases**:

- Simple models with closed-form derivatives
- Verification of numerical methods
- Educational/debugging purposes

**Implementation Notes**:

- Expression tree representation
- Symbolic differentiation rules
- Expression simplification
- Code generation for efficient evaluation

## Phase 5: Migration & Integration (FUTURE)

### Migration Strategy

1. **Parallel Implementation**: Keep old system working while building new
2. **Feature Flag**: Add `vertical_slices` feature to opt-in
3. **Gradual Rollout**: Start with tape-based, add JIT slices incrementally
4. **A/B Testing**: Compare performance and correctness
5. **Deprecation**: Mark old system deprecated after validation
6. **Removal**: Remove old system in major version bump

### Integration Points

#### NUTS Integration (`aleator-nuts`)

```rust
// Old
let adapter = NUTSAutodiffAdapter::new(model, num_params);

// New - automatic slice selection
let adapter = NUTSAutodiffAdapter::builder()
    .model(model)
    .num_params(num_params)
    .slice_selector(SliceSelector::auto())
    .build();
```

#### Python Bindings (`aleator-py`)

```python
# Expose slice selection to Python
class GradientEngine:
    def __init__(self, strategy="auto"):
        self.strategy = strategy

    def compile(self, model):
        # Select best slice based on model characteristics
        if strategy == "auto":
            slice = select_optimal_slice(model)
        return slice.compile(model)
```

## Performance Targets

Based on current benchmarks and analysis:

### Compilation Time

- **Simple Models** (< 10 params): < 1ms
- **Moderate Models** (10-100 params): < 10ms
- **Complex Models** (100-1000 params): < 100ms
- **With Caching**: < 0.1ms for cache hits

### Execution Time

- **Gradient Computation**: Within 2x of hand-written code
- **Memory Allocation**: Zero allocations in hot path
- **Parallel Scaling**: Linear up to core count

### Memory Usage

- **Per-Chain Overhead**: < 1KB
- **Compiled Function Size**: < 100KB typical
- **Cache Size**: Configurable, default 100MB

## Risk Mitigation

### Technical Risks

1. **Cranelift API Changes**
   - Mitigation: Pin version, abstract interface

2. **Performance Regression**
   - Mitigation: Comprehensive benchmarking, A/B testing

3. **Numerical Instability**
   - Mitigation: Extensive testing, fallback strategies

4. **Memory Leaks**
   - Mitigation: RAII, reference counting, leak detection in CI

### Project Risks

1. **Scope Creep**
   - Mitigation: Strict phase boundaries, defer nice-to-haves

2. **Breaking Changes**
   - Mitigation: Feature flags, gradual migration

3. **Maintenance Burden**
   - Mitigation: Comprehensive documentation, clean interfaces

## Success Metrics

### Quantitative

- ✅ All existing tests pass
- ✅ No performance regression (within 5%)
- ✅ Memory usage reduced by 20%
- ✅ Compilation time reduced by 50% with caching
- ✅ Zero memory leaks detected

### Qualitative

- ✅ New developer understands architecture in < 10 minutes
- ✅ Adding new slice requires < 500 lines of code
- ✅ Error messages are actionable
- ✅ Debugging is straightforward
- ✅ Code is "boringly obvious"

## Lessons Learned So Far

### What Worked Well

1. **Tape-Based First**: Building the simple implementation first provided:
   - Reference implementation for testing
   - Clear understanding of requirements
   - Immediate fallback option

2. **Vertical Organization**: Each slice being self-contained makes:
   - Testing easier
   - Responsibilities clear
   - Development parallelizable

3. **Shared Infrastructure**: Extracting common components prevents:
   - Code duplication
   - Inconsistent implementations
   - Maintenance nightmares

### What To Avoid

1. **Over-Abstraction**: Don't create abstractions until you have 3+ use cases
2. **Premature Optimization**: Get it working, then make it fast
3. **Complex Type Hierarchies**: Rust works better with composition than inheritance
4. **Ignoring Errors**: Every Result should be handled, not unwrapped
5. **Global State**: Use explicit context passing instead

## Next Steps

### Immediate (This Week)

1. Complete reverse-mode trace module
2. Port existing Cranelift compilation logic
3. Add gradient correctness tests
4. Benchmark against current implementation

### Short Term (This Month)

1. Implement function caching
2. Add parallel chain tests
3. Create migration guide
4. Update documentation

### Long Term (This Quarter)

1. Implement forward-mode slice
2. Add symbolic differentiation
3. Python bindings integration
4. Deprecate old system

## Appendix: Code Examples

### Example: Using the New Architecture

```rust
// Automatic slice selection based on model
let mut selector = SliceSelector::new();
let slice = selector.select_for_model(&model)?;

// Compile once, execute many times
let compiled = slice.compile(model)?;
for params in parameter_samples {
    let (log_prob, gradients) = slice.execute(&compiled, &params)?;
    // Use gradients for NUTS...
}
```

### Example: Custom Slice Implementation

```rust
pub struct MyCustomSlice {
    config: MyConfig,
}

impl DifferentiationSlice for MyCustomSlice {
    type Config = MyConfig;
    type Trace = MyTrace;
    type Compiled = MyCompiled;

    fn trace(&mut self, ctx: &mut GradientContext) -> Result<Self::Trace> {
        // Custom tracing logic
    }

    fn compile(&mut self, trace: Self::Trace) -> Result<Self::Compiled> {
        // Custom compilation
    }

    fn execute(&self, compiled: &Self::Compiled, params: &[f64]) -> Result<(f64, Vec<f64>)> {
        // Custom execution
    }
}
```

### Example: Fallback Chain

```rust
let chain = FallbackChain::new(ReverseModeSlice::new(config))
    .with_fallback(TapeBasedSlice::new(Default::default()))
    .with_fallback(FiniteDifferenceSlice::new(1e-8));

// Automatically falls back if primary fails
let result = chain.differentiate(ctx, params)?;
```

## Conclusion

The vertical slice architecture represents a fundamental improvement in how we structure the autodiff compiler. By making each differentiation strategy self-contained and obvious, we achieve better maintainability, extensibility, and performance. The phased implementation approach ensures we can deliver value incrementally while maintaining system stability.

The key insight is that **clarity beats cleverness**. A "screamingly obvious" architecture that anyone can understand and extend is worth more than a complex system that only experts can modify. This restructuring sets the foundation for years of future development and optimization.
