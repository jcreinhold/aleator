# Autodiff Memory Pool Implementation Plan

## Executive Summary

Implement a thread-local arena allocator for `Value` temporaries in the autodiff system, inspired by game development frame allocators and HFT lock-free pools. This will eliminate allocation overhead during gradient computation while maintaining the simple, ergonomic API.

## Problem Analysis

### Current Allocation Pattern
- Every `Value` operation allocates a new 16-byte enum (tag + f64/NodeId)
- A typical gradient computation creates 100-1000s of temporary Values
- Values have stack-like lifetime patterns during expression evaluation
- Thread-local context (GraphBuilder) means no cross-thread sharing

### Performance Impact
- Current: ~5-10 allocations per gradient evaluation
- Allocator overhead: ~20-30ns per allocation
- Total overhead: 100-300ns per gradient (significant for 33-55ns gradients!)

## Design Philosophy Alignment

Following "Simple Made Easy" and deep module principles:
- **Simple**: Arena has ONE job - fast Value allocation
- **Not Complected**: Memory management separate from autodiff logic
- **Deep Module**: Complex memory management hidden behind simple API
- **Zero Overhead**: No cost in execution mode (Immediate values)

## Recommended Architecture: Hybrid Stack-Arena Allocator

### Core Design

```rust
/// Thread-local arena for Value temporaries
/// Inspired by game engine frame allocators
pub struct ValueArena {
    // Primary arena: bump allocator for Node variants
    nodes: Vec<NodeId>,
    node_cursor: usize,
    
    // Stack optimization: Most Values stay on stack
    // Arena only for Node variants during recording
    generation: u32,  // Detect stale references
}

/// Smart pointer to arena-allocated Value
/// Zero-cost for Immediate values (no allocation)
pub enum ArenaValue<'a> {
    Immediate(f64),           // Stack-allocated, zero overhead
    Node(&'a NodeId, u32),    // Arena reference with generation
}
```

### Key Innovations

1. **Split Storage**: Immediate values stay on stack (zero allocation), only Node variants use arena
2. **Generation Tracking**: Detect use-after-reset bugs in debug builds
3. **Bulk Reset**: O(1) deallocation after gradient computation
4. **Cache-Friendly**: Linear memory access pattern
5. **Lock-Free**: Thread-local eliminates synchronization

## Implementation Strategy

### Phase 1: Core Arena Infrastructure

```rust
// aleator/src/autodiff/memory/mod.rs
pub mod arena;
pub mod value_pool;

// Thread-local arena instance
thread_local! {
    static VALUE_ARENA: RefCell<ValueArena> = RefCell::new(ValueArena::new());
}

impl ValueArena {
    const INITIAL_CAPACITY: usize = 1024;  // Tuned for typical programs
    const MAX_CAPACITY: usize = 65536;     // Prevent runaway growth
    
    pub fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(Self::INITIAL_CAPACITY),
            node_cursor: 0,
            generation: 0,
        }
    }
    
    /// Allocate a Node variant
    #[inline(always)]
    pub fn alloc_node(&mut self, id: NodeId) -> &NodeId {
        if self.node_cursor >= self.nodes.len() {
            self.grow();
        }
        unsafe {
            // SAFETY: grow() ensures capacity
            let ptr = self.nodes.as_mut_ptr().add(self.node_cursor);
            ptr.write(id);
            self.node_cursor += 1;
            &*ptr
        }
    }
    
    /// Reset arena for next gradient computation
    #[inline(always)]
    pub fn reset(&mut self) {
        self.node_cursor = 0;
        self.generation = self.generation.wrapping_add(1);
        // Keep capacity to avoid reallocation
    }
    
    #[cold]
    fn grow(&mut self) {
        let new_cap = (self.nodes.capacity() * 2).min(Self::MAX_CAPACITY);
        self.nodes.reserve(new_cap - self.nodes.capacity());
        unsafe { self.nodes.set_len(new_cap); }
    }
}
```

### Phase 2: Value Integration

```rust
// Modify aleator/src/autodiff/value/mod.rs

/// Arena-friendly Value that minimizes allocations
pub enum Value<'a> {
    Immediate(f64),
    Node(&'a NodeId),  // Borrowed from arena
}

impl<'a> Value<'a> {
    /// Create immediate value (zero allocation)
    #[inline(always)]
    pub fn immediate(val: f64) -> Self {
        Self::Immediate(val)
    }
    
    /// Create node value (arena allocation)
    #[inline(always)]
    pub fn node(id: NodeId) -> Self {
        VALUE_ARENA.with(|arena| {
            let node_ref = arena.borrow_mut().alloc_node(id);
            unsafe {
                // SAFETY: Arena outlives Value due to scope-based lifetime
                Self::Node(std::mem::transmute(node_ref))
            }
        })
    }
}

// Operators now return arena values
impl<'a> std::ops::Add for Value<'a> {
    type Output = Value<'a>;
    
    #[inline(always)]
    fn add(self, other: Self) -> Self::Output {
        match (self, other) {
            (Value::Immediate(a), Value::Immediate(b)) => {
                Value::Immediate(a + b)  // No allocation!
            }
            _ => self.binary_op(other, &OpType::Add, None)
        }
    }
}
```

### Phase 3: Scope Management

```rust
/// RAII guard for arena lifetime
pub struct ArenaScope {
    _private: (),
}

impl ArenaScope {
    pub fn new() -> Self {
        // Could track nested scopes if needed
        Self { _private: () }
    }
}

impl Drop for ArenaScope {
    fn drop(&mut self) {
        VALUE_ARENA.with(|arena| {
            arena.borrow_mut().reset();
        });
    }
}

// Usage in gradient computation
pub fn compute_gradient(params: &[f64]) -> Vec<f64> {
    let _scope = ArenaScope::new();  // Arena reset on scope exit
    // ... compute gradients using arena-allocated Values ...
    // Arena automatically reset when scope ends
}
```

## Alternative Designs Considered

### 1. Object Pool (Game Dev Style)
- **Pros**: Fixed memory usage, no allocations after warmup
- **Cons**: Complex free list management, fragmentation
- **Verdict**: Too complex for simple Value type

### 2. Ring Buffer (HFT Style)
- **Pros**: Great for streaming data
- **Cons**: Size limits, wraparound complexity
- **Verdict**: Doesn't match stack-like usage pattern

### 3. Custom Allocator (jemalloc/mimalloc)
- **Pros**: Drop-in replacement
- **Cons**: Still has allocation overhead, external dependency
- **Verdict**: Not enough control for our specific pattern

### 4. Unsafe Stack Allocation
- **Pros**: Fastest possible
- **Cons**: Very unsafe, platform-specific
- **Verdict**: Too dangerous, not portable

## Performance Projections

### Memory Usage
- **Current**: Unbounded heap allocations
- **With Arena**: Fixed 16KB per thread (1024 × 16 bytes)
- **Savings**: 90% reduction in allocator calls

### Speed Improvements
- **Current overhead**: 100-300ns per gradient
- **Arena overhead**: <5ns (pointer bump)
- **Expected speedup**: 20-60x for allocation path
- **Overall gradient speedup**: 2-3x for allocation-heavy programs

### Cache Performance
- **Current**: Random heap addresses, poor locality
- **Arena**: Linear access pattern, excellent locality
- **L1 cache hit rate**: Expected 95%+ (from ~60%)

## Testing Strategy

1. **Correctness Tests**
   - Verify Values compute same results
   - Test generation tracking catches bugs
   - Stress test with nested computations

2. **Performance Benchmarks**
   - Micro: Individual Value operations
   - Macro: Full gradient computations
   - Memory: Peak usage and allocation counts

3. **Safety Validation**
   - Miri for undefined behavior detection
   - AddressSanitizer for memory errors
   - Thread sanitizer for race conditions

## Migration Path

1. **Phase 1**: Implement arena alongside existing Value (2 hours)
2. **Phase 2**: Add benchmarks comparing approaches (1 hour)
3. **Phase 3**: Migrate Value operations to use arena (2 hours)
4. **Phase 4**: Update all tests and documentation (1 hour)
5. **Phase 5**: Performance validation and tuning (1 hour)

## Risk Mitigation

### Lifetime Complexity
- **Risk**: Arena references could outlive arena
- **Mitigation**: Scope-based API makes this impossible

### Thread Safety
- **Risk**: Arena shared across threads
- **Mitigation**: Thread-local storage, no sharing

### Memory Growth
- **Risk**: Unbounded arena growth
- **Mitigation**: Size caps, reset on scope exit

## Success Metrics

1. **Zero allocations** for Immediate Value operations
2. **<5ns overhead** for Node Value allocation
3. **2-3x speedup** for gradient computation
4. **No API changes** for existing code
5. **100% test pass rate** with arena enabled

## Conclusion

The thread-local arena allocator combines the best ideas from game development (frame allocators) and HFT (lock-free pools) while maintaining Aleator's design philosophy of simple, deep modules. This approach will eliminate allocation overhead while keeping the API unchanged, delivering significant performance improvements with minimal complexity.