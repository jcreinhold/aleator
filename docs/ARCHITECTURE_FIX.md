# Architecture Fix Plan

## Executive Summary

The Aleator codebase has evolved two parallel systems that need unification:
1. **Two type systems**: `Scalar` trait vs `ComputationBackend` trait
2. **Two execution models**: `Program`/`Executor` vs `Context`
3. **Two trace implementations**: One for each execution model
4. **Redundant abstractions**: Bridges trying to connect incompatible systems

This plan outlines how to unify these systems into a single, coherent architecture.

## Current State Analysis

### Crate Purposes (As Intended)
- **aleator-core**: Mathematical primitives - distributions, backends, type constraints
- **aleator**: Execution and inference - how to run probabilistic programs
- **aleator-derive**: Procedural macros for model definition

### Key Problems

#### 1. Duplicate Type Systems
```rust
// aleator-core: Uses ComputationBackend
trait ComputationBackend {
    type Scalar: Clone + PartialOrd + Debug + Send + Sync;
    // ... methods
}

// aleator: Uses Scalar trait
trait Scalar: Copy + Clone + Debug + /* many bounds */ {
    // ... duplicate methods
}
```

#### 2. Duplicate Execution Models
```rust
// Model 1: Program/Executor (aleator/src/program/)
trait Program {
    type Output;
    fn run<E: Executor>(&self, executor: &mut E) -> Result<Self::Output>;
}

// Model 2: Context (aleator/src/context/)
impl Context<S: Scalar> {
    fn sample(&mut self, name: &str, dist: &Distribution) -> Result<S>;
}
```

#### 3. Incompatible Traces
- `aleator/src/trace/`: Uses `Address` objects, f64 values
- `aleator/src/context/trace.rs`: Uses string addresses, generic Scalar

## Design Decisions

### 1. Keep the Crate Separation
The conceptual separation is sound:
- **aleator-core**: "What can we compute?" (distributions, math, backends)
- **aleator**: "How do we execute?" (context, traces, inference)

### 2. Choose Context Model
The Context model is:
- More mature and complete
- Already supports parameter injection
- More intuitive API
- What we've been using in practice

We'll remove the Program/Executor model entirely.

### 3. Unify on ComputationBackend
- Remove `Scalar` trait completely
- Make Context generic over `ComputationBackend`
- Use `B::Scalar` everywhere we used `S: Scalar`

## Implementation Plan

### Phase 1: Remove Program/Executor Model
**Goal**: Simplify to one execution model

1. **Delete these modules**:
   - `aleator/src/program/` (entire directory)
   - `aleator/src/trace/` (the Address-based one)
   - Any tests/examples using Program/Executor

2. **Update affected code**:
   - Inference algorithms that use Program trait
   - Convert to use Context-based execution

### Phase 2: Unify Type System
**Goal**: Everything uses ComputationBackend

1. **Update Context and related types**:
   ```rust
   // Before
   pub struct Context<S: Scalar> { ... }
   pub struct ExecutionTrace<S: Scalar> { ... }
   pub struct ParameterStore<S: Scalar> { ... }

   // After
   pub struct Context<B: ComputationBackend> { ... }
   pub struct ExecutionTrace<B: ComputationBackend> { ... }
   pub struct ParameterStore<B: ComputationBackend> { ... }
   ```

2. **Update method signatures**:
   ```rust
   // Before
   fn sample<D>(&mut self, name: &str, dist: &D) -> Result<S, Error>

   // After
   fn sample<D>(&mut self, name: &str, dist: &D) -> Result<B::Scalar, Error>
   where D: Distribution<B>
   ```

3. **Remove Scalar trait and implementations**:
   - Delete `aleator/src/scalar.rs`
   - Delete `SimpleScalar` (just use `f64`)
   - Delete `AutodiffScalar` placeholder

### Phase 3: Remove Bridge Code
**Goal**: No more conversions needed

1. **Delete bridge module**: `aleator/src/bridge/`
2. **Update distribution wrapper**:
   ```rust
   // Make it generic over backend, not scalar
   impl<B: ComputationBackend> distribution::Distribution<B::Scalar> for DistributionWrapper<B> {
       // Direct implementation, no bridge needed
   }
   ```

### Phase 4: Clean Up aleator-core Model Module
**Goal**: Clear purpose for model definitions

1. **Evaluate model module**: Does it add value or duplicate Program trait?
2. **If keeping**: Update to work with Context execution model
3. **If removing**: Ensure aleator-derive still works

### Phase 5: Update Inference Algorithms
**Goal**: All inference uses unified types

1. **Update type signatures**:
   ```rust
   // Before
   impl<P: Program<SimpleScalar>> HMCSampler<P> { ... }

   // After
   impl<B: ComputationBackend> HMCSampler<B> { ... }
   ```

2. **Update implementations** to use Context-based execution

### Phase 6: Add Type Aliases for Ergonomics
**Goal**: Keep simple cases simple

```rust
// In aleator/src/lib.rs
pub type SimpleContext = Context<SimpleBackend>;
pub type BurnContext<B> = Context<BurnBackend<B>>;

// Users can write:
let mut ctx = SimpleContext::new();
// Instead of:
let mut ctx = Context::<SimpleBackend>::new();
```

## Migration Guide

### For Distribution Implementations
```rust
// Before
impl<B: ComputationBackend> Distribution<B> for Normal<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Scalar { ... }
}

// After - no change needed!
```

### For Context Usage
```rust
// Before
let mut ctx = Context::<SimpleScalar>::new();
let x: SimpleScalar = ctx.sample("x", &normal(0.0, 1.0))?;

// After
let mut ctx = Context::<SimpleBackend>::new();
let x: f64 = ctx.sample("x", &normal(0.0, 1.0))?;
// Or with type alias:
let mut ctx = SimpleContext::new();
```

### For Inference Algorithms
```rust
// Before
fn sample<S: Scalar>(program: impl Fn(&mut Context<S>)) { ... }

// After
fn sample<B: ComputationBackend>(program: impl Fn(&mut Context<B>)) { ... }
```

## Testing Strategy

1. **Before starting**: Ensure all tests pass
2. **After each phase**: Run full test suite
3. **Add transition tests**: Verify old and new APIs work identically
4. **Remove transition tests**: Once migration complete

## Rollback Points

Each phase is atomic and can be reverted:
- Phase 1: Restore Program/Executor if needed
- Phase 2: Revert to Scalar trait
- Phase 3: Restore bridge code
- Etc.

## Benefits After Fix

1. **Single type system**: No conversions, no confusion
2. **True autodiff support**: Gradients flow through entire programs
3. **Cleaner API**: One way to do things
4. **Better performance**: No bridge overhead
5. **Maintainable**: Less code, clearer concepts
6. **Type safe**: Can't accidentally mix backends

## Risks and Mitigation

| Risk | Impact | Mitigation |
|------|--------|------------|
| Breaking API changes | High | Pre-1.0, document migration clearly |
| Complex generics | Medium | Type aliases for common cases |
| Longer compile times | Low | Measure and optimize if needed |
| Missing functionality | Medium | Audit before removing code |

## Success Criteria

1. One execution model (Context)
2. One type system (ComputationBackend)
3. No bridge/conversion code
4. All tests passing
5. HMC can use Burn autodiff directly
6. Cleaner, simpler codebase

## Conclusion

This architectural fix is necessary for Aleator to support modern inference algorithms. The current dual-system architecture is unsustainable and prevents proper autodiff integration. By unifying on ComputationBackend and the Context execution model, we create a foundation for advanced inference methods while simplifying the codebase.
