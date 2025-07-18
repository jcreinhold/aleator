# Backend Unification Plan

## The Problem

We have two parallel type systems that don't compose:

1. **`ComputationBackend`** (aleator-core)
   - Used by distributions
   - Supports `SimpleBackend` and `BurnBackend`
   - Ready for autodiff

2. **`Scalar` trait** (aleator)
   - Used by Context and traces
   - Only supports `SimpleScalar` (no autodiff)
   - Duplicates all the same operations

The `ScalarBackendBridge` tries to convert between them, but this prevents gradient tracking through Context operations.

## Why This Matters for HMC

For HMC with autodiff, we need:
```rust
// Parameters are Burn tensors that track gradients
let params: Vec<BurnScalar> = ...;

// Inject them into Context
let ctx = Context::with_parameters(params);

// Run program - gradients flow through all operations
program.call(&mut ctx)?;

// Get gradients via backpropagation
let grads = params.backward();
```

This is impossible with the current architecture because Context uses `Scalar`, not backend types.

## The Solution

Make Context generic over `ComputationBackend`:

```rust
pub struct Context<B: ComputationBackend> {
    trace: Arc<RwLock<ExecutionTrace<B>>>,
    rng: Box<dyn RngCore + Send>,
    parameter_store: Option<ParameterStore<B>>,
}

impl<B: ComputationBackend> Context<B> {
    pub fn sample<D>(&mut self, name: &str, dist: &D) -> Result<B::Scalar, ContextError>
    where
        D: Distribution<B>
    {
        // Now everything uses the same backend type!
    }
}
```

## Migration Steps

### Phase 1: Update Core Types
1. Make `ExecutionTrace<B: ComputationBackend>` instead of `<S: Scalar>`
2. Make `SampleSite<B: ComputationBackend>` instead of `<S: Scalar>`
3. Make `ParameterStore<B: ComputationBackend>` instead of `<S: Scalar>`
4. Make `Context<B: ComputationBackend>` instead of `<S: Scalar>`

### Phase 2: Remove Scalar Trait
1. Delete the `Scalar` trait entirely
2. Use `B::Scalar` everywhere we used `S: Scalar`
3. Delete `SimpleScalar` - just use `f64` (since `SimpleBackend::Scalar = f64`)
4. Delete `AutodiffScalar` placeholder

### Phase 3: Update Distribution Bridge
1. Make the distribution wrapper generic over backends
2. No more need for ScalarBackendBridge!

### Phase 4: Update Programs
1. Programs become generic over backends: `Program<B: ComputationBackend>`
2. The same program works with both simple and autodiff backends

## Benefits

1. **True Autodiff Support**: Gradients flow through the entire program
2. **Simpler Architecture**: One type system instead of two
3. **Type Safety**: Can't accidentally mix backends
4. **Performance**: No conversion overhead
5. **Maintainability**: Less code, clearer concepts

## Example After Unification

```rust
// Simple inference (no gradients needed)
let mut ctx = Context::<SimpleBackend>::new();
let x = ctx.sample("x", &normal(0.0, 1.0))?;

// HMC with autodiff
let mut ctx = Context::<BurnBackend<Autodiff<NdArray>>>::new();
let x = ctx.sample("x", &normal(0.0, 1.0))?;
// x is now a Burn tensor that tracks gradients!
```

## Risks and Mitigation

**Risk**: Large breaking change to the API
**Mitigation**: This is pre-1.0, so breaking changes are expected

**Risk**: More complex type signatures
**Mitigation**: Type aliases like `type SimpleContext = Context<SimpleBackend>`

**Risk**: May affect compile times
**Mitigation**: Measure and optimize if needed

## Conclusion

This unification is necessary for proper autodiff support. The current bridge approach is a dead end - we need gradient tracking throughout the entire computation graph, not just in distributions.
