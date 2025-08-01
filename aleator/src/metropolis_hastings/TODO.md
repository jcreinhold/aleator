# Metropolis-Hastings Implementation TODO

## Performance Issues

### 1. **Redundant Parameter Lookup** (algorithm.rs)

Multiple hash lookups of the same parameter in the trace during each proposal.

**Problem**: Multiple lookups of the same parameter in the trace (3 separate hash lookups).

**Fix**: Add a method to get all parameter info in one lookup, or cache the site reference.

### 2. **Unnecessary String Formatting in Hot Path** (context.rs)

String allocation in address construction during every sample/observe call.

**Problem**: String allocation in address construction during every sample/observe call.

**Fix**: Use a pre-allocated buffer or implement hierarchical addresses more efficiently.

## Memory Issues

### 3. **Pre-allocation Hints Ignored for Large Models** (context.rs)

The capacity hint only pre-allocates the Vec but not the HashMap index.

**Problem**: For models with >32 parameters, HashMap reallocation still occurs.

**Fix**: Pre-allocate the HashMap when capacity > INLINE_PARAM_CAPACITY.

## API Design Issues

### 4. **Inconsistent Static vs Dynamic Addresses** (result.rs)

Three ways to access parameters with 25x performance difference - easy to accidentally use the slow path.

**Problem**: Easy to accidentally use the slow path.

**Fix**: Make the fast path more discoverable or remove the slow path.

### 5. **observed_sites() Returns Empty Vec** (trace.rs)

```rust
pub const fn observed_sites(&self) -> Vec<SampleSite> {
    Vec::new() // Observations not stored in this implementation
}
```

**Problem**: Silently returns empty vector instead of indicating observations aren't available.

**Fix**: Return `Option<Vec<SampleSite>>` or document this clearly in the API.

## Documentation Issues

### 6. **Thread Safety Documentation** (context.rs)

The `unsafe impl Send/Sync` has comments but lacks formal safety proof.

**Problem**: Future maintainers might not understand the invariants.

**Fix**: Add detailed SAFETY comments with all invariants that must be maintained.

## Algorithmic Improvements

### 7. **No Support for Block Updates** (algorithm.rs)

Only updates one parameter at a time, limiting efficiency for correlated parameters.

**Fix**: Add support for updating correlated parameter blocks together.

### 8. **No Variance Estimation for Parameters** (algorithm.rs)

The algorithm doesn't estimate parameter variances during warmup, missing an opportunity for better proposals.

**Fix**: Track running variance estimates to inform proposal covariance.

## Testing Gaps

### 9. **No Tests for Multimodal Distributions**

The convergence diagnostics include folded R̂ for multimodality but no tests verify this works.

### 10. **No Integration Tests with Real Models**

Only unit tests exist - need end-to-end tests with hierarchical models.

## Priority Ranking

1. **High**: Performance optimizations (#1, #2)
2. **Medium**: API improvements (#4, #5), memory optimization (#3) 
3. **Low**: Algorithmic improvements (#7, #8), testing gaps (#9, #10), documentation (#6)