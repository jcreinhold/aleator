# Transform System Simplification Plan

## Problem Statement

The current NUTS implementation has redundant transform infrastructure because:
1. The JIT compiler already computes constrained parameter values internally
2. These values are thrown away and recomputed later for user presentation
3. Multiple transform implementations exist across the codebase

## Solution: Unified Transform Computation

Return the already-computed constrained values from the JIT through a structured interface.

## Design: Structured Return Type

Instead of opaque tuples, we'll use a clear, self-documenting structure:

```rust
/// Result of evaluating a probabilistic model at a given position.
/// 
/// Contains all computed values needed by NUTS: log probability,
/// gradients for HMC dynamics, and constrained parameters for user presentation.
#[derive(Debug, Clone)]
pub struct ModelEvaluation {
    /// Log probability of the model at the given position
    pub log_prob: f64,
    
    /// Gradient with respect to unconstrained parameters (includes Jacobian adjustment)
    pub gradient: ParameterVector,
    
    /// Parameters transformed to constrained space for user presentation
    pub constrained_params: ParameterVector,
}
```

### Benefits of Structured Type
- **Self-documenting**: Field names clarify purpose
- **Type safety**: Can't accidentally swap parameters
- **Extensible**: Easy to add fields later (e.g., diagnostics)
- **Idiomatic**: Follows Rust best practices

## Implementation Steps

### Step 1: Define ModelEvaluation Structure
**File**: `crates/aleator-nuts/src/dynamics/hamiltonian.rs`

Add the `ModelEvaluation` struct and update the trait:

```rust
pub trait LogProbabilityModel: Send + Sync {
    /// Evaluate the model at the given unconstrained position.
    /// 
    /// Returns log probability, gradients, and constrained parameters
    /// in a single computation without redundant transforms.
    fn evaluate(&self, position: &ParameterVector) -> NutsResult<ModelEvaluation>;
    
    fn dimension(&self) -> usize;
}
```

### Step 2: Update NUTSAutodiffAdapter
**File**: `crates/aleator-nuts/src/integration/adapter.rs`

```rust
impl<P> LogProbabilityModel for NUTSAutodiffAdapter<P> {
    fn evaluate(&self, position: &ParameterVector) -> NutsResult<ModelEvaluation> {
        let (log_prob, gradient_vec, constrained_vec) = 
            self.computer.compute(position.as_slice())
                .map_err(|e| /* error mapping */)?;
        
        Ok(ModelEvaluation {
            log_prob,
            gradient: ParameterVector::from_slice(&gradient_vec),
            constrained_params: ParameterVector::from_slice(&constrained_vec),
        })
    }
}
```

### Step 3: Update HamiltonianSystem
**File**: `crates/aleator-nuts/src/dynamics/hamiltonian.rs`

Update all uses of `log_prob_and_gradient` to use `evaluate()` and destructure:

```rust
let ModelEvaluation { log_prob, gradient, .. } = model.evaluate(position)?;
// Use log_prob and gradient for HMC dynamics
// Ignore constrained_params during sampling
```

### Step 4: Extend ChainState to Store Constrained Samples
**File**: `crates/aleator-nuts/src/sampler.rs`

```rust
struct ChainState {
    samples: Vec<ParameterVector>,           // Unconstrained (for internal use)
    constrained_samples: Vec<ParameterVector>, // Constrained (for user presentation)
    // ... other fields
}

// During sampling:
let ModelEvaluation { log_prob, gradient, constrained_params } = 
    model.evaluate(&current_position)?;

// Store both when collecting samples:
if past_warmup && should_save {
    state.samples.push(current_position.clone());
    state.constrained_samples.push(constrained_params);
}
```

### Step 5: Update NUTS Result Structure
**File**: `crates/aleator-nuts/src/sampler.rs`

```rust
pub struct SamplingResult {
    pub samples: Vec<ParameterVector>,           // Unconstrained (for diagnostics)
    pub constrained_samples: Vec<ParameterVector>, // Constrained (for users)
    pub diagnostics: ChainDiagnostics,
}
```

### Step 6: Update Result Collection
**File**: `crates/aleator-nuts/src/nuts.rs`

```rust
for result in chain_results {
    // No transform needed - already have constrained samples!
    let constrained_chain: Vec<f64> = result.constrained_samples
        .iter()
        .map(|v| v[0])
        .collect();
    
    all_samples.extend(&constrained_chain);
    chains.push(constrained_chain);
    all_diagnostics.push(result.diagnostics);
}
```

### Step 7: Update All Test Models
**Files**: All test files implementing `LogProbabilityModel`

For test models (which typically work in unconstrained space):

```rust
impl LogProbabilityModel for TestModel {
    fn evaluate(&self, position: &ParameterVector) -> NutsResult<ModelEvaluation> {
        let x = position[0];
        let log_prob = /* compute */;
        let gradient = /* compute */;
        
        Ok(ModelEvaluation {
            log_prob,
            gradient,
            constrained_params: position.clone(), // Identity transform for tests
        })
    }
}
```

### Step 8: Update Python Bindings
**File**: `crates/aleator-py/src/nuts/sampler.rs`

Remove all manual transform logic and use the constrained samples directly:

```rust
// No manual transforms needed!
let samples_vec: Vec<Vec<f64>> = results.constrained_samples
    .iter()
    .map(|param_vec| param_vec.as_slice().to_vec())
    .collect();
```

### Step 9: Clean Up
Remove all redundant transform infrastructure:
- ✅ Transform methods from GradientComputer (already removed)
- ✅ Transform methods from CompilationGraph (already removed)
- ✅ Transform methods from NUTSAutodiffAdapter (already removed)
- Any remaining `transform_to_constrained/unconstrained` calls
- Unused imports and helper functions

## Testing Strategy

1. **Unit Tests**: Verify `ModelEvaluation` structure works correctly
2. **Integration Tests**: Ensure NUTS sampling produces identical results
3. **Constraint Tests**: Verify constrained values match expected transforms
4. **Performance Tests**: Confirm no regression in sampling speed

## Performance Impact

**Expected Improvements**:
- **Memory**: Slight increase (~2x parameter storage during sampling)
- **Computation**: Significant reduction (no post-processing transforms)
- **Overall**: Net positive due to eliminated redundant computations

## Migration Guide

Since this is pre-release, no migration guide needed. All changes are internal to the aleator ecosystem.

## Success Criteria

1. All tests pass
2. NUTS sampling works correctly with constrained output
3. No redundant transform computations
4. Clean, self-documenting API with structured types
5. Python bindings work without manual transforms

## Files to Modify

1. `crates/aleator-nuts/src/dynamics/hamiltonian.rs` - Add ModelEvaluation, update trait
2. `crates/aleator-nuts/src/integration/adapter.rs` - Implement new trait method
3. `crates/aleator-nuts/src/sampler.rs` - Store constrained samples
4. `crates/aleator-nuts/src/nuts.rs` - Use constrained samples directly
5. `crates/aleator-nuts/src/dynamics/leapfrog.rs` - Update evaluate() calls
6. `crates/aleator-nuts/src/tuning/*.rs` - Update tuning code
7. `crates/aleator-nuts/tests/*.rs` - Update all test models
8. `crates/aleator-nuts/benches/*.rs` - Update benchmark models
9. `crates/aleator-py/src/nuts/sampler.rs` - Remove transform logic
10. Various test files in aleator-autodiff that might use the old interface