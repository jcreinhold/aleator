# Aleator-Autodiff API Simplification Plan

## Executive Summary

The aleator-autodiff crate currently violates the "deep module" principle from "A Philosophy of Software Design" by exposing extensive implementation details in its public API. This document outlines a comprehensive refactoring to create a simple, clear public interface that hides complex internal implementation.

## Problem Statement

### Current Issues

1. **Everything is Public**
   - The lib.rs exports internal implementation details: `CompilationGraph`, `GraphOptimizer`, `GraphTracer`, `GradientExecutor`, `ReverseModeAlgorithm`, etc.
   - Users can access and depend on unstable internal APIs
   - No clear distinction between public interface and implementation

2. **Unclear Entry Points**
   - A new user has no idea where to start
   - Multiple ways to achieve the same goal
   - Confusing mix of high-level and low-level APIs

3. **Circular Dependencies**
   - `api/` depends on `infrastructure/`, `compilation/`, and `execution/`
   - `compilation/` depends on `api/`
   - No clear architectural layers

4. **Tests Don't Test the API**
   - Integration tests directly use internal types (`GraphBuilder`, `OpType`, `Constraint`)
   - Not testing the actual user-facing API
   - Tests are brittle and coupled to implementation

5. **Maintenance Burden**
   - Any internal refactoring becomes a breaking change
   - Cannot optimize or restructure without breaking users
   - Documentation burden for internal types

## Solution: Deep Module Design

Following John Ousterhout's principles from "A Philosophy of Software Design":
- **Simple interfaces**: Hide complexity behind minimal, intuitive APIs
- **Deep modules**: Provide powerful functionality through simple interfaces
- **Information hiding**: Implementation details stay internal

## Proposed Architecture

### Layered Design

```
┌─────────────────────────────────────────┐
│          Public API Layer               │ ← Only public exports
│   GradientComputer, GradientContext     │
│   ComputationResult, TrackedValue       │
└─────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────┐
│       Orchestration Layer               │ ← pub(crate)
│   CompilationService (internal)         │
│   Coordinates compilation & execution   │
└─────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────┐
│     Core Implementation Layer           │ ← pub(crate)
│   compilation/, execution/, jit/        │
│   Graph optimization, JIT compilation   │
└─────────────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────┐
│      Infrastructure Layer               │ ← pub(crate)
│   ir/, config/, cache/, signature/      │
│   Basic data structures and utilities   │
└─────────────────────────────────────────┘
```

### Dependency Rules
1. Each layer can only depend on layers below it
2. No circular dependencies between modules
3. Infrastructure has no internal dependencies
4. Only the API layer exports public types

## Public API Design

### Primary Interface: GradientComputer

```rust
/// The main interface for computing gradients of probabilistic programs.
pub struct GradientComputer { 
    // All fields private
}

impl GradientComputer {
    /// Create from a Program that defines the model.
    pub fn new_from_program<P>(program: &P, dimension: usize) -> Result<Self, AutodiffError>
    where
        P: Program<GradientContext>;
    
    /// Compute log probability and gradients.
    pub fn compute(&self, parameters: &[f64]) -> Result<ComputationResult, AutodiffError>;
    
    /// Get the parameter dimension.
    pub fn dimension(&self) -> usize;
}
```

### Result Type

```rust
/// Result of gradient computation.
pub struct ComputationResult {
    /// Log probability at the given parameters
    pub log_prob: f64,
    /// Gradients with respect to unconstrained parameters
    pub gradients: Vec<f64>,
    /// Parameters transformed to constrained space
    pub constrained_params: Vec<f64>,
}
```

### Model Definition Interface

```rust
/// Context for building computation graphs during model definition.
pub struct GradientContext { 
    // All fields private
}

impl GradientContext {
    /// Sample from a distribution.
    pub fn sample<D>(&mut self, name: &str, dist: &D) -> Result<TrackedValue, ContextError>
    where
        D: Distribution<GradientContext>;
    
    /// Observe data from a distribution.
    pub fn observe<D>(&mut self, name: &str, dist: &D, value: f64) -> Result<(), ContextError>
    where
        D: Distribution<GradientContext>;
}
```

### Tracked Values

```rust
/// A value being tracked for automatic differentiation.
pub struct TrackedValue {
    // All fields private
}

impl TrackedValue {
    /// Get the scalar value.
    pub fn as_f64(&self) -> f64;
    
    // Arithmetic operations...
}
```

### Error Types

```rust
/// Errors that can occur during automatic differentiation.
#[derive(Debug, Error)]
pub enum AutodiffError {
    // Public error variants
}
```

## Implementation Plan

### Phase 1: Hide Internal APIs

**File: `crates/aleator-autodiff/src/lib.rs`**

Remove these exports:
- `ReverseModeAlgorithm`, `ReverseModeConfig`
- `ForwardModeAlgorithm`, `ForwardModeConfig`  
- `CompilationGraph`, `GraphOptimizer`, `GraphTracer`
- `GradientExecutor`, `CompilationService`
- `DifferentiationMode`, `ServiceError`

Keep only:
- `GradientComputer`, `GradientContext`, `ComputationResult`
- `TrackedValue`, `AutodiffError`
- Distribution types and factory functions

### Phase 2: Make Infrastructure Internal

**Files: All in `crates/aleator-autodiff/src/infrastructure/`**

Change visibility:
- `pub struct Graph` → `pub(crate) struct Graph`
- `pub struct GraphBuilder` → `pub(crate) struct GraphBuilder`
- `pub enum OpType` → `pub(crate) enum OpType`
- `pub enum Constraint` → `pub(crate) enum Constraint`
- Keep `pub enum AutodiffError` (it's part of public API)

### Phase 3: Hide Compilation and Execution

**Files: All in `crates/aleator-autodiff/src/compilation/` and `execution/`**

Change all `pub` items to `pub(crate)` except where needed internally.

### Phase 4: Move Differentiation Modes to Orchestration

**Files to move:**
- `src/api/reverse_mode.rs` → `src/orchestration/reverse_mode.rs`
- `src/api/forward_mode.rs` → `src/orchestration/forward_mode.rs`

Update imports and make them `pub(crate)`.

### Phase 5: Simplify GradientComputer

**File: `crates/aleator-autodiff/src/api/gradient_computer.rs`**

Simplify to only expose:
- `new_from_program()` - creates from a Program
- `compute()` - returns ComputationResult
- `dimension()` - returns parameter count

Hide mode selection and internal details.

### Phase 6: Fix Module Dependencies

**File: `crates/aleator-autodiff/src/api/context.rs`**

Remove direct dependencies on:
- `compilation::*` 
- `execution::*`

Instead, use orchestration layer internally.

### Phase 7: Rewrite Integration Tests

**Directory: `crates/aleator-autodiff/tests/`**

Keep and update:
- `autodiff_correctness_test.rs` - Test gradient correctness using public API
- `numerical_stability_test.rs` - Test numerical stability
- `distribution_gradients_test.rs` - Test distribution log PDF gradients
- `unsafe_wrapper_safety_test.rs` - Test safety of JIT wrapper

Remove or convert to unit tests:
- Tests that use `GraphBuilder` directly
- Tests that use internal types
- Tests of implementation details

New test structure:
```rust
// Define model using public API
struct MyModel;
impl Program<GradientContext> for MyModel {
    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Model definition
    }
}

// Test using GradientComputer
let computer = GradientComputer::new_from_program(&model, dim)?;
let result = computer.compute(&params)?;
// Assert on result.log_prob and result.gradients
```

### Phase 8: Update aleator-nuts Integration

**File: `crates/aleator-nuts/src/integration/adapter.rs`**

Update imports:
```rust
use aleator_autodiff::{GradientComputer, GradientContext, AutodiffError};
// Remove: use aleator_autodiff::infrastructure::ir::Graph;
```

Use simplified API:
```rust
let computer = GradientComputer::new_from_program(&program, dimension)?;
```

### Phase 9: Documentation

Add clear module documentation:
- Mark internal modules as "Internal - Do not use"
- Add examples to public types
- Create a getting started guide

## Testing Strategy

### Unit Tests (in source files)
- Test internal implementation details
- Located in `#[cfg(test)] mod tests` blocks
- Can access private/pub(crate) items

### Integration Tests (in tests/)

#### Core Functionality Tests
1. **Gradient Correctness** (`tests/gradient_correctness_test.rs`)
   - Compare autodiff gradients with finite differences
   - Test chain rule for composite functions
   - Verify Jacobian adjustments for constraints

2. **Numerical Stability** (`tests/numerical_stability_test.rs`)
   - Test with extreme parameter values
   - Verify behavior near boundaries
   - Check for NaN/Inf propagation

3. **Distribution Gradients** (`tests/distribution_gradients_test.rs`)
   - Test all supported distributions
   - Verify log PDF gradients
   - Check constraint transforms

4. **JIT Safety** (`tests/jit_safety_test.rs`)
   - Test thread-local execution isolation
   - Verify memory safety with multiple threads
   - Check compilation caching behavior

5. **Model Examples** (`tests/model_examples_test.rs`)
   - Real-world model examples
   - Hierarchical models
   - Complex constraint combinations

### Property-Based Tests
- Use proptest for randomized testing
- Test mathematical invariants
- Verify gradient properties

### Performance Benchmarks
- Compilation time benchmarks
- Execution time benchmarks
- Memory usage benchmarks

## Success Criteria

1. **Clean Public API**: Only 5-6 public types exposed
2. **No Breaking Changes**: aleator-nuts continues to work
3. **All Tests Pass**: Including NUTS integration tests
4. **Documentation**: Clear examples and guides
5. **Performance**: No regression in benchmarks

## Migration Guide

For existing users (mainly internal):

### Before
```rust
use aleator_autodiff::{ReverseModeAlgorithm, CompilationGraph};
use aleator_autodiff::infrastructure::ir::{GraphBuilder, OpType};

let mut builder = GraphBuilder::new();
// ... build graph
let graph = builder.build()?;
let mut algo = ReverseModeAlgorithm::new(config);
let compiled = algo.compile(graph)?;
let result = algo.execute(&compiled, &params)?;
```

### After
```rust
use aleator_autodiff::{GradientComputer, GradientContext};

struct MyModel;
impl Program<GradientContext> for MyModel {
    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Define model
    }
}

let computer = GradientComputer::new_from_program(&MyModel, dimension)?;
let result = computer.compute(&params)?;
```

## Benefits

1. **Simplicity**: Users have one clear way to use autodiff
2. **Maintainability**: Can refactor internals without breaking users
3. **Discoverability**: Clear what's public vs internal
4. **Type Safety**: Can't accidentally use internal unstable APIs
5. **Documentation**: Less to document, clearer focus
6. **Testing**: Tests reflect actual usage patterns
7. **Performance**: Can optimize internals freely

## Implementation Timeline

1. **Hour 1**: Hide internal modules in lib.rs
2. **Hour 2**: Make infrastructure pub(crate)
3. **Hour 3**: Hide compilation/execution modules
4. **Hour 4**: Simplify GradientComputer
5. **Hour 5**: Fix module dependencies
6. **Hour 6**: Rewrite integration tests
7. **Hour 7**: Update aleator-nuts
8. **Hour 8**: Documentation and cleanup

## Risk Mitigation

- **Risk**: Breaking aleator-nuts
  - **Mitigation**: Test continuously during refactoring
  
- **Risk**: Missing functionality in public API
  - **Mitigation**: Review all current usage patterns first
  
- **Risk**: Performance regression
  - **Mitigation**: Run benchmarks before/after

## Conclusion

This refactoring will transform aleator-autodiff from a collection of exposed internals into a well-designed library with a clear, simple public API. Following the deep module principle will make the crate more maintainable, easier to use, and more flexible for future improvements.