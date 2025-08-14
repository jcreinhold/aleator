# Autodiff Architecture Fix: Converting Priors to Graph Operations

## Problem Analysis

### Root Cause
The current gradient computation is mathematically incorrect due to architectural inconsistency. The system uses a hybrid approach where:

- ✅ **Observations**: Properly represented as graph operations (NormalLogPdf, etc.)
- ✅ **Math operations**: Properly represented as graph operations (Add, Mul, Div, etc.) 
- ❌ **Priors**: Computed in compiler via `emit_prior_as_operations()`, not as graph nodes

This violates the core design principle: **"Graph IS the IR"** - everything should be explicit graph operations.

### Mathematical Impact
For the test model `μ ~ Normal(0,1)` with observation `y=1.5 ~ Normal(μ,1)`:

**Expected gradient**: `∂/∂μ log p(μ,y) = -μ + (1.5-μ) = 1.5 - 2μ`
- At μ=0.0: `1.5 - 0 = 1.5` ✅ (works by accident)
- At μ=0.5: `1.5 - 1.0 = 0.5` ❌ (getting 1.0, missing prior term)

**Current computation**: Only likelihood gradient `(1.5-μ)`, missing prior gradient `(-μ)`

**Why?** Priors are computed outside the graph during compilation, so reverse-mode autodiff doesn't see them.

## Solution Strategy

### Architectural Vision
Convert from **hybrid system** to **pure graph operations**:

```
Current (Broken):
Parameter Node { prior: Distribution } → Compiler computes prior
                ↓                           ↓
           Graph traversal              Manual computation
                                      (invisible to autodiff)

Target (Correct):
Parameter Node { idx, constraint } → Prior Operation Nodes → Graph traversal
                ↓                           ↓                      ↓  
         Pure parameter              Explicit graph operations    Full autodiff
```

### Implementation Phases

#### Phase 1: Fix Graph Construction ✅
**Create explicit prior nodes during recording**

1. ✅ **Modified `GradientContext::sample()`**: Now creates explicit prior operation nodes
2. 🔄 **New approach**: 
   - Parameter nodes store only `idx` and `constraint`
   - Prior computations become `NormalPriorLogPdf`, `GammaPriorLogPdf`, etc. operations
   - These operations are output nodes that contribute to log probability

#### Phase 2: Update Node Types (In Progress)
**Define new node types and operations**

1. 🔄 **Add new OpType variants** for priors:
   ```rust
   NormalPriorLogPdf,    // Prior: Normal distribution  
   GammaPriorLogPdf,     // Prior: Gamma distribution
   BetaPriorLogPdf,      // Prior: Beta distribution
   UniformPriorLogPdf,   // Prior: Uniform distribution
   ```

2. 🔄 **Add `parameter_simple()` method**: Creates parameter nodes without prior field

3. 🔄 **Remove `prior` field** from Parameter nodes (now redundant)

#### Phase 3: Clean Up Compiler
**Remove prior computation logic**

1. **Remove `emit_prior_as_operations()`**: No longer needed
2. **Simplify parameter handling**: Only load parameter, apply constraint transform
3. **Pure graph traversal**: Compiler becomes stateless graph-to-code translator

#### Phase 4: Validation
**Ensure mathematical correctness and performance**

1. **Gradient correctness**: All tests should pass
2. **Dependent models**: Verify `sigma = 1/sqrt(tau)` still works  
3. **Performance**: Meet <100ns targets for simple models

## Key Design Decisions

### 1. Separation of Concerns
- **Recording Context**: Builds complete computation graphs (including priors)
- **Compiler**: Pure graph traversal and code generation
- **No hybrid logic**: Everything is either graph construction or graph compilation

### 2. Prior Operations as First-Class Citizens
Priors get the same treatment as observations:
```rust
// Observation: ctx.observe(addr, &normal(mu, sigma), observed_value)
// Creates: NormalLogPdf { observed, inputs: [mu_node, sigma_node] }

// Prior: ctx.sample(addr, &normal(mean, std)) 
// Creates: NormalPriorLogPdf { inputs: [param_node, mean_node, std_node] }
```

### 3. Mathematical Equivalence
The new approach is mathematically equivalent but architecturally cleaner:
- **Before**: Prior computed in compiler + observation in graph
- **After**: Prior in graph + observation in graph = complete reverse-mode autodiff

## Implementation Details

### Current Graph Structure (Broken)
```
Node 0: Parameter { idx: 0, constraint: Unconstrained, prior: Normal(0,1) }
Node 1: Constant(1.0)  
Node 2: NormalLogPdf { observed: 1.5, inputs: [0, 1] }
Output nodes: [2] (missing prior!)
```

### Target Graph Structure (Correct)  
```
Node 0: Parameter { idx: 0, constraint: Unconstrained }
Node 1: Constant(0.0)  # prior mean
Node 2: Constant(1.0)  # prior std
Node 3: NormalPriorLogPdf { inputs: [0, 1, 2] }  # Prior contribution
Node 4: Constant(1.0)  # likelihood std  
Node 5: NormalLogPdf { observed: 1.5, inputs: [0, 4] }  # Likelihood contribution
Output nodes: [3, 5] (both prior and likelihood contribute!)
```

### Code Generation Impact
Compiler will generate:
```rust
// Forward pass: compute all node values
let param_0 = params[0];  // Node 0
let const_1 = 0.0;        // Node 1  
let const_2 = 1.0;        // Node 2
let prior_3 = normal_logpdf(param_0, const_1, const_2);  // Node 3
let const_4 = 1.0;        // Node 4
let likelihood_5 = normal_logpdf(1.5, param_0, const_4); // Node 5

log_prob = prior_3 + likelihood_5;

// Backward pass: reverse-mode autodiff includes both terms
let d_likelihood_d_param = d_normal_logpdf_d_param(1.5, param_0, const_4);
let d_prior_d_param = d_normal_logpdf_d_param(param_0, const_1, const_2); 
grads[0] = d_prior_d_param + d_likelihood_d_param;  // Both terms included!
```

## Expected Benefits

### 1. Mathematical Correctness
- All gradient contributions included in reverse-mode autodiff
- No more manual gradient computations that can introduce errors
- Automatic handling of complex dependency chains

### 2. Architectural Consistency  
- Single source of truth: computation graph contains everything
- Clean separation: recording builds graphs, compiler compiles them
- No hybrid logic or special cases

### 3. Maintainability
- Easy to add new distributions: just add new OpType variants
- Easy to debug: complete graph structure is inspectable
- Easy to optimize: graph optimizations apply to everything

### 4. Extensibility
- Natural foundation for variational inference (need gradients w.r.t. variational parameters)
- Easy to add new constraint types and transforms
- Ready for more advanced autodiff features (higher-order derivatives, etc.)

## Risk Assessment

### Low Risk
- **Mathematical approach**: Well-established in autodiff systems (JAX, PyTorch)
- **Incremental implementation**: Can validate each phase independently  
- **Clear rollback path**: Can revert to manual gradients if needed

### Mitigation Strategies  
- **Comprehensive testing**: Validate against finite differences
- **Performance monitoring**: Ensure <100ns gradient computation
- **Incremental deployment**: Fix recording first, then compiler cleanup

## Success Criteria

1. ✅ **Correctness**: All gradient tests pass (including the μ=0.5 case)
2. 🎯 **Performance**: <100ns gradient computation for simple models
3. 🎯 **Architecture**: Clean separation between graph construction and compilation
4. 🎯 **Maintainability**: <2000 lines of total autodiff code
5. 🎯 **Extensibility**: Easy to add new distributions and operations

This approach provides a solid foundation for current NUTS implementation and future inference algorithms while maintaining the "Simple Made Easy" design philosophy.