# Computation Graph for Automatic Differentiation

## Executive Summary

This document describes the design and implementation of a computation graph system for automatic differentiation in Aleator. After discovering that the "direct compiler" approach cannot handle dependent models without tracking intermediate computations, we embrace computation graphs as the proven solution used by all successful autodiff systems (JAX, PyTorch, TensorFlow).

## Problem Statement

### The Failed Direct Compiler Approach

The direct compiler attempted to compile directly from a trace to machine code without intermediate representations. This failed for dependent models:

```python
# This model broke the direct compiler
mu = ctx.sample("mu", normal(0, 10))
tau = ctx.sample("tau", gamma(2, 2))  
sigma = 1 / sqrt(tau)  # Dependent computation
ctx.observe("y", normal(mu, sigma), data)
```

The issue: `sigma` is not a parameter but a computed value dependent on `tau`. The direct compiler had no way to represent this dependency, leading to incorrect gradients.

### Mathematical Requirements

For correct gradient computation via reverse-mode autodiff, we need:

1. **Forward computation**: Evaluate `f(θ) = log p(θ, y)`
2. **Backward computation**: Compute `∇f(θ)` using the chain rule
3. **Transform handling**: Parameters may be constrained (e.g., τ > 0)
4. **Jacobian adjustments**: Account for change of variables

For the example above:
```
∂log p/∂τ = ∂log p(τ)/∂τ + ∂log p(y|μ,σ(τ))/∂τ
          = ∂log p(τ)/∂τ + ∂log p/∂σ · ∂σ/∂τ
          = ∂log p(τ)/∂τ + ∂log p/∂σ · (-1/(2τ^(3/2)))
```

## Previous Attempts and Lessons Learned

### Failed Graph-Based System (Reverted)

From `autodiff-reversion-rationale.md`, a previous graph implementation failed due to:

1. **Three overlapping systems**: AutoDiffEngine, Cranelift JIT, and Integration Bridge
2. **Unclear responsibilities**: Each system tried to do too much
3. **Multiple representations**: Trace → Graph → IR → Machine code
4. **Premature optimization**: Caching, adaptive compilation added complexity

### Why The Direct Compiler Also Failed

The direct compiler (current implementation) works for simple models but fails for dependent ones because:

1. **Conflated indices**: Parameter indices mixed with value indices
2. **No dependency tracking**: Can't express that σ depends on τ
3. **Missing computations**: No way to represent 1/√τ in the trace

## Proposed Solution: Clean Computation Graph

### Core Design Principles

1. **One System**: Single, clear path from model to gradients
2. **Separation of Concerns**: Each component has ONE job
3. **Graph IS the IR**: No separate intermediate representation
4. **Compilation, Not Interpretation**: Compile to native code, don't traverse at runtime

### Architecture Overview

```
Python Model Definition
        ↓
RecordingContext (builds graph)
        ↓
ComputationGraph (nodes & edges)
        ↓
GraphCompiler (graph → Cranelift)
        ↓
CompiledGradient (native code)
```

### Node Types

```rust
enum Node {
    // Parameters from NUTS (in unconstrained space)
    Parameter { 
        idx: usize,                    // Position in parameter array
        constraint: Constraint,        // Transform to constrained space
        prior: Distribution,           // Prior distribution
    },
    
    // Constant values
    Constant(f64),
    
    // Operations (computation nodes)
    Operation {
        op: OpType,
        inputs: Vec<NodeId>,          // Dependencies
    },
}

enum OpType {
    // Unary operations
    Neg, Exp, Log, Sqrt, Inv, Sin, Cos,
    
    // Binary operations
    Add, Sub, Mul, Div, Pow,
    
    // Distribution log-pdfs (for observations)
    NormalLogPdf { observed: f64 },
    GammaLogPdf { observed: f64 },
    BetaLogPdf { observed: f64 },
}

enum Constraint {
    Unconstrained,              // ℝ
    Positive,                   // (0, ∞) via exp transform
    UnitInterval,               // (0, 1) via sigmoid transform
}
```

### Example: Dependent Model Graph

For the model:
```python
mu = ctx.sample("mu", normal(0, 10))
tau = ctx.sample("tau", gamma(2, 2))
sigma = 1 / tau.sqrt()
ctx.observe("y", normal(mu, sigma), 1.75)
```

Generated graph:
```
Node 0: Parameter { idx: 0, constraint: Unconstrained, prior: Normal(0, 10) }
Node 1: Parameter { idx: 1, constraint: Positive, prior: Gamma(2, 2) }
Node 2: Operation { op: Sqrt, inputs: [1] }              // sqrt(tau)
Node 3: Constant(1.0)
Node 4: Operation { op: Div, inputs: [3, 2] }           // 1/sqrt(tau) = sigma
Node 5: Operation { op: NormalLogPdf(1.75), inputs: [0, 4] }  // observe
```

### Compilation Strategy

The graph compiles to Cranelift IR that:

1. **Loads parameters** from input array
2. **Applies transforms** (e.g., τ = exp(u₁))
3. **Computes priors** with Jacobian adjustments
4. **Evaluates operations** in topological order
5. **Accumulates gradients** via reverse-mode autodiff

Generated pseudocode:
```rust
fn gradient(params: &[f64], grads: &mut [f64]) -> f64 {
    // Forward pass
    let mu = params[0];                    // Node 0
    let tau = params[1].exp();             // Node 1 (transformed)
    let tau_sqrt = tau.sqrt();             // Node 2
    let sigma = 1.0 / tau_sqrt;            // Node 4
    
    // Compute log probability
    let log_p = normal_logpdf(mu, 0, 10)           // Prior on mu
              + gamma_logpdf(tau, 2, 2)            // Prior on tau
              + params[1]                           // Jacobian for exp transform
              + normal_logpdf(1.75, mu, sigma);    // Likelihood
    
    // Backward pass (reverse-mode)
    let dL_dsigma = d_normal_logpdf_dsigma(1.75, mu, sigma);
    let dL_dtau = dL_dsigma * d_sigma_dtau(tau);   // Chain rule
    let dL_dmu = d_normal_logpdf_dmu(1.75, mu, sigma);
    
    // Add prior gradients
    grads[0] = dL_dmu + d_normal_prior_dmu(mu, 0, 10);
    grads[1] = (dL_dtau + d_gamma_prior_dtau(tau, 2, 2)) * tau; // Jacobian
    
    log_p
}
```

## Implementation Plan

### Phase 1: Documentation ✓
Create this document as the implementation guide.

### Phase 2: Graph Infrastructure (2-3 days)

1. Rename `autodiff/direct/` to `autodiff/graph/`
2. Create `node.rs` with Node types
3. Implement `graph.rs` with:
   - Topological sorting
   - Dependency tracking
   - Graph validation
4. **Success Gate**: Build graph for dependent model

### Phase 3: Recording Context (2-3 days)

1. Create `recording/context.rs` that builds graphs
2. Implement `Value` type with operator overloading:
   ```python
   tau = ctx.sample("tau", gamma(2, 2))  # Returns Value
   sigma = 1 / tau.sqrt()                # Builds graph nodes
   ```
3. **Success Gate**: Python models generate correct graphs

### Phase 4: Compilation (3-4 days)

1. Update `compiler.rs` to traverse graph
2. Implement forward evaluation
3. Implement reverse-mode gradients
4. Handle transforms and Jacobians
5. **Success Gate**: Gradients match finite differences

### Phase 5: Integration (2-3 days)

1. Update Python bindings
2. Fix NUTS adapter
3. Ensure tests pass
4. **Success Gate**: Correct posteriors for test models

### Phase 6: Optimization (1-2 days)

1. Profile hot paths
2. Optimize memory layout
3. Consider CSE and other optimizations
4. **Success Gate**: <50ns gradient evaluation

## Detailed Examples

### Example 1: Simple Normal Model

```python
def model(ctx):
    mu = ctx.sample("mu", normal(0, 10))
    ctx.observe("y", normal(mu, 1), 2.5)
```

Graph:
```
Node 0: Parameter { idx: 0, prior: Normal(0, 10) }
Node 1: Constant(1.0)
Node 2: Operation { op: NormalLogPdf(2.5), inputs: [0, 1] }
```

### Example 2: Hierarchical Model

```python
def model(ctx):
    group_mean = ctx.sample("group_mean", normal(0, 5))
    group_scale = ctx.sample("group_scale", gamma(2, 2))
    
    for i in range(3):
        effect = ctx.sample(f"effect_{i}", normal(group_mean, group_scale))
        ctx.observe(f"y_{i}", normal(effect, 1), data[i])
```

This creates a graph with shared dependencies, demonstrating the power of the approach.

### Example 3: Non-linear Transformations

```python
def model(ctx):
    beta = ctx.sample("beta", normal(0, 1))
    p = 1 / (1 + (-beta).exp())  # Sigmoid
    ctx.observe("successes", binomial(n=10, p=p), 7)
```

The graph tracks the sigmoid computation, enabling correct gradient flow.

## Correctness Validation

### Gradient Rules

Each operation implements its gradient rule:

```rust
impl OpType {
    fn gradient(&self, output_grad: f64, inputs: &[f64]) -> Vec<f64> {
        match self {
            Sqrt => vec![output_grad * 0.5 / inputs[0].sqrt()],
            Div => vec![
                output_grad / inputs[1],
                -output_grad * inputs[0] / (inputs[1] * inputs[1])
            ],
            // ... etc
        }
    }
}
```

### Transform Jacobians

For constrained parameters:
- **Positive** (exp transform): `∂τ/∂u = exp(u) = τ`
- **UnitInterval** (sigmoid): `∂p/∂u = p(1-p)`

### Finite Difference Testing

All gradients validated against:
```
∂f/∂θᵢ ≈ (f(θ + εeᵢ) - f(θ - εeᵢ)) / 2ε
```

## Performance Considerations

### Memory Layout
- Parameters stored contiguously
- Graph nodes in topological order
- Gradients accumulated in-place

### Compilation Optimizations
- Common subexpression elimination
- Constant folding
- Dead code elimination

### Expected Performance
- Simple models: 15-30ns per gradient
- Hierarchical models (10 params): 50-100ns
- Large models (100 params): 200-500ns

## Success Metrics

1. **Correctness**: All gradients within 1e-6 of finite differences
2. **Performance**: Meet timing targets above
3. **Simplicity**: <2000 lines of code total
4. **Usability**: Natural Python interface without DSL
5. **Reliability**: No synchronization bugs possible

## Risk Mitigation

### Early Bailout Criteria

Stop implementation if:
- Phase 2: Graph construction exceeds 500 lines
- Phase 3: Python interface requires learning a DSL
- Phase 4: Gradients don't match finite differences
- Phase 5: Performance worse than 100ns for simple models

### Fallback Plan

If this approach fails, consider:
1. Using an existing autodiff library (Enzyme, Tapenade)
2. Limiting to non-dependent models
3. Manual gradient implementation for common patterns

## Conclusion

This computation graph approach learns from previous failures by:
1. Having ONE clear system instead of three
2. Making the graph the only IR (no separate representations)
3. Focusing on correctness first, optimization second
4. Providing a natural Python interface

The key insight: **We're not avoiding graphs, we're compiling them** - turning the computation structure into optimized machine code that runs without graph traversal overhead.