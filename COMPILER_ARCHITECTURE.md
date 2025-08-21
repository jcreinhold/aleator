# Aleator Autodiff Compiler Architecture

## Executive Summary

The aleator-autodiff compiler implements reverse-mode automatic differentiation for probabilistic programming, specifically optimized for NUTS (No-U-Turn Sampler) inference. It records probabilistic programs into computation graphs, compiles them to native machine code using Cranelift, and efficiently computes log probabilities and gradients.

**Critical Issue Identified**: The compiler currently double-counts gradients due to confusion about what constitutes an "output" node, leading to incorrect gradient computation and biased NUTS sampling.

## Architecture Overview

```
User Program → GradientContext → Graph → Cranelift IR → Machine Code
                (Recording)     (IR)    (Compilation)   (Execution)
```

### Key Components

1. **API Layer** (`api/`)
   - `GradientContext`: Dual-mode context for recording/execution
   - `Value`: Dual representation (immediate values or graph nodes)
   - `distributions/`: Distribution implementations with autodiff support

2. **Compiler Layer** (`compiler/`)
   - `algorithms/`: Different autodiff strategies (reverse, forward, tape-based)
   - `jit/`: Cranelift JIT compilation
   - `shared/ir/`: Intermediate representation (Graph, Node, OpType)
   - `runtime/`: Caching and memory management

3. **NUTS Integration** (`aleator-nuts/src/integration/`)
   - `NUTSAutodiffAdapter`: Bridge between programs and NUTS
   - `program_recorder`: Graph recording utilities

## Detailed Flow for NUTS Inference

### Phase 1: Model Definition

Users define probabilistic models implementing `Program<GradientContext>`:

```rust
impl Program<GradientContext> for MyModel {
    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Sample parameters with priors
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        
        // Observe data given parameters
        for datum in &self.data {
            ctx.observe("obs", &normal(mu, 1.0), *datum)?;
        }
        Ok(())
    }
}
```

### Phase 2: Graph Recording

When `NUTSAutodiffAdapter::new(model, dim)` is called:

1. **Context Setup**: Creates `GradientContext` in recording mode
2. **Thread-Local Builder**: Sets up thread-local `GraphBuilder` for nested operations
3. **Program Execution**: Runs the model to record operations

During recording:
- `ctx.sample()` creates:
  - Parameter node with constraint (e.g., Positive, UnitInterval)
  - Prior log PDF operation (e.g., `NormalPriorLogPdf`)
  - **Marks prior as output** ← ISSUE
  
- `ctx.observe()` creates:
  - Observation log PDF operation (e.g., `NormalLogPdf`)
  - **Marks observation as output** ← ISSUE

### Phase 3: Graph Optimization

The `GraphOptimizer` performs:
- Constant folding
- Dead code elimination
- Common subexpression elimination
- **Updates output references when nodes are removed/merged**

### Phase 4: JIT Compilation

`IrCraneliftCompiler::compile_graph()` generates machine code:

#### Forward Pass
1. **Parameter Loading**: Load from input array, apply constraint transforms
2. **Operation Execution**: Compute in topological order
3. **Log PDF Accumulation**: 
   ```rust
   let log_pdf = emit_normal_prior_logpdf(...);
   *log_prob = builder.ins().fadd(*log_prob, log_pdf);
   ```
4. **Return Value**: Returns accumulated `log_prob`

#### Backward Pass
1. **Gradient Seeding** ← CRITICAL ISSUE:
   ```rust
   // Seeds ALL outputs with 1.0
   for &output_id in &graph.outputs {
       node_grads.insert(output_id, builder.ins().f64const(1.0));
   }
   ```
2. **Backpropagation**: Chain rule in reverse topological order
3. **Constraint Gradients**: Apply Jacobian adjustments
4. **Storage**: Write gradients to output array

### Phase 5: NUTS Execution

The compiled function provides:
- `compute(params) -> (log_prob, gradients)`
- NUTS uses these for Hamiltonian dynamics simulation

## The Critical Bug: Double-Counted Gradients

### The Problem

The system conflates two different concepts of "outputs":

1. **Graph outputs**: Nodes that contribute to the final result
2. **Gradient seeds**: Starting points for backpropagation

Currently:
- Log PDFs are marked as outputs during recording
- Log PDFs are accumulated into `log_prob` during forward pass
- Log PDFs are ALSO seeded with gradient 1.0 during backward pass

This causes each log PDF to contribute its gradient twice:
1. Once through the accumulation into `log_prob`
2. Once through direct gradient seeding

### Mathematical Impact

For a model with prior `p(θ)` and likelihood `p(x|θ)`:

**Expected gradient**:
```
∂/∂θ [log p(θ) + log p(x|θ)]
```

**Actual gradient** (due to double-counting):
```
2 * ∂/∂θ [log p(θ) + log p(x|θ)]
```

### Why This Breaks NUTS

NUTS relies on exact Hamiltonian dynamics:
- Incorrect gradients violate energy conservation
- Trajectory simulation becomes inaccurate
- Sampling becomes biased
- Tests fail because posterior means are shifted

## Root Cause Analysis

The issue stems from architectural confusion:

1. **Accumulation Pattern**: Log PDFs are accumulated into a single value
2. **Output Marking**: Individual log PDFs are marked as outputs
3. **Gradient Seeding**: All outputs get gradient seed of 1.0
4. **Missing Abstraction**: No explicit representation of the accumulated value

The forward pass correctly accumulates log PDFs, but the backward pass treats them as independent outputs.

## Recommended Solution

### Option 1: Explicit Accumulator Node (Recommended)

Create a special accumulator node in the graph:

```rust
// In graph building
let accumulator = builder.add_accumulator();
for log_pdf in log_pdfs {
    builder.accumulate(accumulator, log_pdf);
}
builder.mark_output(accumulator);

// In backward pass
// Only seed the accumulator, not individual log PDFs
```

### Option 2: Separate Output Types

Distinguish between:
- **Contributing nodes**: Used for dead code elimination
- **Gradient seeds**: Used for backward pass initialization

### Option 3: Implicit Accumulation

Don't mark log PDFs as outputs at all, since they're accumulated into the return value.

## Implementation Recommendations

1. **Immediate Fix**: Stop marking observation log PDFs as outputs
2. **Proper Fix**: Redesign output handling to distinguish accumulation from independent outputs
3. **Testing**: Add gradient correctness tests comparing analytical and numerical gradients
4. **Documentation**: Clarify the meaning of "outputs" in the system

## Conclusion

The aleator-autodiff compiler is well-architected but has a critical conceptual bug in how it handles outputs for probabilistic models. The accumulation of log PDFs into a single return value conflicts with treating them as independent outputs for gradient seeding. This causes gradient double-counting, leading to incorrect NUTS sampling. The fix requires clarifying the role of outputs and ensuring gradient flow matches the actual computation structure.