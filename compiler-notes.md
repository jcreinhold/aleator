# Aleator Autodiff Compiler Audit Notes

## Overview
This document contains notes from auditing the aleator-autodiff compiler implementation,
focusing on reverse-mode automatic differentiation for NUTS inference.

## File Structure
```
aleator-autodiff/src/
├── api/
│   ├── context.rs      - GradientContext for recording/execution
│   ├── distributions/  - Distribution implementations with Value support
│   └── values/         - Value type for dual-mode (immediate/graph) computation
├── compiler/
│   ├── algorithms/     - Different autodiff strategies
│   ├── config.rs       - Compiler configuration
│   ├── jit/           - JIT compilation with Cranelift
│   ├── shared/        - Shared IR and utilities
│   └── runtime/       - Runtime support (caching, memory)
└── infrastructure/    - Error types and utilities
```

---

## API Layer

### context.rs
- **GradientContext**: Central context for autodiff operations
  - Two modes: Execution (forward sampling) and Recording (graph building)
  - Contains GraphBuilder in recording mode
  - Tracks parameters and their count
  - Methods: sample(), observe(), factor()
  
- **Key insight**: When sampling in recording mode:
  1. Creates parameter node with constraint
  2. Creates prior log PDF operation
  3. Marks prior as output (THIS IS KEY)
  4. Returns Value::Node wrapping the parameter
  
- **Key insight**: When observing in recording mode:
  1. Creates observation log PDF operation  
  2. Marks observation as output (ALSO KEY)
  3. Wraps distribution operations with Value::with_builder for thread-local access

### values/mod.rs
- **Value enum**: Either Immediate(f64) or Node(NodeId)
- Supports arithmetic operations that build graph nodes in recording mode
- Thread-local GraphBuilder storage for nested operations
- Binary ops create new nodes when at least one operand is a Node

### distributions/
- Distribution implementations that work with Value type
- Each distribution provides sample() and log_prob() methods
- log_prob returns Value so it participates in autodiff

---

## Compiler Layer

### shared/ir/mod.rs
- **Graph**: Core computation graph structure
  - nodes: HashMap<NodeId, Node>
  - outputs: Vec<NodeId> - nodes that contribute to result
  - dependencies/dependents: tracking edges
  
- **Node types**:
  - Parameter: model parameter with constraint
  - Constant: fixed value
  - Operation: computation with inputs
  
- **GraphBuilder**: Constructs graphs
  - add_parameter(), add_constant(), add_operation()
  - mark_output() - marks nodes as outputs
  - build() validates and returns Graph

### shared/ir/types.rs
- **OpType enum**: All supported operations
  - Unary: Neg, Exp, Log, Sqrt, etc.
  - Binary: Add, Sub, Mul, Div, Pow
  - Distributions: NormalLogPdf, GammaLogPdf, etc.
  - Priors: NormalPriorLogPdf, GammaPriorLogPdf, etc.
  
- **Constraint enum**: Parameter constraints
  - Unconstrained, Positive, UnitInterval, etc.

---

## Reverse Mode Algorithm

### trace.rs
- **GraphTracer**: Extracts graphs from GradientContext
  - trace_from_context(): Gets graph from recording context
  - Optimizes: deduplicate_constants()
  - Validates graph before returning

### compile.rs  
- **JitCompiler**: Manages compilation with caching
  - Uses IrCraneliftCompiler underneath
  - Maintains FunctionCache to avoid recompilation
  - compile_graph() returns CompiledFunction
  
- **CompiledFunction**: Wrapper around compiled code
  - compute(params) -> (log_prob, gradients)

### optimize.rs
- **GraphOptimizer**: Graph-level optimizations
  - constant_folding, dead_code_elimination, CSE
  - **CRITICAL**: Updates graph.outputs when nodes are removed/merged
  
### execute.rs
- **GraphExecutor**: Executes compiled functions
  - Simple wrapper around CompiledFunction::compute()

---

## JIT Compilation (jit/ir_compiler/)

### mod.rs (IrCraneliftCompiler)
- **Main compiler**: Converts Graph -> machine code
- **compile_graph()**: Main entry point
  1. Creates Cranelift function context
  2. Process parameters (Phase 1)
  3. Process operations (Phase 2) 
  4. Emit backward pass (Phase 3)
  5. Return log_prob value
  
- **Key insight about return value**:
  ```rust
  // Return value depends on model type:
  // - Direct outputs: Return the output value (for mathematical functions)
  // - Probabilistic models: Return log probability (sum of log PDFs)
  ```
  
### forward.rs (emit_operation)
- Emits forward computation for each operation
- **CRITICAL**: Accumulates log PDFs into log_prob:
  ```rust
  let log_pdf = distributions::emit_normal_prior_logpdf(...);
  *log_prob = builder.ins().fadd(*log_prob, log_pdf);
  ```

### backward.rs (emit_backward_pass)
- **CRITICAL ISSUE**: Seeds gradients for ALL outputs:
  ```rust
  // Seed gradients for output nodes (observations contribute 1.0 to log prob gradient)
  for &output_id in &graph.outputs {
      node_grads.insert(output_id, builder.ins().f64const(1.0));
  }
  ```
  
- Traverses in reverse topological order
- Applies chain rule for gradient propagation
- Handles constraint transforms

---

## The Output Problem

### Current Behavior:
1. When sampling (context.rs):
   - Creates parameter node
   - Creates prior log PDF operation
   - **Marks prior as output**
   - Prior log PDF is accumulated into log_prob

2. When observing (context.rs):
   - Creates observation log PDF operation  
   - **Marks observation as output**
   - Observation log PDF is accumulated into log_prob

3. In forward pass (forward.rs):
   - All log PDFs are accumulated: `log_prob += log_pdf`
   
4. In backward pass (backward.rs):
   - **ALL outputs get gradient seed of 1.0**
   - This means each log PDF gets its own gradient flow
   
5. Return value (mod.rs):
   - Returns the accumulated log_prob

### The Problem:
- Log PDFs are accumulated into log_prob during forward pass
- But they're ALSO seeded as independent outputs in backward pass
- This causes double-counting of gradients!

### Why This Breaks NUTS:
- NUTS relies on exact gradient computation
- Double-counted gradients make the Hamiltonian dynamics incorrect
- This leads to biased sampling

---

## NUTS Integration Flow

### program_recorder.rs
- **record_program_to_graph()**: Main entry point
  - Creates GradientContext in recording mode
  - Uses unsafe to set thread-local GraphBuilder
  - Runs program within Value::with_builder context
  - Returns compiled Graph

### adapter.rs (NUTSAutodiffAdapter)
- Bridges Program -> LogProbabilityModel for NUTS
- Records program once to get graph
- Compiles with ReverseModeAlgorithm
- compute_log_prob_and_gradient() calls compiled.compute()

---

## Complete Flow for NUTS Inference

1. **User defines model** implementing Program<GradientContext>
   ```rust
   fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
       let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
       ctx.observe("obs", &normal(mu, 1.0), data)?;
       Ok(())
   }
   ```

2. **NUTSAutodiffAdapter::new(model, dim)**
   - Calls record_program_to_graph()
   - Graph building happens during program.run()
   - Each sample() creates parameter + prior log PDF
   - Each observe() creates observation log PDF
   - Both mark their log PDFs as outputs

3. **Graph compilation (ReverseModeAlgorithm)**
   - GraphOptimizer may remove/merge nodes
   - Updates outputs list when nodes change
   - IrCraneliftCompiler generates machine code

4. **Forward pass (during execution)**
   - Parameters loaded from input array
   - Constraint transforms applied
   - Operations computed in topological order
   - **Log PDFs accumulated into log_prob**
   - Returns final log_prob value

5. **Backward pass (gradient computation)**
   - **Seeds ALL outputs with gradient 1.0**
   - Propagates gradients via chain rule
   - Stores gradients to output array

6. **NUTS uses gradients**
   - Hamiltonian dynamics simulation
   - Trajectory building
   - U-turn detection

---

## THE CORE ISSUE

The system is conceptually confused about what "outputs" mean:

1. **In graph construction**: Outputs are nodes that contribute to the result
2. **In forward pass**: These outputs are accumulated into a single log_prob
3. **In backward pass**: Outputs are treated as independent loss functions

This mismatch causes gradient double-counting:
- Each log PDF contributes to log_prob (correct)
- Each log PDF also gets its own gradient seed (incorrect)

The gradient should flow from the single return value (log_prob), not from individual log PDF nodes.

---

## Possible Solutions

### Solution 1: Don't mark log PDFs as outputs
- Only mark nodes that aren't accumulated
- Problem: How do we know which nodes contribute?

### Solution 2: Change backward pass seeding
- Only seed the "true" output (accumulated log_prob)
- Problem: log_prob isn't a node in the graph

### Solution 3: Add explicit accumulator node
- Create a special node representing log_prob
- Mark only this node as output
- Seed only this node in backward pass

### Solution 4: Track accumulation separately
- Keep outputs for tracking
- Use different mechanism for gradient seeding