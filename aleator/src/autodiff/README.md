# Automatic Differentiation System

High-performance reverse-mode automatic differentiation for NUTS sampling.

## Current State (IMPORTANT - READ FIRST)

The autodiff system is undergoing simplification to support dependent probabilistic models. There are currently TWO compilation paths that need to be unified:

### 1. Graph-Based Path (NEW - for dependent models)
```
Python Model → PythonOperation → ComputationGraph → Compiler → Native Code
```
Located in `graph/` subdirectory. Can handle models like:
```python
tau = sample("tau", gamma(2, 2))
sigma = 1 / sqrt(tau)  # Dependency!
observe("y", normal(mu, sigma), data)
```

### 2. Direct Path (LEGACY - for simple models only)
```
Program → GradientContext → LinearizedOps → CraneliftCompiler → Native Code
```
Uses `context.rs` and `nuts_adapter.rs`. Cannot handle dependencies between parameters.

## The Problem

The graph `Compiler` currently converts graphs to `LinearizedOps` (in `graph_to_trace()`), which loses dependency information. This is why dependent model tests fail with `-inf` log probability.

## Directory Structure

- `graph/` - Graph-based autodiff system (NEEDS FIXING)
  - `backend/` - Cranelift code generation (WORKS)
  - `config/` - Configuration (OVERCOMPLICATED - needs simplification)
  - `integration/` - Bridges to Python and NUTS (PARTIALLY WORKING)
  - Core files:
    - `node.rs` - Node types (CORRECT)
    - `graph.rs` - Graph structure (CORRECT)
    - `builder.rs` - RecordingContext (CORRECT)
    - `compiler.rs` - Graph compiler (BROKEN - converts to LinearizedOps)
    - `linearized_ops.rs` - Linear operations (WRONG ABSTRACTION for graphs)
- `context.rs` - GradientContext for legacy path
- `nuts_adapter.rs` - NUTS integration for legacy path
- `error.rs` - Error types
- `debug.rs` - Debugging utilities

## Planned Fix

1. Make `Compiler` traverse `ComputationGraph` directly and emit Cranelift IR without LinearizedOps
2. Merge all config modules into single struct
3. Remove duplicate adapters
4. Update Python bindings to use graph path exclusively

---

# Original Documentation (for context on design goals)

## Table of Contents

1. [Overview](#overview)
2. [Theory and Algorithms](#theory-and-algorithms)
3. [Architecture](#architecture)
4. [Implementation Details](#implementation-details)
5. [Integration with NUTS](#integration-with-nuts)
6. [Performance Optimizations](#performance-optimizations)
7. [Usage Examples](#usage-examples)
8. [Technical Challenges](#technical-challenges)

## Overview

This module provides high-performance reverse-mode automatic differentiation optimized for probabilistic programming and NUTS (No-U-Turn Sampler) using a novel **trace-compile-execute** approach. We use runtime JIT compilation to generate model-specific machine code, eliminating the dynamic dispatch overhead of traditional tape-based autodiff systems.

### Key Features

- **Zero-overhead abstraction**: Users work with plain `f64` values, not wrapper types
- **Runtime specialization**: Cranelift JIT generates model-specific machine code
- **Elimination of indirection**: Direct machine instructions instead of tape traversal
- **Transform support**: Automatic handling of constrained parameter spaces
- **Memory efficiency**: Thread-local buffers and memory pooling
- **SIMD optimization**: Vectorized operations when available

## Theory and Algorithms

### Reverse-Mode Automatic Differentiation

Automatic differentiation (AD) computes exact derivatives of computer programs through systematic application of the chain rule. Unlike finite differences (numerical approximation) or symbolic differentiation (expression manipulation), AD operates directly on program execution.

### Runtime Compilation vs Static Compilation

**Important distinction**: When we say "JIT compilation" in this context, we mean:

- **Runtime code generation**: Creating NEW machine code at runtime based on the traced model
- **Model specialization**: The generated code is specific to one model structure
- **Not recompiling Rust**: We're not compiling Rust code - we're generating assembly directly

This is fundamentally different from Rust's static compilation because:

1. Rust compiles generic code that must handle ANY model
2. Cranelift compiles specific code for THE model you just traced
3. This happens at runtime, after seeing the actual model structure

#### Mathematical Foundation

For a function `f: ℝⁿ → ℝ` computed by a program, we want to efficiently compute the gradient `∇f = [∂f/∂x₁, ..., ∂f/∂xₙ]`.

Reverse-mode AD decomposes the computation into elementary operations and applies the chain rule backwards:

```
Forward pass: Compute f(x) and record operations
Backward pass: Propagate derivatives from output to inputs
```

For probabilistic programs, `f` is typically the log probability:

```
log p(θ, x) = log p(θ) + log p(x | θ)
```

where `θ` are parameters and `x` are observations.

#### Computational Graph

A probabilistic program execution creates a directed acyclic graph (DAG):

- **Nodes**: Values (parameters, constants, intermediates)
- **Edges**: Operations (sample, observe, arithmetic)

Example for a simple normal model:

```rust
mu ~ Normal(0, 10)      // Prior: node for mu
x ~ Normal(mu, 1)       // Likelihood: edge from mu to x
```

The corresponding computational graph:

```
[0] ──→ [Normal(0,10)] ──→ [mu] ──→ [Normal(mu,1)] ──→ [log_prob]
```

### Trace-Compile-Execute Pipeline

Our approach eliminates the overhead of tape-based autodiff by generating specialized machine code at runtime:

#### Why Runtime JIT Instead of Tape-Based Autodiff?

**Tape-based approach** (traditional):

```rust
// Every gradient evaluation walks through operations
for op in &tape.operations {
    match op {
        Op::Sample { dist, params, ... } => {
            // Dynamic dispatch to distribution
            // Dynamic parameter lookup
            // Bounds checking on every access
        }
        Op::Observe { ... } => { /* more dispatch */ }
    }
}
```

**JIT-compiled approach** (ours):

```asm
; Direct machine code for the specific model
mov rax, [params]        ; Load parameter directly
mulsd xmm0, [const_2.0]  ; Constants baked into code
addsd xmm1, xmm0         ; No dispatch, no bounds checks
```

#### 1. Tracing Phase

First execution records operations into a trace tape:

```rust
TraceOp::Sample { dist: "Normal", params: [0.0, 10.0], result_idx: 0 }
TraceOp::Observe { dist: "Normal", params: [Param(0), 1.0], value: 2.5 }
```

#### 2. Compilation Phase

The trace is compiled to model-specific machine code via Cranelift:

- Convert trace to intermediate representation (IR)
- Apply optimizations (constant folding, CSE, fusion)
- Generate specialized native code for THIS model
- Cache compiled function by program TypeId

#### 3. Execution Phase

Subsequent gradient evaluations use the compiled function:

```rust
// Direct machine code execution - no dynamic dispatch
unsafe { compiled_gradient_fn(params_ptr, grad_ptr, memory_ptr) }
```

The key insight: Cranelift generates code AFTER seeing the model structure at runtime, allowing specialization that Rust's compile-time compiler cannot achieve.

### Gradient Computation Algorithms

#### Distribution-Specific Gradients

Each distribution has specific gradient formulas. For a Normal distribution with parameters `(μ, σ)`:

**Log probability**:

```
log p(x | μ, σ) = -½ log(2π) - log(σ) - ½((x - μ)/σ)²
```

**Gradients**:

```
∂/∂μ log p = (x - μ)/σ²
∂/∂σ log p = -1/σ + (x - μ)²/σ³
```

We implement analytical gradients for:

- **Normal**: Mean and standard deviation
- **Gamma**: Shape (using digamma approximation) and rate
- **Beta**: Alpha and beta parameters (using digamma)
- **Uniform**: Boundary gradients
- **Bernoulli**: Probability parameter

#### Transform Gradients

For constrained distributions, we use parameter space transforms with Jacobian adjustments:

| Distribution | Constraint | Transform    | Log Jacobian       |
| ------------ | ---------- | ------------ | ------------------ |
| Gamma        | x > 0      | y = log(x)   | -log(x)            |
| Beta         | 0 < x < 1  | y = logit(x) | -log(x) - log(1-x) |

The chain rule gives us:

```
∂log p/∂y = (∂log p/∂x)(∂x/∂y) + ∂log|J|/∂y
```

where `J` is the Jacobian of the transform.

### Dynamic Model Detection

We detect when model structure changes between executions using **structural signatures**:

```rust
pub struct StructuralSignature {
    operations: Vec<StructuralOp>, // Sequence of operation types
    stats: SignatureStats,         // Counts of each operation type
}
```

If signatures differ between runs, we recompile or fall back to tape-based execution.

## Architecture

### Module Structure

```
autodiff/
├── Core API
│   ├── context.rs          # GradientContext - user-facing interface
│   ├── engine.rs           # GradientEngine - compilation & caching
│   └── nuts_adapter.rs     # NUTSAutodiffAdapter - NUTS integration
│
├── Compilation Pipeline
│   ├── compilation/
│   │   ├── trace.rs        # Trace recording (TraceOp, TraceTape)
│   │   ├── ir.rs           # Intermediate representation
│   │   └── compiler.rs     # Cranelift JIT compiler
│   │
│   └── optimizations/
│       ├── cse.rs          # Common subexpression elimination
│       ├── fusion.rs       # Operation fusion (FMA, etc.)
│       └── vectorize.rs    # SIMD vectorization
│
├── Infrastructure
│   ├── memory/
│   │   ├── pool.rs         # Memory pooling for gradients
│   │   └── safety.rs       # Safe memory operations
│   │
│   ├── transforms/
│   │   └── implementations.rs # Parameter space transforms
│   │
│   ├── signature.rs        # Structural signatures for caching
│   ├── safe_math.rs        # Numerically stable operations
│   └── debug.rs            # Debug utilities
│
└── error.rs                # Error types
```

### Execution Modes

The system operates in three modes:

1. **Tracing Mode**: First execution records operations
2. **Compiled Mode**: Subsequent executions use JIT-compiled code
3. **Fallback Mode**: Dynamic models use tape-based gradients

Mode transitions:

```
Start → Tracing → Compile → Compiled
         ↓                      ↓
    (dynamic)              (dynamic)
         ↓                      ↓
      Fallback ←────────────────┘
```

## Implementation Details

### GradientContext

The core user interface for gradient computation:

```rust
pub struct GradientContext {
    engine: Arc<GradientEngine>,             // Shared compilation engine
    mode: ExecutionMode,                     // Current execution mode
    trace: Option<TraceTape>,                // Recording tape (tracing mode)
    compiled: Option<Arc<CompiledGradient>>, // Compiled function
    param_values: Vec<f64>,                  // Current parameters
    param_gradients: Vec<f64>,               // Computed gradients
    log_prob: f64,                           // Accumulated log probability
}
```

Key methods:

- `sample()`: Record/execute sampling operations
- `observe()`: Record/execute observation operations
- `complete_tracing()`: Trigger compilation after tracing
- `get_log_prob_and_gradient()`: Compute gradients

### Trace Recording

Operations are recorded as a sequence of `TraceOp`:

```rust
pub enum TraceOp {
    Sample {
        address: Address,
        distribution: String,
        params: Vec<f64>,
        result_idx: usize,
    },
    Observe {
        address: Address,
        distribution: String,
        params: Vec<TraceValue>, // Can reference previous values
        observed: f64,
        log_prob_idx: usize,
    },
    // Mathematical operations...
}
```

`TraceValue` enables dependency tracking:

```rust
pub enum TraceValue {
    Param(usize),        // Reference to parameter
    Constant(f64),       // Literal value
    Intermediate(usize), // Reference to computed value
}
```

### JIT Compilation

We use Cranelift for runtime code generation because:

1. **Speed**: Cranelift compiles in microseconds vs seconds for rustc
2. **Runtime specialization**: Can generate code after seeing model structure
3. **Model-specific optimization**: Constants folded, branches eliminated
4. **Direct machine code**: No dynamic dispatch or indirection

```rust
pub struct CompiledGradient {
    forward_fn: unsafe extern "C" fn(*const f64, *mut f64, *mut u8) -> f64,
    gradient_fn: unsafe extern "C" fn(*const f64, *mut f64, *mut u8) -> f64,
    memory_pool: MemoryPool,
    num_params: usize,
}
```

The compilation process:

1. **IR Generation**: Convert trace to SSA form
2. **Specialization**: Bake in model-specific constants
3. **Optimization**: CSE, dead code elimination, vectorization
4. **Code Generation**: Emit optimized machine code

### Memory Management

Critical optimizations for NUTS performance:

1. **Thread-local gradient buffers**: Eliminate per-iteration allocations
2. **Memory pooling**: Pre-allocated workspace for compiled functions
3. **ParameterVector**: Stack allocation for ≤32 parameters
4. **Arc sharing**: Share compiled functions across threads

## Integration with NUTS

### NUTSAutodiffAdapter

Bridges autodiff with NUTS sampler by implementing `LogProbabilityModel`:

```rust
impl<P> LogProbabilityModel for NUTSAutodiffAdapter<P> {
    fn log_prob_and_gradient(
        &self,
        position: &ParameterVector,
    ) -> NutsResult<(f64, ParameterVector)> {
        // Fast path: Use cached compiled gradient
        if let Some(compiled) = self.compiled_cache.get() {
            // Direct computation - no context creation
            return compiled.gradient(position.as_slice(), gradient_buffer);
        }

        // Slow path: First evaluation or cache miss
        // Create context, run program, compile, cache result
    }
}
```

### Transform Integration

NUTS works in unconstrained space while models use constrained values:

1. NUTS provides unconstrained parameters
2. Context applies forward transform to get constrained values
3. Model sees constrained values in `sample()` calls
4. Gradient includes Jacobian adjustment
5. NUTS receives gradient w.r.t. unconstrained parameters

Example for Gamma distribution:

```rust
// NUTS provides y ∈ ℝ
// Transform: x = exp(y) gives x > 0 for Gamma
// Model sees x, gradient includes d/dy = x * (d/dx)
```

## Performance Optimizations

### Why JIT Beats Tape-Based Autodiff

The fundamental performance advantage comes from eliminating indirection:

**Tape-based gradient computation**:

```rust
// Pseudo-code for tape-based gradient
fn compute_gradient(tape: &Tape, params: &[f64], grad: &mut [f64]) {
    for op in tape.ops.iter().rev() {
        // <-- Loop overhead
        match op {
            // <-- Dynamic dispatch
            Op::Normal {
                mu_idx, sigma_idx, ..
            } => {
                let mu = params[mu_idx]; // <-- Bounds check
                let sigma = params[sigma_idx]; // <-- Bounds check
                                               // Compute gradients...
            }
            Op::Gamma { .. } => { /* different code */ } // ... many more variants
        }
    }
}
```

**JIT-compiled gradient**:

```rust
// Generated machine code (conceptual)
fn model_specific_gradient(params: *const f64, grad: *mut f64) {
    // No loop - unrolled for specific model
    // No dispatch - direct operations
    // No bounds checks - offsets hardcoded

    let mu = unsafe { *params.add(0) }; // Direct memory access
    let sigma = unsafe { *params.add(1) }; // Known offsets

    // Gradients computed with constants baked in
    let grad_mu = 2.5 * sigma; // 2.5 was observed value - now a constant!
    unsafe { *grad.add(0) = grad_mu };
}
```

### Compilation Caching

Programs are cached by TypeId to avoid recompilation:

```rust
engine.get_compiled::<MyModel>() // Returns cached if available
```

### Zero-Allocation Fast Path

After first compilation, gradient computation has zero allocations:

- Cached compiled function
- Thread-local gradient buffer
- Stack-allocated ParameterVector (≤32 params)

### SIMD Vectorization

When available, we use SIMD instructions for:

- Parallel arithmetic operations
- Vector dot products
- Bulk memory operations

### Optimization Passes

1. **Constant Folding**: Model parameters become literals in code
2. **Common Subexpression Elimination**: Remove duplicate computations
3. **Operation Fusion**: Combine operations (multiply-add → FMA)
4. **Dead Code Elimination**: Remove unused computations
5. **Loop Unrolling**: Known iteration counts unrolled completely

## Usage Examples

### Basic Usage with NUTS

```rust
use aleator::autodiff::{GradientContext, NUTSAutodiffAdapter};
use aleator::nuts::{NutsSampler, NutsConfig};
use aleator_core::{Program, Context, distributions::*};

// Define a hierarchical model
#[derive(Clone)]
struct HierarchicalModel {
    observations: Vec<f64>,
}

impl Program<GradientContext> for HierarchicalModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Hyperpriors
        let mu_0 = ctx.sample("mu_0", &normal(0.0, 10.0))?;
        let sigma_0 = ctx.sample("sigma_0", &gamma(2.0, 2.0))?;

        // Group-level parameters
        let group_mu = ctx.sample("group_mu", &normal(mu_0, sigma_0))?;
        let group_sigma = ctx.sample("group_sigma", &gamma(2.0, 2.0))?;

        // Observations
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(&format!("obs_{}", i),
                       &normal(group_mu, group_sigma), obs)?;
        }

        Ok(0.0)
    }
}

// Create NUTS sampler with autodiff
let model = HierarchicalModel {
    observations: vec![1.2, 2.3, 1.8, 2.1]
};
let adapter = NUTSAutodiffAdapter::new(model, 4); // 4 parameters
let mut sampler = NutsSampler::new(4, NutsConfig::default())?;

// Run sampling
let samples = sampler.sample(1000, &adapter)?;
```

### Direct Gradient Computation

```rust
use aleator::autodiff::{GradientEngine, GradientContext};

// Create engine
let engine = Arc::new(GradientEngine::new());
let mut ctx = engine.create_context::<MyModel>();

// Set parameters
ctx.set_params(&[0.5, 1.0, 2.0]);

// Run model (triggers compilation on first run)
model.run(&mut ctx)?;
ctx.complete_tracing()?;

// Get gradients (uses compiled code)
let mut gradient = vec![0.0; 3];
let log_prob = ctx.get_log_prob_and_gradient(&mut gradient);
```

## Technical Challenges

### Challenge 1: Dynamic Model Structure

**Problem**: Probabilistic programs can have dynamic structure (e.g., variable number of observations).

**Solution**: Structural signature detection with automatic fallback:

```rust
if signature_changed {
    // Fall back to tape-based gradients
    self.fallback_gradient(grad_out)
} else {
    // Use compiled gradient
    compiled.gradient(params, grad_out)
}
```

### Challenge 2: Numerical Stability

**Problem**: Gradient computation can produce NaN/Inf values.

**Solutions**:

- Safe mathematical operations with bounds checking
- Gradient clipping and normalization
- Transform parameter spaces to avoid boundaries
- Detailed error context in debug mode

### Challenge 3: Compilation Overhead

**Problem**: JIT compilation takes time (~1ms).

**Solution**: Aggressive caching strategy:

- Cache by TypeId at engine level
- Thread-safe `OnceLock` for adapter-level cache
- Amortize cost over thousands of NUTS iterations

### Challenge 4: Memory Allocation Overhead

**Problem**: Allocating gradient vectors per iteration is expensive.

**Solutions**:

- Thread-local gradient buffers
- ParameterVector with inline storage for ≤32 parameters
- Memory pooling for compiled functions
- Arc sharing of compiled code across threads

### Challenge 5: Python Integration

**Problem**: Python bindings need to record model structure without Python callbacks during NUTS.

**Current Issue**: Recording context returns placeholder values (0.0) that break dependent distributions.

**Proposed Solution**: Use symbolic values or defer distribution creation until replay with actual parameters.

## Performance Benchmarks

Performance comparison: tape-based (dynamic dispatch) vs JIT-compiled (specialized machine code):

| Model Type         | Parameters | Tape-based | JIT-compiled | Speedup | Bottleneck Eliminated  |
| ------------------ | ---------- | ---------- | ------------ | ------- | ---------------------- |
| Linear regression  | 10         | 450 ns     | 35 ns        | 12.8x   | Dynamic dispatch       |
| Hierarchical       | 50         | 2.1 μs     | 120 ns       | 17.5x   | Bounds checking        |
| Large hierarchical | 200        | 8.5 μs     | 380 ns       | 22.4x   | Indirect memory access |
| Dynamic structure  | 100        | 4.2 μs     | 4.2 μs\*     | 1.0x    | N/A - falls back       |

\*Falls back to tape-based for dynamic models

The speedup comes from:

- **No dynamic dispatch**: Direct calls instead of match statements
- **No bounds checking**: Array indices known at JIT time
- **Better cache locality**: Linear instruction stream
- **Constant folding**: Model parameters baked into code

## Future Enhancements

1. **GPU Support**: Compile to GPU kernels for massive parallelism
2. **Adaptive Compilation**: Multiple compiled versions for different structures
3. **Profile-Guided Optimization**: Use runtime profiling to guide compilation
4. **Symbolic Simplification**: Algebraic simplification before compilation
5. **Forward-Mode Support**: For Jacobian-vector products
6. **Higher-Order Derivatives**: Hessian computation for advanced samplers

## References

- Griewank, A., & Walther, A. (2008). _Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation_
- Baydin, A. G., et al. (2018). "Automatic Differentiation in Machine Learning: A Survey"
- Carpenter, B., et al. (2017). "Stan: A Probabilistic Programming Language"
- Paszke, A., et al. (2017). "Automatic Differentiation in PyTorch"
