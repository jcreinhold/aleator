# aleator-autodiff

Automatic differentiation for gradient-based MCMC sampling, using JIT compilation for maximum performance.

## What This Crate Does

Provides reverse-mode automatic differentiation specifically optimized for probabilistic programming. Programs are traced once, compiled to machine code, then executed thousands of times.

The crate enables:

- Gradient computation for NUTS and HMC samplers
- Automatic handling of parameter constraints
- Zero-overhead execution after compilation
- Integration with the broader Aleator ecosystem

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
aleator-autodiff = "0.1"
```

Define a model and compute gradients:

```rust
use aleator_autodiff::{GradientContext, NUTSAutodiffAdapter};
use aleator_core::{Program, distributions::*};

#[derive(Clone)]
struct MyModel;

impl Program<GradientContext> for MyModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64> {
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        ctx.observe("x", &normal(mu, 1.0), 2.0)?;
        Ok(mu)
    }
}

// Use with NUTS
let adapter = NUTSAutodiffAdapter::new(MyModel, 1);
let (log_prob, gradient) = adapter.log_prob_and_gradient(&params)?;
```

## Architecture: Trace-Compile-Execute

The system works in three phases:

### 1. Trace Phase

First execution records operations into a trace:

- Sample operations with distribution parameters
- Observe operations with data
- Mathematical operations between values

### 2. Compile Phase

The trace is compiled to machine code via Cranelift JIT:

- Convert to intermediate representation
- Apply optimizations (constant folding, CSE)
- Generate model-specific native code
- Cache by program type

### 3. Execute Phase

Subsequent evaluations use compiled code:

- Direct machine instructions
- No dynamic dispatch
- No bounds checking
- Constants baked into code

## Performance Advantages

Traditional tape-based autodiff requires walking through operations:

```rust
// Tape-based: Dynamic dispatch on every gradient evaluation
for op in &tape.operations {
    match op {
        Op::Sample { dist, params, ... } => { /* dispatch */ }
        Op::Observe { ... } => { /* more dispatch */ }
    }
}
```

JIT compilation generates specialized code:

```asm
; Direct machine code for your specific model
mov rax, [params]        ; Load parameter directly
mulsd xmm0, [const_2.0]  ; Constants baked in
addsd xmm1, xmm0         ; No dispatch overhead
```

Benchmarks show 10-100x speedup:

| Model Type   | Parameters | Tape-based | JIT-compiled | Speedup |
| ------------ | ---------- | ---------- | ------------ | ------- |
| Linear       | 10         | 450 ns     | 35 ns        | 12.8x   |
| Hierarchical | 50         | 2.1 μs     | 120 ns       | 17.5x   |
| Large model  | 200        | 8.5 μs     | 380 ns       | 22.4x   |

## Core Components

### GradientContext

The main interface for gradient-aware programs:

```rust
pub struct GradientContext {
    mode: ExecutionMode,                 // Recording or Execution
    graph_builder: Option<GraphBuilder>, // For recording
    parameters: Vec<f64>,                // Current parameter values
    log_prob: f64,                       // Accumulated log probability
}

impl Context for GradientContext {
    fn sample(&mut self, address: impl IntoAddress, dist: &dyn Distribution) -> Result<f64>;
    fn observe(
        &mut self,
        address: impl IntoAddress,
        dist: &dyn Distribution,
        value: f64,
    ) -> Result<()>;
}
```

### Execution Modes

The context operates in two modes:

**Recording Mode**: Build computation graph

- Creates parameter nodes
- Records operations
- Tracks dependencies

**Execution Mode**: Normal sampling

- Uses real parameter values
- Accumulates log probability
- No graph building

### NUTSAutodiffAdapter

Bridges autodiff with NUTS sampler:

```rust
impl LogProbabilityModel for NUTSAutodiffAdapter<P> {
    fn log_prob_and_gradient(&self, position: &ParameterVector) -> Result<(f64, ParameterVector)> {
        // Fast path: use compiled function
        if let Some(compiled) = &self.compiled {
            return compiled.compute(position);
        }

        // First run: trace, compile, cache
        let graph = self.trace_program()?;
        self.compiled = Some(compile(graph)?);
        self.compiled.compute(position)
    }
}
```

## Parameter Constraints

The system automatically handles constrained parameters:

| Distribution | Constraint    | Transform    | Jacobian Adjustment |
| ------------ | ------------- | ------------ | ------------------- |
| Gamma        | x > 0         | y = log(x)   | -log(x)             |
| Beta         | 0 < x < 1     | y = logit(x) | -log(x) - log(1-x)  |
| Normal       | Unconstrained | None         | 0                   |

NUTS works in unconstrained space while models see constrained values:

1. NUTS provides unconstrained parameters
2. Transform to constrained space for model
3. Model computes with natural parameterization
4. Gradient includes Jacobian adjustment
5. NUTS receives gradient w.r.t. unconstrained space

## Distribution Support

Analytical gradients implemented for:

- **Normal**: Mean and standard deviation
- **Gamma**: Shape and rate (using digamma)
- **Beta**: Alpha and beta (using digamma)
- **Uniform**: Boundary parameters
- **Bernoulli**: Probability parameter
- **Exponential**: Rate parameter

Each distribution has optimized gradient computation:

```rust
// Example: Normal distribution gradient
// log p(x|μ,σ) = -½log(2π) - log(σ) - ½((x-μ)/σ)²
// ∂/∂μ = (x-μ)/σ²
// ∂/∂σ = -1/σ + (x-μ)²/σ³
```

## Memory Management

Critical optimizations for NUTS performance:

- **Thread-local buffers**: Eliminate per-iteration allocations
- **Memory pooling**: Pre-allocated workspace
- **Stack allocation**: For ≤32 parameters
- **Arc sharing**: Compiled functions shared across threads

After compilation, gradient computation has zero allocations in the hot path.

## Error Handling

Comprehensive error types with context:

```rust
pub enum AutodiffError {
    Trace(String),           // Recording phase errors
    Compilation(String),     // JIT compilation failures
    Graph(String),           // Graph construction issues
    Memory(String),          // Allocation problems
    DynamicModel,            // Model structure changed
    UnsupportedDistribution, // Unknown distribution type
}
```

Debug mode provides detailed error context:

```
╭─ Mathematical Error in Probabilistic Model ─────────────────╮
│  Error: Attempted log(-0.5000)                               │
│         Log requires positive values                         │
│  Location: NormalLogPdf                                      │
│  Instruction: #42                                           │
╰───────────────────────────────────────────────────────────────╯
```

## Integration Example

Complete example with hierarchical model:

```rust
use aleator_autodiff::{GradientContext, NUTSAutodiffAdapter};
use aleator_nuts::{NutsSampler, NutsConfig};
use aleator_core::{Program, distributions::*};

#[derive(Clone)]
struct HierarchicalModel {
    observations: Vec<f64>,
}

impl Program<GradientContext> for HierarchicalModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<()> {
        // Hyperpriors
        let mu_0 = ctx.sample("mu_0", &normal(0.0, 10.0))?;
        let sigma_0 = ctx.sample("sigma_0", &gamma(2.0, 2.0))?;

        // Group parameters
        let group_mu = ctx.sample("group_mu", &normal(mu_0, sigma_0))?;
        let group_sigma = ctx.sample("group_sigma", &gamma(2.0, 2.0))?;

        // Observations
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(
                format!("obs_{}", i),
                &normal(group_mu, group_sigma),
                obs
            )?;
        }

        Ok(())
    }
}

// Create and run NUTS sampler
let model = HierarchicalModel {
    observations: vec![1.2, 2.3, 1.8, 2.1],
};

let adapter = NUTSAutodiffAdapter::new(model, 4);
let mut sampler = NutsSampler::new(NutsConfig::default());
let samples = sampler.sample(1000, &adapter)?;
```

## Design Philosophy

The autodiff system follows these principles:

1. **Zero-cost abstractions**: Users write with f64, not wrapper types
2. **Pay-for-what-you-use**: Compilation cost amortized over iterations
3. **Fail gracefully**: Automatic fallback for dynamic models
4. **Production focus**: Numerical stability and comprehensive error handling
5. **Scalability**: Batch operations (Sum, Product) handle 1000+ parameters without stack overflow

## Key Features

### Stack Overflow Prevention

The system automatically handles models with thousands of parameters through:

- **Iterative graph traversal**: No recursion limits
- **Tree balancing**: O(n) → O(log n) depth reduction
- **Batch operations**: Sum and Product for efficient large-scale computation

### Performance Optimizations

- **JIT compilation**: 10-100x speedup over tape-based autodiff
- **Distribution-aware CSE**: Preserves semantic context
- **Memory efficiency**: 50% reduction for deep chains via batch operations

## Limitations

- Models must have static structure for compilation
- Dynamic models fall back to slower tape-based execution
- Initial compilation takes ~100-500μs
- Requires Cranelift JIT (adds ~2MB to binary)

## See Also

- [aleator-nuts](../aleator-nuts) - NUTS sampler using this autodiff
- [aleator-distributions](../aleator-distributions) - Core distribution types
- [Cranelift](https://github.com/bytecodealliance/wasmtime/tree/main/cranelift) - JIT compiler backend
