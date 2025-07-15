# Aleator Design Philosophy and Architecture

## Overview

Aleator is a probabilistic programming language (PPL) crate for Rust that prioritizes simplicity, mathematical correctness, idiomatic Rust usage, and business value for real-world applications. This document captures the design philosophy, research findings, and architectural decisions that guide the implementation.

## Problems with Previous Approach

### Architectural Issues

The initial implementation suffered from **complected** concerns (Rich Hickey's "Simple Made Easy"):

1. **`Trace`** tried to be: execution log + replay mechanism + inference state + parameter storage
2. **`Executor`** mixed: program execution + trace recording + RNG management
3. **MCMC** tightly coupled to trace format, making new algorithms hard to add
4. **No gradient path** for modern algorithms (HMC/NUTS, variational inference)
5. **Distribution parameters not stored** - unable to reconstruct distributions for MCMC

### Mathematical Issues

- **Incorrect MCMC proposals**: Using Gaussian noise for all parameter types (even Beta distributions)
- **Wrong log probabilities**: Hardcoded Normal(0,1) instead of actual model distributions
- **No autodiff support**: Modern inference algorithms require gradient computation
- **Broken detailed balance**: Incorrect proposal/acceptance mechanisms

### Software Engineering Issues

- **Effect handlers**: Not idiomatic Rust, poor performance characteristics
- **Tight coupling**: Changes to one component required changes to many others
- **Complex user interface**: Required understanding of internal architecture
- **No zero-cost abstractions**: Virtual dispatch in hot paths

## Design Philosophy

### Rich Hickey's "Simple Made Easy" Applied

**Simple** (one role, one concept) vs **Easy** (familiar, convenient):

- **Simple**: Separate program definition from execution strategy
- **Simple**: One abstraction per mathematical concept (scalars, contexts, programs)
- **Simple**: Composition over inheritance (generic specialization)
- **Easy**: Familiar Rust patterns (Context, Result, generics)
- **Easy**: Reasonable defaults with expert escape hatches

### Mathematical Correctness (Giry Monad Perspective)

From probability theory, we need:

- **Measure Preservation**: Inference must preserve probabilistic semantics
- **Compositionality**: `P(A,B) = P(A) * P(B|A)` - conditional independence
- **Gradient Information**: For modern algorithms (HMC/NUTS, VI)
- **Effect Separation**: Distinguish between sampling and conditioning

### Idiomatic Rust Principles

**Zero-Cost Abstractions**: Generics and monomorphization eliminate runtime overhead

- Programs generic over `Scalar` type
- Compile-time specialization for different backends
- No virtual dispatch in hot paths

**Ownership & Borrowing**: Work with the type system, not against it

- Context pattern (`&mut Context`) familiar to Rust developers
- Interior mutability (`Arc<RwLock>`) only where mathematically necessary
- Return values rather than mutation for gradient computation

**Error Handling**: Explicit, composable error management

- `Result<T, ProgramError>` for all fallible operations
- Rich error types with context
- No panics in user-facing APIs

## Research Findings

### Modern Rust ML Framework Patterns

Research into Candle (Hugging Face) and Burn frameworks revealed successful patterns:

**Candle's Approach**:

- Interior mutability: `Arc<RwLock<Storage>>` for shared tensor state
- Functional gradients: `backward()` returns `GradStore`, doesn't mutate tensors
- Minimalist design focused on performance and deployment

**Burn's Approach**:

- Ownership-based thread safety: modules own their weights
- Backend abstraction: generic over `Backend` trait with compile-time specialization
- Dynamic computational graphs with JIT compilation

**Key Insights**:

1. **Context-Driven Execution**: Like `std::io::Read` - programs take `&mut Context`
2. **Interior Mutability**: `Arc<RwLock<>>` for shared mutable state where needed
3. **Generic Specialization**: Zero-cost abstractions via compile-time monomorphization
4. **Return Values, Don't Mutate**: Functional approach to gradient computation
5. **Backend Traits**: Swappable backends but concrete hot paths

## Proposed Architecture: Context-Based Probabilistic Programming

### Core Design Principles

- **Programs are functions** that take `&mut Context<S>` and return `Result<S, Error>`
- **Contexts handle execution** - sampling, observation, trace building
- **Scalars abstract computation** - simple `f64` vs autodiff for gradients
- **Inference algorithms are generic** over scalar types, specialized at compile time

### Type System Design

```rust
// 1. Scalar abstraction for different computational backends
trait Scalar: Copy + Clone + Send + Sync + 'static {
    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
    fn add(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    fn log(self) -> Self;
    fn exp(self) -> Self;
}

// 2. Simple backend for forward sampling/basic MCMC
#[derive(Copy, Clone, Debug)]
struct SimpleScalar(f64);

// 3. Autodiff backend for HMC/NUTS/VI
struct AutodiffScalar {
    value: f64,
    tape: Arc<GradientTape>,
}

// 4. Context for program execution (like BufReader for IO)
pub struct Context<S: Scalar> {
    trace: Arc<RwLock<ExecutionTrace<S>>>,
    rng: Box<dyn RngCore + Send>,
    address_stack: Vec<String>,
}

// 5. Programs are just functions
type Program<S> = dyn Fn(&mut Context<S>) -> Result<S, ProgramError>;
```

### Key Benefits

**Mathematical Correctness**:

- Gradient computation built-in for HMC/NUTS via autodiff scalars
- Proper measure theory through scalar abstraction
- Type-safe probabilistic programming prevents many errors
- Composable program structure maintains mathematical properties

**Performance**:

- Monomorphization eliminates virtual dispatch in hot paths
- Interior mutability only where mathematically necessary
- Memory layout optimized per backend
- Zero-cost abstractions for common operations

**Rust Idioms**:

- Context pattern familiar to Rust developers (like `std::io`)
- Works with ownership system rather than fighting it
- Explicit error handling with `Result` types
- Generic specialization for different use cases

**Business Value**:

- Simple API for non-statisticians: `infer(model, config)`
- Familiar patterns for Rust developers reduce learning curve
- High performance suitable for production deployment
- Easy integration with existing Rust codebases

## User Experience Design

### Simple Case (Hide Complexity)

```rust
// Define model as a function
fn linear_regression(ctx: &mut Context<impl Scalar>) -> Result<impl Scalar, ProgramError> {
    let slope = ctx.sample("slope", normal(0.0, 10.0))?;
    let intercept = ctx.sample("intercept", normal(0.0, 10.0))?;
    let sigma = ctx.sample("sigma", log_normal(0.0, 1.0))?;

    for (i, (x, y)) in data.iter().enumerate() {
        let mu = slope * x + intercept;
        ctx.observe(&format!("y_{}", i), normal(mu, sigma), *y)?;
    }

    Ok((slope, intercept, sigma))
}

// One-liner inference with sensible defaults
let result = infer(linear_regression, Config::default())?;
```

### Advanced Case (Full Control)

```rust
// Gradient-based inference automatically uses autodiff
let mcmc_result = MCMC::<AutodiffScalar>::nuts()
    .chains(4)
    .warmup(1000)
    .samples(2000)
    .step_size(0.01)
    .sample(linear_regression, initial_values)?;

// Variational inference for large-scale problems
let vi_result = VariationalInference::<AutodiffScalar>::mean_field()
    .learning_rate(0.01)
    .iterations(5000)
    .fit(linear_regression, guide_function)?;
```

### Expert Case (Composable)

```rust
// Full control over execution context
let mut ctx = Context::<AutodiffScalar>::new()
    .with_rng(ChaCha8Rng::seed_from_u64(42))
    .with_capacity(1000);

let result = linear_regression(&mut ctx)?;
let trace = ctx.into_trace();

// Custom inference algorithm
let custom_mcmc = CustomMCMC::new(trace)
    .with_kernel(MyKernel::new())
    .with_diagnostics(true)
    .run(10000)?;
```

## Implementation Strategy

### Phase 1: Core Foundation

1. **Scalar trait and implementations** - Simple and autodiff backends
2. **Context execution system** - Program execution with tracing
3. **Distribution integration** - Generic over scalar types
4. **Basic testing infrastructure** - Unit and integration tests

### Phase 2: MCMC Implementation

1. **Metropolis-Hastings** - Distribution-aware proposals
2. **HMC/NUTS** - Using autodiff for gradients
3. **Convergence diagnostics** - R-hat, ESS, effective sample size
4. **Multi-chain sampling** - Parallel execution with proper seeding

### Phase 3: Advanced Algorithms

1. **Variational inference** - Mean-field and full-rank approximations
2. **Automatic differentiation** - Integration with Candle or similar
3. **GPU support** - CUDA backend for large-scale problems
4. **Streaming inference** - Online algorithms for large datasets

### Phase 4: Production Features

1. **Model serialization** - Save/load trained models
2. **Model comparison** - WAIC, LOO, model selection tools
3. **Optimization** - Performance tuning and profiling
4. **Documentation** - Comprehensive guides and examples

## Success Metrics

**Mathematical Correctness**:

- [ ] All MCMC diagnostics pass for standard test problems
- [ ] Gradients computed correctly for autodiff backend
- [ ] Posterior distributions match analytical solutions where available
- [ ] Variational inference converges to correct approximations

**Performance**:

- [ ] Competitive with PyMC/Stan on standard benchmarks
- [ ] Zero-cost abstractions verified with profiling
- [ ] Memory usage scales linearly with problem size
- [ ] GPU acceleration provides expected speedups

**Usability**:

- [ ] Non-statisticians can implement standard models in <50 lines
- [ ] Documentation examples run without modification
- [ ] Error messages provide actionable guidance
- [ ] Integration with existing Rust projects is straightforward

**Engineering Quality**:

- [ ] 100% test coverage for core algorithms
- [ ] No unsafe code in public APIs
- [ ] Clippy clean with pedantic lints
- [ ] Comprehensive benchmarks and performance regression tests

## Future Extensions

**Advanced Sampling**:

- Sequential Monte Carlo (SMC)
- Parallel tempering and other ensemble methods
- Approximate Bayesian computation (ABC)

**Model Extensions**:

- Gaussian processes
- Deep probabilistic models
- Causal inference primitives

**Computational Backends**:

- Distributed computing support
- WebAssembly compilation
- Embedded system deployment

This design provides a solid foundation for a production-ready probabilistic programming library that serves real business needs while maintaining mathematical rigor and Rust's performance characteristics.
