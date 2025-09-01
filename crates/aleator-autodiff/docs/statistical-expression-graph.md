# Statistical Expression Graph

## Definition

A Statistical Expression Graph (SEG) is a directed acyclic graph where:

- Each node is an expression that evaluates to a scalar value
- Expressions include arithmetic operations, mathematical functions, and statistical operations
- Statistical operations compute log densities, not samples
- The graph represents both the computation and its derivative structure

Formally: SEG = (E, D, P) where:

- E: Set of expressions, E = E_det ∪ E_stat
  - E_det: Deterministic expressions (Add, Mul, Log, etc.)
  - E_stat: Statistical expressions (NormalLogPdf, RandomVariable, etc.)
- D: Dependencies, D ⊆ E × E
- P: Computation pattern, P ∈ {DirectOutput(e), LogProbAccumulation({e₁, ..., eₙ})}

## How SEG Differs from Related Concepts

### Stochastic Computation Graphs (Schulman et al., 2015)

SCGs represent sampling operations. Their stochastic nodes sample values and require gradient estimators (REINFORCE, reparameterization).

SEGs compute log densities. Our RandomVariable nodes declare distributions but don't sample. All gradients flow through standard automatic differentiation of log-pdf expressions.

### Factor Graphs

Factor graphs represent factorizations of joint distributions. Nodes are random variables, edges are factors.

SEGs mix deterministic computation with probability. `Add(x, y)` and `NormalLogPdf(z, x, y)` coexist. The graph computes log P(θ|data) and its gradient.

### Computation Graphs (TensorFlow, PyTorch)

Computation graphs focus on tensor operations. Statistical operations are library functions, not first-class nodes.

SEGs make statistical operations first-class expressions. The compiler recognizes and optimizes statistical patterns (conjugacy, marginalization).

### Probabilistic Program ASTs (Stan)

Stan's AST represents program syntax. Optimization happens at the C++ level after code generation.

SEGs support graph-level transformations. We identify conjugate pairs, marginalize discrete variables, and compress sufficient statistics before compilation.

## Implementation in Aleator

The codebase implements SEGs with:

```rust
enum Expr {
    // Deterministic
    Constant(f64),
    Parameter { index, constraint },
    Add, Mul, Log, // ...

    // Statistical
    NormalLogPdf,        // log P(x|μ,σ)
    RandomVariable {     // Distribution declaration
        distribution,
        parameters,
        is_observed,
        observed_value,
    },
    BetaBinomialLogPmf,  // Marginalized distribution
}
```

The Graph structure maintains:

- Expression storage (`expressions: FxHashMap<ExprId, Expr>`)
- Input tracking (`inputs: FxHashMap<ExprId, Vec<ExprId>>`)
- Dependency graphs (forward and backward)
- Computation patterns for gradient seeding

## Benefits

1. **Unified differentiation**: One autodiff implementation handles all operations. No special cases for statistical nodes.

2. **Statistical optimizations**: The graph structure exposes patterns:
   - Conjugate collapse: Beta-Binomial becomes single operation
   - Marginalization: Discrete variables integrate analytically
   - Sufficient statistics: IID observations compress to summaries

3. **Type safety**: Exhaustive pattern matching on `Expr` ensures all operations are handled.

4. **Compilation efficiency**: Separation of expressions and inputs improves cache locality. The JIT compiler sees the full program structure.

## Downsides

1. **Fixed operation set**: Adding distributions requires modifying the `Expr` enum. Dynamic distributions need encoding tricks.

2. **Scalar limitation**: Current design handles scalar values only. Matrix operations require decomposition.

3. **Memory overhead**: Storing full graph before compilation uses more memory than streaming approaches.

4. **Pattern complexity**: Statistical optimizations require pattern matching on graph structure. Complex patterns are hard to specify.

## Example

A hierarchical model compiles to:

```
// Parameters
e0 = Parameter(0)           // μ_prior
e1 = Parameter(1)           // log(σ_prior)

// Transform
e2 = Exp(e1)                // σ_prior > 0

// Hyperprior
e3 = NormalLogPdf(e0, 0, 1) // log P(μ_prior)
e4 = NormalLogPdf(e2, 0, 1) // log P(σ_prior)

// Data likelihood
e5 = NormalLogPdf(x₁, e0, e2) // log P(x₁|μ,σ)
e6 = NormalLogPdf(x₂, e0, e2) // log P(x₂|μ,σ)

// Pattern
LogProbAccumulation([e3, e4, e5, e6])
```

The optimizer might:

1. Compress x₁, x₂ to sufficient statistics (mean, variance)
2. Identify conjugate structure if priors match
3. Constant-fold any fixed parameters
4. Eliminate dead code

The JIT compiler then generates code for log P(θ|data) and ∇log P(θ).

## Mathematical Properties

SEGs preserve:

- **Density correctness**: Transformations maintain log P(θ, data)
- **Gradient correctness**: ∇log P flows through all operations
- **Jacobian adjustments**: Parameter constraints include log|J| terms

SEGs enable:

- **Rao-Blackwellization**: Marginalize when possible
- **Conjugate updates**: Recognize and exploit conjugacy
- **Variance reduction**: Use sufficient statistics

## References

- Schulman et al. (2015). "Gradient Estimation Using Stochastic Computation Graphs"
- Wingate et al. (2011). "Lightweight Implementations of Probabilistic Programming Languages"
- Hoffman & Gelman (2014). "The No-U-Turn Sampler"
