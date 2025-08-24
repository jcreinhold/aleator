# Distribution Operations Simplification Plan for Aleator Autodiff

## Overview

This document outlines the simplification of distribution operations in the aleator-autodiff crate. The current implementation unnecessarily distinguishes between "observation" and "sample" operations, creating duplicate code paths and complexity. This plan removes that distinction, reducing the codebase by approximately 50% while maintaining full functionality.

## Current Architecture Issues

### 1. Duplicate OpType Variants

The `OpType` enum in `infrastructure/ir/types.rs` contains separate variants for observations and samples:

```rust
// Current: 2 variants per distribution
NormalObservationLogPdf { observed: f64 },  // Stores constant inline
NormalSampleLogPdf,                          // Gets value from input node
// Repeated for ~30 distributions = ~60 OpType variants
```

### 2. Redundant IRDistribution Methods

The `IRDistribution` trait has four methods that essentially compute the same mathematical operation:

```rust
trait IRDistribution {
    fn emit_observation_log_prob(...) -> Value;  // Log-pdf for observed data
    fn emit_sample_log_prob(...) -> Value;       // Log-pdf for samples
    fn emit_observation_grad(...);               // Gradients w.r.t. parameters
    fn emit_sample_grad(...);                    // Gradients w.r.t. sample and parameters
}
```

### 3. Inconsistent Partial Derivative Methods

Distributions have various partial derivative methods with inconsistent signatures:

- Some have `observation_partials(observed: f64, ...)`
- Some have `sample_partials(sample: Value, ...)`
- Some have both, some have neither
- Forward and reverse mode cannot effectively share implementations

## Proposed Architecture

### Core Design Principle

A log probability density function is a single mathematical operation. Whether the input comes from observed data or sampling is irrelevant to the computation itself - only to which gradients are needed.

### 1. Simplified OpType Enum

```rust
enum OpType {
    // Continuous distributions - single variant each
    NormalLogPdf,        // inputs: [x, mean, std]
    GammaLogPdf,         // inputs: [x, shape, rate]
    BetaLogPdf,          // inputs: [x, alpha, beta]
    ExponentialLogPdf,   // inputs: [x, rate]
    UniformLogPdf,       // inputs: [x, low, high]
    LaplaceLogPdf,       // inputs: [x, location, scale]
    CauchyLogPdf,        // inputs: [x, location, scale]
    StudentTLogPdf,      // inputs: [x, nu, location, scale]
    LogisticLogPdf,      // inputs: [x, location, scale]
    LognormalLogPdf,     // inputs: [x, mu, sigma]
    WeibullLogPdf,       // inputs: [x, shape, scale]
    ChiSquareLogPdf,     // inputs: [x, df]
    FDistributionLogPdf, // inputs: [x, df1, df2]
    HalfCauchyLogPdf,    // inputs: [x, scale]
    InverseGammaLogPdf,  // inputs: [x, shape, scale]

    // Discrete distributions - single variant each
    BernoulliLogPmf,     // inputs: [x, p]
    BinomialLogPmf,      // inputs: [x, n, p]
    CategoricalLogPmf,   // inputs: [x, probs...]
    DiscreteUniformLogPmf, // inputs: [x, low, high]
    GeometricLogPmf,     // inputs: [x, p]
    NegativeBinomialLogPmf, // inputs: [x, r, p]
    PoissonLogPmf,       // inputs: [x, lambda]
    MultinomialLogPmf,   // inputs: [x..., n, probs...]
}
```

### 2. Streamlined IRDistribution Trait

```rust
/// Distribution operations for JIT compilation
trait IRDistribution {
    /// Compute log probability
    fn emit_log_prob(
        builder: &mut FunctionBuilder,
        x: Value,           // Random variable
        params: &[Value],   // Distribution parameters
    ) -> Value;

    /// Compute all partial derivatives
    fn compute_partials(
        builder: &mut FunctionBuilder,
        x: Value,
        params: &[Value],
    ) -> DistributionPartials;

    /// Accumulate gradients for inputs that need them
    fn emit_grad(
        builder: &mut FunctionBuilder,
        grad: Value,
        x: Value,
        x_id: Option<NodeId>,      // Some(id) if x needs gradient
        params: &[Value],
        param_ids: &[NodeId],      // IDs of parameters needing gradients
        node_grads: &mut FxHashMap<NodeId, Value>,
    );
}

/// Container for partial derivatives
struct DistributionPartials {
    /// ∂log_p/∂x
    pub dx: Value,
    /// [∂log_p/∂param1, ∂log_p/∂param2, ...]
    pub dparams: Vec<Value>,
}
```

### 3. Graph Building Approach

When building the computation graph:

**For observations** (known values):

```rust
// Create constant node for the observed value
let x_node = builder.add_constant(observed_value);
// Create log-pdf operation with x as input
let op = OpType::NormalLogPdf;
builder.add_operation(op, vec![x_node, mean_node, std_node]);
```

**For samples** (latent variables):

```rust
// Create parameter node for the sample
let x_node = builder.add_parameter(index, constraint);
// Create identical log-pdf operation
let op = OpType::NormalLogPdf;
builder.add_operation(op, vec![x_node, mean_node, std_node]);
```

## Implementation Plan

### Phase 1: Core Infrastructure Updates

#### 1.1 Update OpType Enum

**File**: `crates/aleator-autodiff/src/infrastructure/ir/types.rs`

Actions:

1. Remove all `*ObservationLogPdf` and `*SampleLogPdf` variants
2. Add single `*LogPdf` or `*LogPmf` variant per distribution
3. Update `input_arity()` method to reflect new signatures
4. Remove `observed` field storage from variants

#### 1.2 Update Signature Hashing

**File**: `crates/aleator-autodiff/src/infrastructure/signature/mod.rs`

Actions:

1. Remove duplicate hashing for observation/sample variants
2. Create single hash per distribution type
3. Update pattern matching for new OpType variants

#### 1.3 Define DistributionPartials Type

**File**: `crates/aleator-autodiff/src/jit/ir_compiler/distributions/mod.rs`

Add:

```rust
/// Container for all partial derivatives of a distribution's log-pdf
pub struct DistributionPartials {
    /// Partial derivative with respect to the random variable
    pub dx: Value,
    /// Partial derivatives with respect to distribution parameters
    pub dparams: Vec<Value>,
}
```

### Phase 2: IRDistribution Trait Refactoring

#### 2.1 Update Trait Definition

**File**: `crates/aleator-autodiff/src/jit/ir_compiler/distributions/mod.rs`

Actions:

1. Remove `emit_observation_log_prob`, `emit_sample_log_prob`, `emit_observation_grad`, `emit_sample_grad`
2. Add `emit_log_prob`, `compute_partials`, `emit_grad` methods
3. Update documentation to reflect new approach

### Phase 3: Distribution Implementations

#### 3.1 Distribution Implementation Template

Each distribution should follow this pattern:

```rust
pub struct Normal;

impl Normal {
    /// Compute log probability density
    pub fn log_pdf(
        builder: &mut FunctionBuilder,
        x: Value,
        mean: Value,
        std: Value,
    ) -> Value {
        // Implementation
    }

    /// Compute all partial derivatives
    pub fn partials(
        builder: &mut FunctionBuilder,
        x: Value,
        mean: Value,
        std: Value,
    ) -> (Value, Value, Value) {
        // Returns (∂log_p/∂x, ∂log_p/∂mean, ∂log_p/∂std)
    }
}

impl IRDistribution for Normal {
    fn emit_log_prob(
        builder: &mut FunctionBuilder,
        x: Value,
        params: &[Value],
    ) -> Value {
        debug_assert_eq!(params.len(), 2, "Normal requires [mean, std]");
        Self::log_pdf(builder, x, params[0], params[1])
    }

    fn compute_partials(
        builder: &mut FunctionBuilder,
        x: Value,
        params: &[Value],
    ) -> DistributionPartials {
        debug_assert_eq!(params.len(), 2, "Normal requires [mean, std]");
        let (dx, d_mean, d_std) = Self::partials(builder, x, params[0], params[1]);
        DistributionPartials {
            dx,
            dparams: vec![d_mean, d_std],
        }
    }

    fn emit_grad(
        builder: &mut FunctionBuilder,
        grad: Value,
        x: Value,
        x_id: Option<NodeId>,
        params: &[Value],
        param_ids: &[NodeId],
        node_grads: &mut FxHashMap<NodeId, Value>,
    ) {
        let partials = self.compute_partials(builder, x, params);

        // Accumulate gradient for x if needed
        if let Some(id) = x_id {
            let scaled = emit_chain_rule_product(builder, grad, partials.dx);
            accumulate_gradient(node_grads, id, scaled, builder);
        }

        // Accumulate gradients for parameters
        for (i, &param_id) in param_ids.iter().enumerate() {
            let scaled = emit_chain_rule_product(builder, grad, partials.dparams[i]);
            accumulate_gradient(node_grads, param_id, scaled, builder);
        }
    }
}
```

#### 3.2 Implementation Order

**Group 1 - Distributions with existing partials** (refactor to new pattern):

1. Normal (`continuous/normal.rs`)
2. Beta (`continuous/beta.rs`)
3. Exponential (`continuous/exponential.rs`)
4. Uniform (`continuous/uniform.rs`)
5. Gamma (`continuous/gamma.rs`)
6. Lognormal (`continuous/lognormal.rs`)
7. Laplace (`continuous/laplace.rs`)
8. Cauchy (`continuous/cauchy.rs`)
9. StudentT (`continuous/student_t.rs`)
10. Logistic (`continuous/logistic.rs`)
11. Bernoulli (`discrete/bernoulli.rs`)
12. Binomial (`discrete/binomial.rs`)
13. Categorical (`discrete/categorical.rs`)
14. DiscreteUniform (`discrete/discrete_uniform.rs`)
15. Geometric (`discrete/geometric.rs`)
16. NegativeBinomial (`discrete/negative_binomial.rs`)

**Group 2 - Distributions needing partials** (implement from scratch):

1. ChiSquare (`continuous/chi_square.rs`)
2. FDistribution (`continuous/f_distribution.rs`)
3. HalfCauchy (`continuous/half_cauchy.rs`)
4. InverseGamma (`continuous/inverse_gamma.rs`)
5. Weibull (`continuous/weibull.rs`)
6. Poisson (`discrete/poisson.rs`)
7. Multinomial (`discrete/multinomial.rs`)

### Phase 4: Compiler Updates

#### 4.1 Forward Mode Updates

**File**: `crates/aleator-autodiff/src/jit/ir_compiler/forward_mode.rs`

Actions:

1. Remove pattern matching for observation/sample variants
2. Update to use new OpType variants
3. Call `compute_partials` for gradient computation
4. Simplify distribution handling logic

#### 4.2 Reverse Mode Forward Pass

**File**: `crates/aleator-autodiff/src/jit/ir_compiler/reverse_mode/forward_pass.rs`

Actions:

1. Update pattern matching for new OpType variants
2. Remove observation/sample distinction
3. Use `emit_log_prob` for all distribution operations

#### 4.3 Reverse Mode Backward Pass

**File**: `crates/aleator-autodiff/src/jit/ir_compiler/reverse_mode/backward_pass.rs`

Actions:

1. Update pattern matching for new OpType variants
2. Use `emit_grad` with appropriate node IDs
3. Remove duplicate gradient logic

### Phase 5: API Layer Updates

#### 5.1 Context Graph Building

**File**: `crates/aleator-autodiff/src/api/context.rs`

Update `observe_with_builder`:

```rust
fn observe_with_builder<D>(
    builder: &mut GraphBuilder,
    distribution: &D,
    observed_value: f64,
) -> Result<(), ContextError>
where
    D: ValueDistribution,
{
    // Create constant node for observed value
    let x = builder.add_constant(observed_value);

    // Get parameter nodes
    let param_nodes = extract_param_nodes(distribution, builder)?;

    // Create log-pdf operation
    let op = distribution_optype(distribution.type_name());
    let mut inputs = vec![x];
    inputs.extend(param_nodes);

    builder.add_operation(op, inputs);
    Ok(())
}
```

Update `sample_with_builder`:

```rust
fn sample_with_builder<D>(
    param_counter: &mut usize,
    param_nodes: &mut FxHashMap<usize, NodeId>,
    builder: &mut GraphBuilder,
    distribution: &D,
) -> Result<TrackedValue, ContextError>
where
    D: ValueDistribution,
{
    // Create parameter node for sample
    let x = builder.add_parameter(*param_counter, Constraint::Unconstrained);
    param_nodes.insert(*param_counter, x);
    *param_counter += 1;

    // Get distribution parameter nodes
    let dist_param_nodes = extract_param_nodes(distribution, builder)?;

    // Create log-pdf operation (same as observe)
    let op = distribution_optype(distribution.type_name());
    let mut inputs = vec![x];
    inputs.extend(dist_param_nodes);

    builder.add_operation(op, inputs);
    Ok(TrackedValue::node(x))
}
```

Add helper function:

```rust
fn distribution_optype(name: &str) -> OpType {
    match name {
        "Normal" => OpType::NormalLogPdf,
        "Gamma" => OpType::GammaLogPdf,
        "Beta" => OpType::BetaLogPdf,
        "Exponential" => OpType::ExponentialLogPdf,
        "Uniform" => OpType::UniformLogPdf,
        "Laplace" => OpType::LaplaceLogPdf,
        "Cauchy" => OpType::CauchyLogPdf,
        "StudentT" => OpType::StudentTLogPdf,
        "Logistic" => OpType::LogisticLogPdf,
        "Lognormal" => OpType::LognormalLogPdf,
        "Bernoulli" => OpType::BernoulliLogPmf,
        "Binomial" => OpType::BinomialLogPmf,
        "Categorical" => OpType::CategoricalLogPmf,
        "DiscreteUniform" => OpType::DiscreteUniformLogPmf,
        "Geometric" => OpType::GeometricLogPmf,
        "NegativeBinomial" => OpType::NegativeBinomialLogPmf,
        "Poisson" => OpType::PoissonLogPmf,
        _ => panic!("Unknown distribution type: {}", name),
    }
}
```

### Phase 6: Testing and Validation

#### 6.1 Test Updates

1. Update existing tests to use new OpType variants
2. Verify gradient correctness is maintained
3. Add tests ensuring observations and samples produce identical log-pdf computations
4. Test hierarchical models where samples flow between distributions

#### 6.2 Benchmark Validation

1. Benchmark before and after each distribution change
2. Verify no performance regression
3. Expected: Same or better performance due to reduced branching

## Success Metrics

### Code Metrics

- **OpType variants**: Reduced from ~60 to ~30
- **IRDistribution methods**: Reduced from 4 to 3
- **Lines of code**: Expected 30-40% reduction in distribution implementations
- **Duplication**: Zero duplicate gradient computations

### Quality Metrics

- **Test coverage**: Maintain 100% coverage
- **Performance**: No regression in benchmark times
- **Correctness**: All gradient tests pass
- **Simplicity**: Single implementation per mathematical operation

## Implementation Schedule

**Week 1**:

- Days 1-2: Infrastructure updates (OpType, signatures, trait)
- Days 3-5: Refactor Group 1 distributions (with existing partials)

**Week 2**:

- Days 1-3: Implement Group 2 distributions (missing partials)
- Days 4-5: Update compiler passes (forward/reverse mode)

**Week 3**:

- Days 1-2: API layer updates
- Days 3-4: Testing and validation
- Day 5: Documentation and cleanup

## Risk Assessment

### Technical Risks

1. **Gradient correctness**: Mitigated by extensive gradient checking tests
2. **Performance impact**: Mitigated by benchmarking each change
3. **Integration issues**: Mitigated by incremental implementation

### Process Risks

1. **Scope creep**: Strictly follow the plan, defer enhancements
2. **Testing gaps**: Run full test suite after each distribution
3. **Documentation lag**: Update docs with code changes

## Conclusion

This simplification eliminates unnecessary complexity by recognizing that log probability computation is a single mathematical operation. The distinction between observations and samples is purely about which gradients to compute, not how to compute the log probability itself. This approach reduces code by ~50%, improves maintainability, and simplifies future extensions.
