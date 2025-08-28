# Probabilistic Programming Autodiff: Design Rationale and Mathematical Foundation

## Executive Summary

This document explains why probabilistic programming languages (PPLs) require a fundamentally different approach to automatic differentiation compared to general-purpose autodiff systems. The key insight is that PPLs must compute gradients of **joint probability densities** rather than arbitrary mathematical functions, necessitating the accumulation of log probability density function (log PDF) terms at each `sample` statement.

## The Problem: PPL vs. General-Purpose Autodiff

### General-Purpose Autodiff

Traditional autodiff systems compute gradients of mathematical functions:

```rust
// Function: f(x, y) = x + y
// Gradient: ∇f = [∂f/∂x, ∂f/∂y] = [1, 1]
```

### Probabilistic Programming Requirement

PPLs must compute gradients of **joint probability densities** for Bayesian inference:

```rust
// Joint probability: p(x, y | data) ∝ p(x) × p(y|x) × p(data|y)
// Required: ∇log p(x, y | data) = [∂log p/∂x, ∂log p/∂y]
```

**Key Distinction**: Every `sample` and `observe` statement contributes a log PDF term to the total probability that MCMC samplers like NUTS require.

## Mathematical Foundation

### Bayesian Inference Requirements

In Bayesian inference, we want to sample from the posterior distribution:

```
p(θ | data) ∝ p(data | θ) × p(θ)
```

Where:

- `θ` are the model parameters
- `p(θ)` is the prior distribution
- `p(data | θ)` is the likelihood
- `p(θ | data)` is the posterior we want to sample from

### Joint Probability Construction

A probabilistic program constructs this joint probability through a sequence of statements:

```rust
impl Program<GradientContext> for BayesianModel {
    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Prior: contributes log p(θ₁)
        let theta1 = ctx.sample("theta1", &normal(0.0, 1.0))?;

        // Conditional prior: contributes log p(θ₂ | θ₁)
        let theta2 = ctx.sample("theta2", &normal(theta1, 1.0))?;

        // Likelihood: contributes log p(data | θ₂)
        ctx.observe("data", &normal(theta2, 1.0), observed_value)?;

        Ok(theta2)
    }
}
```

**Total log probability**:

```
log p(θ₁, θ₂ | data) = log p(θ₁) + log p(θ₂ | θ₁) + log p(data | θ₂) + constant
```

### Gradient Requirements for NUTS

The No-U-Turn Sampler (NUTS) requires both the log probability and its gradients:

```rust
pub trait LogProbabilityModel {
    fn evaluate(&self, position: &ParameterVector) -> Result<ModelEvaluation, NutsError> {
        // Must return:
        // - log_prob: total accumulated log probability
        // - gradient: ∇log_prob w.r.t. all parameters
    }
}
```

NUTS uses these gradients to:

1. **Navigate the posterior landscape** via Hamiltonian dynamics
2. **Detect U-turns** in the trajectory
3. **Accept/reject proposals** using the Metropolis criterion

### Why Each Sample Statement Must Contribute

Consider a hierarchical model:

```rust
let mu = ctx.sample("mu", &normal(0.0, 10.0))?;      // Parameter 0
let x1 = ctx.sample("x1", &normal(mu, 1.0))?;        // Parameter 1
let x2 = ctx.sample("x2", &normal(mu, 1.0))?;        // Parameter 2
ctx.observe("y1", &normal(x1, 0.5), 2.1)?;          // Observation
ctx.observe("y2", &normal(x2, 0.5), 1.9)?;          // Observation
```

**Mathematical breakdown**:

```
log p(μ, x₁, x₂ | y₁, y₂) = log p(μ) + log p(x₁|μ) + log p(x₂|μ) + log p(y₁|x₁) + log p(y₂|x₂)

∂/∂μ log p = ∂/∂μ log p(μ) + ∂/∂μ log p(x₁|μ) + ∂/∂μ log p(x₂|μ)
           = -μ/100 + (x₁-μ) + (x₂-μ)           [Normal distribution derivatives]

∂/∂x₁ log p = ∂/∂x₁ log p(x₁|μ) + ∂/∂x₁ log p(y₁|x₁)
            = -(x₁-μ) + (y₁-x₁)/0.25             [Chain rule through dependencies]

∂/∂x₂ log p = ∂/∂x₂ log p(x₂|μ) + ∂/∂x₂ log p(y₂|x₂)
            = -(x₂-μ) + (y₂-x₂)/0.25
```

**Critical insight**: The gradient of `μ` depends on terms from **multiple** sample statements (`x₁` and `x₂`). Only by accumulating all log PDF terms can we compute the correct gradient.

### Constraint Handling and Transformations

Many parameters have constraints (e.g., `σ > 0`). The autodiff system handles this by:

1. **Transform to unconstrained space**: `σ̃ = log(σ)`
2. **Add Jacobian adjustment**: `log p(σ̃) = log p(σ) + log|dσ/dσ̃| = log p(exp(σ̃)) + σ̃`
3. **Compute gradients in unconstrained space**

This requires accumulating **all** probability terms including Jacobian adjustments.

## Implementation Architecture

### Why Accumulation at Sample Points

The aleator-autodiff system accumulates log PDF terms during program execution because:

1. **Execution traces the dependency structure**: Each `sample` creates a node in the computation graph
2. **Gradients flow through dependencies**: Changes in early parameters affect later distributions
3. **Constraints are applied locally**: Each parameter's constraint transformation is handled at its sample point
4. **Efficiency**: Single backward pass computes all gradients simultaneously

### Computation Graph Structure

```
Program: let x ~ N(0,1); let y ~ N(x,1); observe y = 2.0

Graph nodes:
- param[0] → exp → x (if x has Positive constraint)
- x → N(x,1) → logpdf₁ → accumulator
- param[1] → sigmoid → y (if y has UnitInterval constraint)
- y → N(2,1) → logpdf₂ → accumulator
- accumulator → total_logprob

Gradient computation:
∇total_logprob = ∇logpdf₁ + ∇logpdf₂ (automatic via reverse-mode)
```

### Alternative Approaches and Why They Fail

**❌ End-to-end function autodiff**:

```rust
// This would compute ∇f where f is the return value
let result = program.run(&mut ctx)?;  // Returns some TrackedValue
// But NUTS needs ∇(log p(θ|data)), not ∇f(θ)
```

**Problem**: Misses prior terms, likelihood terms, and constraint adjustments.

**❌ Manual gradient composition**:

```rust
let prior_grad = compute_prior_gradient(&params);
let likelihood_grad = compute_likelihood_gradient(&params, &data);
let total_grad = prior_grad + likelihood_grad;  // Vector addition
```

**Problem**: Requires manual chain rule application, doesn't handle arbitrary program structure.

**✅ Accumulation during execution** (current approach):

- Automatically captures all probability terms
- Handles arbitrary program structure via computation graph
- Applies chain rule correctly through autodiff
- Integrates constraint transformations seamlessly

## Batch Operations and Scalability

### The Problem: Stack Overflow with Large Models

Probabilistic models with many parameters (1000+) can create deep expression trees:

```rust
// 1000 parameters summed creates a tree of depth 999
let sum = p₁ + p₂ + p₃ + ... + p₁₀₀₀;
// Represented as: (((...((p₁ + p₂) + p₃) + ...) + p₉₉₉) + p₁₀₀₀)
```

This causes:

1. **Stack overflow** during graph traversal (recursive algorithms hit stack limits)
2. **Poor cache locality** (deep trees spread across memory)
3. **Inefficient code generation** (many individual add instructions)

### The Solution: Batch Operations

The autodiff system automatically detects and optimizes these patterns:

#### Tree Balancing

Transform deep chains into balanced trees:

```
Before: ((((a + b) + c) + d) + e)  // Depth: 4
After:  ((a + b) + (c + (d + e)))   // Depth: 3 (balanced)
```

#### Batch Operations

When all operands are simple values (constants/parameters), use variadic operations:

```rust
// Instead of binary tree:
Add(Add(Add(p₁, p₂), p₃), p₄)

// Use batch operation:
Sum([p₁, p₂, p₃, p₄])
```

Benefits:

- **O(1) depth** instead of O(n)
- **50% memory reduction** (no intermediate nodes)
- **SIMD-friendly** code generation
- **Cache-efficient** traversal

### Gradient Computation for Batch Operations

#### Sum Operation

```
f(x₁, ..., xₙ) = Σxᵢ
∂f/∂xᵢ = 1 for all i
```

#### Product Operation

```
f(x₁, ..., xₙ) = Πxᵢ
∂f/∂xᵢ = Πⱼ≠ᵢ xⱼ = f / xᵢ
```

The JIT compiler generates efficient code for these batch gradients, avoiding redundant computation.

## NUTS Integration Example

Here's how the autodiff system integrates with NUTS:

```rust
// 1. User defines probabilistic model
#[derive(Clone)]
struct RegressionModel { x: Vec<f64>, y: Vec<f64> }

impl Program<GradientContext> for RegressionModel {
    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        let intercept = ctx.sample("intercept", &normal(0.0, 10.0))?;  // log p(β₀)
        let slope = ctx.sample("slope", &normal(0.0, 10.0))?;          // log p(β₁)
        let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;            // log p(σ)

        for (i, (&x_i, &y_i)) in self.x.iter().zip(&self.y).enumerate() {
            let mu = intercept + slope * x_i;
            ctx.observe(format!("y_{}", i), &normal(mu, sigma), y_i)?; // log p(yᵢ|β₀,β₁,σ)
        }
        Ok(intercept) // Return value doesn't matter for NUTS
    }
}

// 2. Create NUTS adapter
let model = RegressionModel { x: data_x, y: data_y };
let adapter = NUTSAutodiffAdapter::new(model, 3)?;  // 3 parameters

// 3. NUTS calls adapter.evaluate() which:
//    - Runs the program with given parameter values
//    - Returns accumulated log probability and gradients
//    - NUTS uses these for Hamiltonian dynamics

let results = sampler.sample(1000, 2000, &adapter)?;
```

## Conclusion

The accumulation of log PDF terms at sample points is not just an implementation detail—it's the **mathematically correct approach** for probabilistic programming. This design:

1. **Correctly implements Bayesian inference** by constructing joint probability densities
2. **Provides NUTS with the gradients it needs** for efficient posterior sampling
3. **Handles constraints and transformations** automatically through the computation graph
4. **Scales to complex hierarchical models** with arbitrary dependency structures

Any alternative approach would either:

- Compute incorrect gradients (missing probability terms)
- Require manual gradient composition (breaking the automation)
- Fail to handle constraints properly (breaking mathematical correctness)

The current aleator-autodiff design is the principled solution that enables efficient, correct Bayesian inference through gradient-based MCMC methods like NUTS.
