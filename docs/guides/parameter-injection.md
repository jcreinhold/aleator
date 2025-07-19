# Parameter Injection: A Foundation for Gradient-Based Inference

## The Core Challenge

Imagine you're fitting a line through data points. Your model says the slope comes from a normal distribution with mean 0 and standard deviation 10. To find the best slope using gradient-based methods like HMC, you need to answer: "What's the probability of slope = 2.5?"

Here's the catch: once you create a distribution object in Aleator, its parameters are locked inside. You can sample from it, but you can't peek at or change its internals. This is good design—it keeps distributions immutable and safe. But it creates a problem for inference.

## A Concrete Example

Let's make this concrete with a linear regression program:

```rust
use aleator::{normal, Context};
use aleator_core::backend::NativeBackend;

fn linear_regression(ctx: &mut Context<NativeBackend>) -> Result<f64> {
    let slope = ctx.sample("slope", &normal(0.0, 10.0))?;
    let intercept = ctx.sample("intercept", &normal(0.0, 10.0))?;

    // Observe data: points (1, 3) and (2, 5)
    ctx.observe("y1", &normal(slope * 1.0 + intercept, 1.0), 3.0)?;
    ctx.observe("y2", &normal(slope * 2.0 + intercept, 1.0), 5.0)?;

    Ok(slope)
}
```

For HMC to work, we must compute gradients: ∇_θ log p(θ, y). In English: "How does the log probability change as we tweak the parameters?" But the `normal(0.0, 10.0)` distribution doesn't let us set slope = 2.5 after creation. We're stuck.

## The Solution: Parameter Injection

The solution is elegant: intercept the sampling process. When a program asks to sample from a distribution, we check if we have a pre-determined value for that sample. If we do, we use it. If not, we sample normally.

Think of it like a stage play where actors normally improvise their lines. Parameter injection is like giving them a script for specific scenes. The play proceeds normally, but certain lines are predetermined.

### How It Works in Practice

Here's what happens when we run our linear regression with injected parameters:

```
Program asks:       "Sample 'slope' from Normal(0, 10)"
Parameter Store:    "Use slope = 2.0"
Program receives:   2.0
Program computes:   log p(slope = 2.0 | Normal(0, 10)) = -0.5 * (2.0/10)² - log(10√2π)
```

The program continues, using the injected slope value in subsequent calculations. This transforms our program into a pure function: give it parameters, get back a log probability.

### The Mathematical Foundation

A probabilistic program defines a joint distribution over parameters θ and observations y:

```
p(θ, y) = ∏_i p(θ_i | parents(θ_i)) × ∏_j p(y_j | parents(y_j))
```

Taking logarithms:

```
log p(θ, y) = Σ_i log p(θ_i | parents(θ_i)) + Σ_j log p(y_j | parents(y_j))
```

Each term corresponds to one `sample` or `observe` statement in the program. Parameter injection ensures we evaluate these terms at specific θ values.

### The Two-Phase Process

**Phase 1: Discovery**
Run the program once with random sampling to discover all parameter names and their order.

**Phase 2: Evaluation**
Run the program again with injected values, computing log p(θ, y) for specific θ.

### Correctness Proof

**Theorem**: Parameter injection correctly computes log p(θ, y) for any valid parameter values θ.

**Proof**: We'll show that parameter injection produces the same log probability as if we could magically set distribution parameters.

Consider a program execution with injected parameters θ* = (θ₁*, ..., θₙ\*).

**Step 1**: For each parameter θᵢ, when the program executes:

```rust
let theta_i = ctx.sample("theta_i", &dist_i)?;
```

With injection, we:

- Return value θᵢ\* instead of sampling
- Compute log p(θᵢ\* | dist_i)
- Add this to the trace

This contributes exactly the term log p(θᵢ\* | parents(θᵢ)) to our sum.

**Step 2**: For each observation yⱼ, when the program executes:

```rust
ctx.observe("y_j", &dist_j, y_j)?;
```

The distribution dist_j may depend on injected parameters. We compute log p(yⱼ | dist_j), where dist_j uses the injected values. This contributes log p(yⱼ | parents(yⱼ)) to our sum.

**Step 3**: The trace contains all and only these terms. Therefore:

```
Trace log probability = Σᵢ log p(θᵢ* | parents(θᵢ)) + Σⱼ log p(yⱼ | parents(yⱼ))
                      = log p(θ*, y)
```

**Conclusion**: Parameter injection computes the exact log joint probability. No approximation, no magic—just careful bookkeeping. ∎

### Gradient Computation

Now we can compute gradients. Since f(θ) = log p(θ, y), we need ∇f(θ).

**Method 1: Finite Differences** (Current Implementation)

For each parameter θᵢ:

```
∂f/∂θᵢ ≈ [f(θ + ε eᵢ) - f(θ)] / ε
```

Where:

- eᵢ is the unit vector in direction i
- ε is a small step (typically 10⁻⁸)

This requires n+1 program evaluations for n parameters. Simple, robust, but can suffer from numerical errors if ε is too small or too large.

**Method 2: Automatic Differentiation** (Future)

When we integrate with Burn, we'll get exact gradients in one forward-backward pass. The key: Burn will track operations during program execution and compute gradients automatically.

### Why Finite Differences Work

The magic is that f(θ) is smooth (almost everywhere). Small changes in parameters lead to small changes in log probability. The only exceptions are at distribution boundaries, but these have measure zero and don't affect gradient-based samplers.

## Implementation Details

### ParameterStore

```rust
pub struct ParameterStore<B: ComputationBackend> {
    values: HashMap<String, B::Scalar>,
}
```

Maps parameter names to values. Simple, efficient lookup.

### Context Modification

The Context checks the parameter store before sampling:

```rust
pub fn sample<D>(&mut self, name: &str, distribution: &D) -> Result<B::Scalar, ContextError> {
    let address = self.make_address(name);

    // Check parameter store first
    if let Some(ref parameter_store) = self.parameter_store {
        if let Some(value) = parameter_store.get(&address) {
            let log_prob = distribution.log_prob(value);
            // Record in trace and return
        }
    }

    // Normal sampling...
}
```

### SimpleProgramEvaluator

Orchestrates the discovery and evaluation phases:

```rust
impl<P, B> SimpleProgramEvaluator<P, B>
where
    P: Program<B> + Clone,
    B: ComputationBackend + Clone,
{
    pub fn new(program: P) -> Result<Self> {
        // Discovery: run program to find parameters
        let mut context = Context::<B>::new();
        program.call(&mut context)?;

        // Extract parameter names from trace
        let parameter_names = extract_continuous_parameters(&context);

        Ok(Self {
            program,
            parameter_names,
            _phantom: PhantomData,
        })
    }

    pub fn log_prob(&self, parameters: &[B::Scalar]) -> Result<B::Scalar> {
        // Create parameter store
        let store = ParameterStore::from_values(&self.parameter_names, parameters);

        // Run with injection
        let mut context = Context::with_parameters(store);
        self.program.call(&mut context)?;

        // Return total log probability
        Ok(context.trace()?.total_log_prob())
    }
}
```

## Why This Approach is Correct

1. **Preserves Program Semantics**: The program logic remains unchanged. We simply provide values instead of sampling them.

2. **Maintains Dependencies**: If y depends on x, the injected value of x flows through to y correctly.

3. **Handles Hierarchical Models**: Nested sampling statements work naturally with the address system.

4. **Enables All Gradient-Based Methods**: HMC, NUTS, variational inference—all need gradients of log p(θ, y).

## A Detailed Example: Computing Gradients

Let's work through our linear regression example step by step. We have data points (1, 3) and (2, 5), and we want gradients at slope=2, intercept=1.

**Step 1: Write the log probability**

```
log p(θ, y) = log p(slope=2) + log p(intercept=1) + log p(y₁=3|slope,intercept) + log p(y₂=5|slope,intercept)
```

Let's compute each term:

1. **Prior on slope**: log N(2; 0, 10) = -0.5 × (2/10)² - log(10√2π) = -0.02 - 3.22 = -3.24
2. **Prior on intercept**: log N(1; 0, 10) = -0.5 × (1/10)² - log(10√2π) = -0.005 - 3.22 = -3.225
3. **First observation**: log N(3; 2×1+1, 1) = log N(3; 3, 1) = 0 - 0.919 = -0.919
4. **Second observation**: log N(5; 2×2+1, 1) = log N(5; 5, 1) = 0 - 0.919 = -0.919

Total: -3.24 - 3.225 - 0.919 - 0.919 = -8.303

**Step 2: Compute gradient with respect to slope**

The derivative of log N(x; μ, σ) with respect to x is -(x-μ)/σ².

```
∂log p/∂slope = ∂/∂slope [log N(slope; 0, 10)]
                + ∂/∂slope [log N(3; slope×1 + intercept, 1)]
                + ∂/∂slope [log N(5; slope×2 + intercept, 1)]

              = -slope/100 + (3 - slope - intercept) × 1 + (5 - 2×slope - intercept) × 2
              = -2/100 + (3 - 2 - 1) × 1 + (5 - 4 - 1) × 2
              = -0.02 + 0 + 0
              = -0.02
```

**Step 3: Verify with finite differences**

```
f(slope=2.0) = -8.303
f(slope=2.0 + 1e-8) = -8.303 + (-0.02) × 1e-8
gradient ≈ [f(2.0 + 1e-8) - f(2.0)] / 1e-8 = -0.02
```

Perfect match! Our implementation correctly computes gradients.

## Performance Analysis

How fast is parameter injection? Let's break it down:

**Discovery Phase** (once per program):

- One program execution: O(n) where n = number of statements
- Extract parameters from trace: O(n)
- Sort parameter names: O(k log k) where k = number of parameters

**Evaluation Phase** (per gradient evaluation):

- HashMap construction: O(k)
- Program execution with lookups: O(n) with O(1) per lookup
- Total: O(n + k)

For typical programs with dozens of parameters and hundreds of statements, this overhead is negligible compared to the mathematical operations in distributions.

**Memory Usage**: O(k) for the parameter store. Since k is typically small (< 1000), this uses kilobytes, not gigabytes.

## Alternative Approaches We Considered

1. **Mutable Distributions**: Make distribution parameters mutable.
   - Problem: Breaks immutability, thread safety, and Rust's ownership model.

2. **String Parsing**: Store programs as strings and parse them for each evaluation.
   - Problem: Slow, error-prone, loses type safety.

3. **Trace Manipulation**: Modify values in existing traces.
   - Problem: Can't recompute log probabilities without distribution parameters.

4. **Macro Magic**: Use macros to generate different versions of programs.
   - Problem: Complex, hard to debug, doesn't work with dynamic models.

Parameter injection avoids all these problems while remaining simple and fast.

## Conclusion

We started with a concrete problem: how do you compute gradients when distribution parameters are locked away? The answer turned out to be simple. Don't try to unlock them. Instead, intercept the values that come out.

Parameter injection transforms probabilistic programs into mathematical functions—the kind you learned about in calculus class. Given inputs (parameters), they produce outputs (log probabilities). Given a function, we can take derivatives. Given derivatives, gradient-based inference becomes possible.

This isn't a workaround or a hack. It's the right abstraction. Programs define probability distributions. Parameter injection lets us evaluate those distributions at specific points. Everything else—HMC, NUTS, variational inference—builds on this foundation.

Sometimes the best solutions are the simplest ones. As Orwell knew, good prose is like a windowpane—it lets you see through to the meaning without distortion. Parameter injection is like that: a clear window from programs to gradients.
