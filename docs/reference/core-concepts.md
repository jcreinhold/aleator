# Probabilistic Programming Concepts

## What is Probabilistic Programming?

Probabilistic programming lets you write programs that express uncertainty. Instead of computing a single answer, these programs explore many possible outcomes and their likelihoods.

### Example: Server Capacity Planning

Traditional approach:

```rust
let peak_load = 1000;  // requests/second
let capacity_needed = peak_load * 1.2;  // 20% buffer
```

Probabilistic approach:

```rust
let peak_load = ctx.sample("peak_load", &normal(1000.0, 200.0))?;
let growth_rate = ctx.sample("growth", &beta(2.0, 5.0))?;  // 0-100% growth
let capacity_needed = peak_load * (1.0 + growth_rate) * 1.2;
```

The probabilistic version captures uncertainty and lets you answer questions like "What's the probability we'll exceed capacity?"

## Key Concepts

### Distributions

Probability distributions model different types of uncertainty:

- **Normal**: Bell curve, for measurements with natural variation
- **Beta**: Values between 0 and 1, for probabilities and rates
- **Gamma**: Positive values with long tails, for wait times
- **Bernoulli**: Binary outcomes (success/failure)
- **Categorical**: Multiple discrete outcomes

### Sampling vs Inference

**Sampling**: Generate random values from distributions

```rust
let error_rate = ctx.sample("error_rate", &beta(1.0, 99.0))?;  // ~1% errors
```

**Inference**: Work backwards from observations to likely causes

```rust
ctx.observe("measured_errors", &binomial(n, error_rate), 15)?;
// Given 15 errors in n trials, what's the likely error_rate?
```

### The Context

The `Context` manages the execution of probabilistic programs:

- Tracks all random choices (the "trace")
- Manages random number generation
- Enables parameter injection for inference
- Supports hierarchical models with scopes

### Log Probabilities

We work with log probabilities to avoid numerical underflow:

- Multiplying many small probabilities → underflow to 0
- Adding log probabilities → numerically stable

## Inference Algorithms

### Forward Sampling

Simply run the program many times, collecting samples. Good for:

- Understanding prior distributions
- Monte Carlo estimation
- Simple models

### Metropolis-Hastings (MCMC)

Explores the parameter space by proposing changes and accepting/rejecting based on probability. Good for:

- Posterior inference
- Complex models
- When you have observations

### HMC/NUTS (Coming with Burn)

Uses gradients to efficiently explore high-dimensional spaces. Good for:

- Models with many parameters
- Continuous parameters
- When you need efficiency

## When to Use Probabilistic Programming

### Good Use Cases

1. **Decision Making Under Uncertainty**
   - Capacity planning with uncertain growth
   - A/B test analysis with small samples
   - Risk assessment

2. **Inverse Problems**
   - Inferring system parameters from noisy measurements
   - Root cause analysis from symptoms
   - Sensor fusion

3. **Prediction with Confidence**
   - Not just "the prediction is X"
   - But "the prediction is X ± Y with 95% confidence"

### Not Ideal For

1. **Deterministic Calculations**
   - If there's no uncertainty, use regular code

2. **Huge Data Sets**
   - Probabilistic programming is computationally intensive
   - Consider approximate methods for big data

3. **Real-time Systems**
   - Inference takes time
   - Pre-compute when possible

## Mathematical Foundation

### Bayes' Theorem

The foundation of probabilistic inference:

```
P(parameters | data) ∝ P(data | parameters) × P(parameters)
```

- **Prior** P(parameters): What we believe before seeing data
- **Likelihood** P(data | parameters): How likely the data is given parameters
- **Posterior** P(parameters | data): Updated beliefs after seeing data

### Markov Chain Monte Carlo (MCMC)

MCMC algorithms explore the posterior distribution by:

1. Starting at some parameter values
2. Proposing new values
3. Accepting/rejecting based on probability
4. Repeating to build a chain of samples

The samples approximate the posterior distribution.

## Practical Tips

### Start Simple

Begin with forward sampling to understand your model before attempting inference.

### Check Convergence

With MCMC, always verify:

- R-hat statistics (should be near 1.0)
- Effective sample size
- Trace plots for mixing

### Think Generatively

Write your model as if generating data, then let inference work backwards.

### Use Appropriate Distributions

- Don't use Normal for positive-only values (use Gamma)
- Don't use Uniform without good reason (usually Beta or Normal is better)
- Match the distribution to the data type

### Profile Performance

Probabilistic programs can be slow. Profile to find bottlenecks:

- Reduce model complexity if needed
- Use fewer samples for exploration
- Consider approximations for production
