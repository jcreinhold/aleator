# About Bayesian Inference in Aleator

## The Detective Story of Data

Imagine you're a detective. You arrive at a crime scene with some theories about what happened (your prior beliefs). You collect evidence (data). Based on that evidence, you update your theories (posterior beliefs). Some theories become more plausible, others less so.

That's Bayesian inference. It's a mathematical framework for updating beliefs based on evidence. The "Bayesian" part comes from Bayes' theorem, which tells us exactly how to do this updating:

**Updated Belief = (How Well Theory Explains Evidence × Initial Belief) / How Surprising Evidence Is**

Or in math notation: P(θ|D) = P(D|θ)P(θ) / P(D)

But here's the problem: for anything interesting, we can't compute this exactly. That's where Aleator comes in.

## A Concrete Example: Is This Coin Fair?

Let's make this real. You find a coin and want to know if it's fair. You flip it 10 times and get 7 heads. Is it biased?

```rust
use aleator::{beta, bernoulli, Context};
use aleator_core::backend::NativeBackend;

let mut ctx = Context::<NativeBackend>::new();

// Our belief about the coin's bias (0.5 = fair)
let bias = ctx.sample("bias", &beta(1.0, 1.0))?; // Uniform prior

// Flip the coin 10 times
let flips = vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]; // 7 heads
for (i, &flip) in flips.iter().enumerate() {
    ctx.observe(("flip", u32::try_from(i).unwrap()), &bernoulli(bias), flip)?;
}
```

Now we ask: given these flips, what do we believe about the bias?

Traditional statistics would give you a point estimate and maybe a confidence interval. Bayesian inference gives you the full distribution of plausible bias values. You might learn:

- Most likely bias: 0.64
- 90% credible interval: [0.39, 0.85]
- Probability the coin is biased toward heads (bias > 0.5): 84%

This is richer information. You know not just the best guess, but how uncertain you should be.

## The Three Flavors of Inference

### 1. Forward Sampling: The Brute Force Approach

The simplest way to do Bayesian inference is to:

1. Guess parameter values from your prior
2. Simulate data using those parameters
3. Keep the guess only if it matches your observed data

```rust
use aleator::inference::{infer, InferenceConfig, Algorithm};

// Forward sampling with rejection (conceptual - actual API uses MCMC)
let config = InferenceConfig::new(1000)
    .with_algorithm(Algorithm::ForwardSampling);
let result = infer(|ctx| {
    // Your model here
    Ok(())
}, config)?;
```

This works great when your observations aren't too surprising. But if you're looking for a needle in a haystack (rare events), you'll be sampling forever.

**When to use**: Simple models, common observations, or when you need guarantees about correctness.

### 2. MCMC: The Random Walk

Markov Chain Monte Carlo (MCMC) is smarter. Instead of starting from scratch each time, it takes a random walk through parameter space, spending more time in regions that fit the data well.

Think of it like this: you're exploring a dark landscape with a flashlight, looking for the highest peaks. MCMC says: "Take a step in a random direction. If you're going uphill (better fit to data), definitely take the step. If you're going downhill, maybe take it anyway (to avoid getting stuck)."

```rust
use aleator::inference::{infer, InferenceConfig, Algorithm};

// MCMC with Metropolis-Hastings
let config = InferenceConfig::new(10000)
    .with_algorithm(Algorithm::MetropolisHastings)
    .with_warmup(1000);

let result = infer(|ctx| {
    // Your model - MCMC will explore the parameter space
    let param = ctx.sample("param", &normal(0.0, 1.0))?;
    ctx.observe("data", &normal(param, 0.1), observed_value)?;
    Ok(param)
}, config)?;
```

**When to use**: Complex models, high-dimensional parameters, when forward sampling is too slow.

### 3. Variational Inference: The Optimizer

Variational inference turns the sampling problem into an optimization problem. Instead of sampling from the true posterior, it finds a simpler distribution that's as close as possible.

It's like drawing a cartoon of a person—you can't capture every detail, but you can get the essential features.

```rust
// Find the best normal approximation to the posterior
let mut approx_mean = 0.0;
let mut approx_std = 1.0;

for _ in 0..optimization_steps {
    // Compute how far off our approximation is
    let loss = kl_divergence(&current_approximation, &true_posterior);

    // Update parameters to reduce the loss
    approx_mean -= learning_rate * loss_gradient_mean;
    approx_std -= learning_rate * loss_gradient_std;
}
```

**When to use**: Need fast results, OK with approximation, very high-dimensional problems.

## What Makes Aleator's Approach Special

### Traces: Your Inference Paper Trail

Every time Aleator runs your model, it creates a trace—a complete record of what happened:

```rust
pub struct Trace {
    sites: HashMap<String, SampleSite>, // What values were sampled
    log_prob: f64,                      // How probable this scenario is
    observations: HashMap<String, f64>, // What data was observed
}
```

This isn't just bookkeeping. Traces enable powerful inference algorithms:

- **Replay with modifications**: Change one parameter and see how it affects everything else
- **Importance weighting**: Use traces from one distribution to approximate another
- **Debugging**: See exactly what your model is doing

### Log Probabilities: Avoiding Numerical Disasters

Probabilities multiply. When you have many observations, these products become tiny. So tiny that computers round them to zero. Disaster!

Aleator works in log space where products become sums:

```rust
// Bad: might underflow to zero
let prob = p1 * p2 * p3 * p4 * p5;

// Good: stays numerically stable
let log_prob = log_p1 + log_p2 + log_p3 + log_p4 + log_p5;
```

This isn't just an implementation detail—it's what makes inference possible for real problems.

## Common Patterns in Bayesian Modeling

### Hierarchical Models: Groups Within Groups

Real data often has structure: students within classrooms within schools, measurements within patients within hospitals. Hierarchical models capture this:

```rust
// Global average effect
let global_mean = exec.sample("global_mean", &Normal::new(0.0, 1.0)?)?;

// Each school has its own effect, centered on global
for school_id in 0..n_schools {
    let school_effect = exec.sample(
        &format!("school_{}_effect", school_id),
        &Normal::new(global_mean, 0.5)?  // Centered on global mean
    )?;

    // Students in this school centered on school effect
    for student_id in school_students[school_id] {
        exec.observe(
            &format!("score_{}_{}", school_id, student_id),
            &Normal::new(school_effect, 0.3)?,
            student_scores[student_id]
        )?;
    }
}
```

This model learns both school-specific effects and the overall distribution of school effects. If a school has few students, its estimate is "shrunk" toward the global mean—a natural regularization.

### Model Comparison: Which Story Fits Better?

Often you have competing theories. Bayesian inference can compare them:

```rust
// Model 1: Linear growth
let model1_trace = linear_model.run(&data)?;

// Model 2: Exponential growth
let model2_trace = exponential_model.run(&data)?;

// Which explains the data better, accounting for complexity?
let bayes_factor = (model1_trace.log_prob - model2_trace.log_prob).exp();
```

A Bayes factor > 1 means Model 1 is better. > 10 is strong evidence. > 100 is decisive.

## Debugging Your Inference

When inference goes wrong (and it will), here's how to diagnose:

### Problem: Acceptance Rate Too Low

Your MCMC is rejecting almost all proposals.

**Fix**: Make smaller proposals, or use a smarter proposal distribution.

### Problem: Poor Mixing

Your MCMC gets stuck in one region for a long time.

**Fix**: Run multiple chains from different starting points. Use algorithms like Hamiltonian Monte Carlo that explore more efficiently.

### Problem: Divergences

The inference algorithm is encountering numerical problems.

**Fix**: Reparameterize your model, use stronger priors, or switch algorithms.

### Visualization Is Your Friend

Always plot your results:

```rust
// Check convergence: parameter values over iterations
for (iteration, trace) in traces.iter().enumerate() {
    println!("{}\t{}", iteration, trace.get_value("param")?);
}

// Check mixing: autocorrelation should decay quickly
let autocorr = compute_autocorrelation(&param_values);

// Check fit: posterior predictive should match observed data
let predictions = generate_predictions(&posterior_samples);
compare_to_observed(&predictions, &actual_data);
```

## When to Use (and Not Use) Bayesian Inference

### Use Bayesian Inference When:

✅ **Uncertainty matters**: You need to know not just the best estimate but how confident to be

✅ **You have prior information**: Expert knowledge, previous studies, or physical constraints

✅ **Small data**: When every observation counts, Bayesian methods shine

✅ **Complex dependencies**: Hierarchical structures, missing data, measurement error

✅ **Decision making**: When you need to account for uncertainty in decisions

### Don't Use Bayesian Inference When:

❌ **You need a quick answer**: Bayesian inference is computationally intensive

❌ **Huge datasets with simple questions**: Point estimates might suffice

❌ **No prior information exists**: Though you can use weakly informative priors

❌ **The model is wrong**: No amount of inference fixes a bad model

## Real-World Example: A/B Testing That Actually Informs Decisions

Traditional A/B testing tells you if B is "significantly" better than A. But what you really want to know is:

- How much better is B?
- What's the risk if I choose wrong?
- When should I stop the test?

Here's how Bayesian A/B testing answers these:

```rust
// Track conversion rates for each variant
let rate_a = exec.sample("rate_a", &Beta::new(1.0, 1.0)?)?;
let rate_b = exec.sample("rate_b", &Beta::new(1.0, 1.0)?)?;

// Observe actual conversions
for (converted, variant) in &user_data {
    let rate = if *variant == "A" { rate_a } else { rate_b };
    exec.observe(&format!("user_{}", user_id), &Bernoulli::new(rate)?, *converted)?;
}

// Now we can answer business questions
let improvement = rate_b - rate_a;
let prob_b_better = posterior_samples.iter()
    .filter(|s| s.get("rate_b") > s.get("rate_a"))
    .count() as f64 / n_samples as f64;

let expected_loss_choosing_a = posterior_samples.iter()
    .map(|s| (s.get("rate_b") - s.get("rate_a")).max(0.0))
    .sum::<f64>() / n_samples as f64;
```

This gives you actionable insights: "B has an 87% chance of being better, with expected improvement of 2.3%. If we choose A and we're wrong, we expect to lose 0.8% in conversions."

## The Power of Principled Uncertainty

Bayesian inference in Aleator isn't just about getting answers—it's about getting answers with appropriate uncertainty. In a world full of messy data and complex systems, knowing what you don't know is often as valuable as knowing what you do.

The computational cost is real. The conceptual overhead exists. But for problems where uncertainty matters, where prior knowledge exists, and where decisions have consequences, Bayesian inference provides a principled framework for learning from data.

Aleator makes this framework accessible to Rust programmers, with type safety ensuring mathematical correctness and traces providing visibility into the inference process. It's not magic—it's math made practical.

## Next Steps

1. **Start simple**: Begin with conjugate models (Beta-Binomial, Normal-Normal) where you can verify results analytically

2. **Build intuition**: Run the same model with different priors and see how they affect conclusions

3. **Experiment with algorithms**: Try forward sampling, then MCMC, and compare results

4. **Trust but verify**: Always check convergence diagnostics and posterior predictive checks

5. **Learn from examples**: The examples/ directory contains real applications with comments explaining the modeling choices

Remember: Bayesian inference is a tool, not a religion. Use it when it helps, set it aside when it doesn't. The goal is insight, not methodological purity.
