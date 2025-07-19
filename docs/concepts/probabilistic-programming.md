# About Probabilistic Programming

## Why You Should Care

Imagine trying to figure out why your users are churning. You have data—lots of it. But the relationships are complex: user behavior depends on features, features interact with each other, and everything is uncertain.

Traditional programming would force you to write: "If user does X, return Y." But real problems don't work that way. Real problems need: "If user does X, they're 70% likely to do Y, unless Z happened first, in which case..."

That's probabilistic programming. Instead of writing programs that spit out single answers, you write programs that express uncertainty. Then you can ask questions like:

- Given what I've observed, what are the likely parameter values?
- How confident should I be in this prediction?
- What would happen if this assumption changed?

The magic: you describe your beliefs about how the world works, and the computer figures out the math.

## The Core Idea: Programs That Understand Doubt

In regular programming, a function takes inputs and returns outputs:

```rust
fn calculate_height(age: f64) -> f64 {
    // Returns exactly one height for this age
    1.0 + age * 0.1
}
```

In probabilistic programming, functions return distributions over possible outputs:

```rust
use aleator::{Context, normal};
use aleator_core::backend::NativeBackend;

let mut ctx = Context::<NativeBackend>::new();
let height = ctx.sample("height", &normal(1.0 + age * 0.1, 0.2))?;
```

This says: "Height is normally distributed around `1.0 + age * 0.1`, but with some variance." Now your program knows that height is uncertain, and it can propagate that uncertainty through subsequent calculations.

## The Three Things You Can Do

### 1. Forward Sampling: Generate Synthetic Data

Run your model forward to create fake data that looks like real data:

```rust
use aleator::{gamma, normal};

// Model: Customers arrive at a rate that depends on time of day
let base_rate = ctx.sample("base_rate", &gamma(2.0, 1.0))?;
let time_effect = ctx.sample("time_effect", &normal(0.0, 0.5))?;
let arrival_rate = base_rate * (1.0 + time_effect * hour.sin());
// Note: Poisson distribution coming in future release
```

Why this matters: You can test systems before deployment, understand model implications, or generate training data.

### 2. Conditioning: Learn from Observations

This is where things get interesting. You observe some data and ask: "What parameter values could have generated this?"

```rust
// We observe an average arrival rate of 47 customers
ctx.observe("arrival_rate", &normal(arrival_rate, 5.0), 47.0)?;
// Now infer what base_rate and time_effect must have been
```

The model runs "backward"—from observations to likely causes. This is Bayesian inference, but you didn't have to derive any math.

### 3. Inference: Explore the Space of Possibilities

Once you've conditioned on data, inference algorithms explore which parameter values are plausible:

```rust
use aleator::inference::{infer, InferenceConfig};

let config = InferenceConfig::new(10000);
let result = infer(|ctx| {
    // Your model here
    Ok(())
}, config)?;

// Now you have 10,000 plausible scenarios that could have generated your data
// You can analyze these to understand parameter uncertainty
```

Different algorithms make different trade-offs between accuracy and speed. The key insight: you can swap algorithms without changing your model.

## Why Separate Model from Inference?

Traditional statistics forces you to derive custom math for each problem. Change your model slightly? Start over with new derivations.

Probabilistic programming breaks this coupling:

- **Models** describe what you believe about the world
- **Inference** figures out the math to answer questions

It's like how compilers separate "what you want to compute" from "how the CPU executes it." You focus on the problem; the computer handles the math.

## A Concrete Example: A/B Testing That Admits Uncertainty

Traditional A/B testing gives you binary answers: "B is better than A (p < 0.05)." But what if you need to know:

- How much better is B?
- What's the risk if I'm wrong?
- How does this vary by user segment?

Here's how probabilistic programming handles it:

```rust
use aleator::{beta, bernoulli, Context};
use aleator_core::backend::NativeBackend;

let mut ctx = Context::<NativeBackend>::new();

// Each variant has an unknown conversion rate
let rate_a = ctx.sample("rate_a", &beta(1.0, 1.0))?;
let rate_b = ctx.sample("rate_b", &beta(1.0, 1.0))?;

// Observe conversions for each user
for (i, &converted) in conversions_a.iter().enumerate() {
    ctx.observe(
        &format!("obs_a_{}", i),
        &bernoulli(rate_a),
        converted
    )?;
}

for (i, &converted) in conversions_b.iter().enumerate() {
    ctx.observe(
        &format!("obs_b_{}", i),
        &bernoulli(rate_b),
        converted
    )?;
}

// The improvement B brings over A
let improvement = rate_b - rate_a;
```

Now you can answer:

- P(B better than A) = 87%
- Expected improvement = 2.3%
- 95% credible interval: [-0.5%, 5.1%]

No p-values. No null hypotheses. Just direct answers to business questions.

## The Mental Model That Makes It Click

Think of a probabilistic program as a story generator:

1. **Characters**: Your parameters (conversion rates, user preferences, etc.)
2. **Plot**: How parameters interact to generate observations
3. **Mystery**: You see the ending (data) and work backward to understand the characters

Traditional programming writes stories with fixed plots. Probabilistic programming writes mystery novels where you solve for the backstory.

## What Makes Aleator Special?

Aleator embeds probabilistic programming in Rust, giving you:

**Type Safety**: The compiler prevents nonsensical models. You can't accidentally pass a continuous value to a discrete distribution.

**Performance**: Rust's zero-cost abstractions mean probabilistic code can be fast. No garbage collection pauses during inference.

**Integration**: Use any Rust library. Parse data with `serde`, parallelize with `rayon`, visualize with `plotters`.

**Clarity**: Explicit trace management means you can see exactly what your model is doing. No magic, just math.

## Common Misconceptions

**"It's just random number generation"**
No. Random generation is forward sampling—just one capability. The power comes from conditioning and inference.

**"It replaces machine learning"**
They're complementary. ML excels at pattern recognition in high-dimensional spaces. Probabilistic programming excels at encoding domain knowledge and quantifying uncertainty.

**"It's too slow for production"**
Depends on your needs. Simple models are plenty fast. Complex models trade computation for insight. Often, understanding uncertainty is worth the cost.

**"I need to know advanced statistics"**
You need intuition about probability, not measure theory. If you can reason about coin flips and dice rolls, you can do probabilistic programming.

## When to Use Probabilistic Programming

✅ **Great for:**

- Problems with prior knowledge to encode
- Small to medium data where uncertainty matters
- Hierarchical or structured relationships
- When you need interpretable results

❌ **Less great for:**

- Huge datasets where point estimates suffice
- Black-box prediction without interpretation needs
- Real-time systems with microsecond latency requirements
- Problems where you have no domain knowledge

## Where to Start

1. **Build intuition**: Start with simple models like coin flips. See how inference recovers known parameters.

2. **Add complexity gradually**: Hierarchical models, mixture models, time series. Each builds on the last.

3. **Compare with traditional approaches**: Implement the same analysis both ways. See where probabilistic programming shines.

4. **Read real examples**: The examples/ directory shows practical applications, from A/B testing to time series analysis.

## The Bigger Picture

Probabilistic programming represents a shift in how we think about uncertainty in computation. Instead of treating randomness as noise to be minimized, it embraces uncertainty as information to be quantified.

As systems grow more complex and decisions more consequential, the ability to reason about uncertainty becomes crucial. Probabilistic programming provides the tools to build systems that know what they don't know.

## Further Reading

### Getting Started

- [Probabilistic Programming & Bayesian Methods for Hackers](http://camdavidsonpilon.github.io/Probabilistic-Programming-and-Bayesian-Methods-for-Hackers/) - Intuitive introduction using Python
- [The Design and Implementation of Probabilistic Programming Languages](http://dippl.org) - Noah Goodman and Andreas Stuhlmüller

### Going Deeper

- Statistical Rethinking by Richard McElreath - Bayesian statistics from first principles
- Pattern Recognition and Machine Learning by Christopher Bishop - The ML perspective

### Related Tools

- [Stan](https://mc-stan.org/) - Powerful but requires its own language
- [PyMC](https://www.pymc.io/) - Python library with great examples
- [Pyro](http://pyro.ai/) - Deep learning meets probabilistic programming
