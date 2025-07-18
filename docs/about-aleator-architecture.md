# About the Aleator Architecture

## Why Architecture Matters in Probabilistic Programming

Building a probabilistic programming system is like designing a theater that can stage both Shakespeare and improv comedy. The architecture needs to support wildly different use cases while maintaining mathematical correctness. Get it wrong, and your users either can't express their models or can't trust the results.

Aleator's architecture makes specific trade-offs to give you:

- **Safety**: The compiler catches mathematical nonsense before it runs
- **Speed**: Your models run fast enough for real work
- **Flexibility**: You can build the models you need, not just the ones we imagined

Let's explore how it works and—more importantly—why it works this way.

## The Core Challenge: Programs That Change Their Minds

Regular programs follow predictable paths. Probabilistic programs don't. Consider this code:

```rust
use aleator::{categorical, bernoulli, Context};

let customer_type = ctx.sample("type", &categorical(&[0.7, 0.3]))?;
if customer_type == 0 {
    // Regular customer path
    let purchase = ctx.sample("purchase", &bernoulli(0.1))?;
} else {
    // Premium customer path
    let purchase = ctx.sample("purchase", &bernoulli(0.6))?;
}
```

Each run might take a different path. When doing inference, we need to explore both paths millions of times. The architecture must handle this efficiently.

## The Distribution Trait: Where Math Meets Code

Every probability distribution in Aleator implements this trait:

```rust
pub trait Distribution: Send + Sync {
    type Value: Clone + Send + Sync;

    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Self::Value;
    fn log_prob(&self, value: &Self::Value) -> f64;
}
```

Why these specific requirements?

**Associated Types Instead of Generics**: We use `type Value` because a Normal distribution always produces `f64`, while a Categorical always produces `usize`. The types are fixed per distribution, not flexible per use. This catches errors like passing a float to a discrete distribution.

**Thread Safety (`Send + Sync`)**: Inference often runs in parallel. These bounds ensure distributions can be safely shared across threads. Without them, parallel inference would require ugly workarounds or be impossible.

**Log Probabilities**: We compute `log_prob` instead of `prob` because probabilities multiply, and products of small numbers underflow to zero. In log space, products become sums, which computers handle well.

Here's why this matters in practice:

```rust
use aleator::{normal, categorical, Context};
use aleator_core::backend::SimpleBackend;

// This compiles - types match
let mut ctx = Context::<SimpleBackend>::new();
let x = ctx.sample("x", &normal(0.0, 1.0))?;
ctx.observe("obs", &normal(x, 0.1), data)?;

// This won't compile - type mismatch!
let category = ctx.sample("cat", &categorical(&[0.3, 0.7]))?;
ctx.observe("obs", &normal(category, 0.1), data)?; // Error!
```

The compiler becomes your mathematical colleague, catching nonsense before it runs.

## Addresses: Names That Scale

Every random variable needs a unique name. Simple programs might use "x" and "y", but real models have thousands of variables in nested structures. Aleator's address system solves this:

```rust
use aleator::{normal, Context};
use aleator_core::backend::SimpleBackend;

// Hierarchical model with groups and observations
let mut ctx = Context::<SimpleBackend>::new();
for group in 0..n_groups {
    let group_mean = ctx.sample(&format!("group_{}_mean", group), &normal(0.0, 1.0))?;

    for obs in 0..n_obs {
        ctx.observe(
            &format!("group_{}_obs_{}", group, obs),
            &normal(group_mean, 0.1),
            data[group][obs]
        )?;
    }
}
```

This creates addresses like `model/group/3/obs/7`—readable, unique, and hierarchical.

**Why not just use strings?** String manipulation is error-prone. The `Address` type ensures well-formed names and provides methods for building them safely.

**Why hierarchical?** It matches how we think about models: groups contain observations, time series have steps, etc. It also enables pattern matching during inference—you can update all variables matching `model/group/*/mean` together.

## The Context: Your Probabilistic Assistant

The `Context` manages the state of your probabilistic program:

```rust
use aleator::Context;
use aleator_core::backend::ComputationBackend;

pub struct Context<B: ComputationBackend> {
    trace: Arc<RwLock<ExecutionTrace>>,
    rng: RefCell<Box<dyn RngCore>>,
    parameter_store: Option<ParameterStore<B::Scalar>>,
}
```

The thread-safe design using `Arc<RwLock<_>>` allows:

**Concurrent Access**: Multiple threads can read the trace simultaneously
**Safe Mutation**: Write access is properly synchronized
**Parameter Injection**: Optional parameter store for gradient-based inference

Here's what the Context does for you:

```rust
use aleator::{normal, Context};
use aleator_core::backend::SimpleBackend;

// Forward sampling - generates new random values
let mut ctx = Context::<SimpleBackend>::new();
let x = ctx.sample("x", &normal(0.0, 1.0))?;

// With parameter injection for inference
let params = ParameterStore::from_values(&["x"], &[2.5]);
let mut ctx = Context::with_parameters(params);
let x = ctx.sample("x", &normal(0.0, 1.0))?; // Returns 2.5
```

The same model code works for both sampling and inference. This enables gradient-based algorithms to evaluate log probabilities at specific parameter values.

## Traces: Your Execution History

A trace records everything that happened during program execution:

```rust
pub struct Trace {
    sites: HashMap<String, SampleSite>,
    log_prob: f64,
    observations: HashMap<String, f64>,
}
```

Think of traces like browser history for probabilistic programs. They record:

- What random values were sampled
- What distributions generated them
- What the probabilities were
- What was observed

This design enables powerful inference techniques:

```rust
// Metropolis-Hastings: propose changes to the trace
let mut proposed_trace = current_trace.clone();
proposed_trace.update("x", new_value)?;

// Replay program with proposed changes
let new_log_prob = replay_program_with_trace(&proposed_trace)?;

// Accept or reject based on probability ratio
let accept_prob = (new_log_prob - current_log_prob).exp();
```

**Why HashMap instead of Vec?** We need O(1) lookup by address during replay. A vector would require linear search.

**Why store distributions in the trace?** During inference, we need to recompute probabilities when values change. Storing the distribution avoids reconstructing it.

## Inference: From Models to Answers

Aleator provides a simple function-based interface for inference:

```rust
use aleator::{Context, inference::{infer, InferenceConfig}};
use aleator_core::backend::SimpleBackend;

// Define your model as a closure
let model = |ctx: &mut Context<SimpleBackend>| {
    let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
    let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

    // Observe data
    for (i, &obs) in data.iter().enumerate() {
        ctx.observe(&format!("obs_{}", i), &normal(mu, sigma), obs)?;
    }

    Ok((mu, sigma))
};

// Run inference
let config = InferenceConfig::new(1000);
let result = infer(model, config)?;

// Extract results
let mean_mu = result.mean("mu");
let std_mu = result.std("mu");
```

This design:

- Keeps models simple (just functions)
- Makes inference configuration explicit
- Returns structured results with statistics
- Supports different algorithms under the hood

## Design Decisions and Their Consequences

### Embedded DSL vs. Standalone Language

Aleator embeds in Rust rather than creating a new language.

**What we gained:**

- Full Rust ecosystem (crates, tools, IDE support)
- Type safety from Rust's compiler
- No new language to learn
- Easy integration with existing code

**What we sacrificed:**

- Can't do whole-program optimization
- Syntax isn't as clean as purpose-built languages
- Some patterns are more verbose

For most users, ecosystem integration outweighs syntactic sugar.

### Explicit vs. Magic

Many PPLs hide complexity. Aleator makes it visible:

```rust
// Explicit context and trace access
let mut ctx = Context::new();
let result = model(&mut ctx)?;
let trace = ctx.trace()?;

// vs. hidden magic in other systems:
// sample(:x, Normal(0, 1))  # Where does randomness come from? What's recorded?
```

**Why explicit?** When inference goes wrong (and it will), you need to debug. Explicit traces make debugging possible. Hidden magic makes it frustrating.

### Dynamic vs. Static Structure

Aleator supports dynamic model structure—the graph can change based on random values. This is harder to implement but crucial for real models:

```rust
use aleator::{poisson, beta, Context};
use aleator_core::backend::SimpleBackend;

// Number of mixture components is random
let mut ctx = Context::<SimpleBackend>::new();
let n_components = ctx.sample("n", &poisson(3.0))?;
for i in 0..n_components {
    let weight = ctx.sample(&format!("weight_{}", i), &beta(1.0, 1.0))?;
    // ... rest of mixture model
}
```

Static systems can't express this naturally. You'd need to pre-allocate a maximum number of components and use indicators—ugly and inefficient.

## Performance: Where the Rubber Meets the Road

Aleator makes specific performance trade-offs:

**Reference Counting vs. Arena Allocation**: We use `Rc` for simplicity. Arena allocation would be faster but harder to use correctly. For most models, allocation isn't the bottleneck—numerical computation is.

**HashMap vs. Custom Data Structures**: HashMaps are fast enough for models with thousands of variables. If you have millions, you probably need specialized tools anyway.

**Single-threaded Execution, Parallel Inference**: Individual programs run single-threaded (simpler, safer). But you can run thousands of programs in parallel during inference. This matches the computational pattern: many independent runs of the same model.

## What This Architecture Enables

The design choices compound to enable powerful patterns:

### Hierarchical Models

The address system naturally expresses hierarchy:

```rust
use aleator::{normal, Context};
use aleator_core::backend::SimpleBackend;

// School -> Classroom -> Student hierarchy
let mut ctx = Context::<SimpleBackend>::new();
for school in schools {
    let school_effect = ctx.sample(&format!("school_{}_effect", school.id), &normal(0.0, 1.0))?;
    for class in school.classes {
        let class_effect = ctx.sample(
            &format!("class_{}_effect", class.id),
            &normal(school_effect, 0.5)
        )?;
        for student in class.students {
            ctx.observe(
                &format!("student_{}_score", student.id),
                &normal(class_effect, 0.3),
                student.score
            )?;
        }
    }
}
```

### Model Comparison

Traces enable fair comparison between models:

```rust
let mut ctx1 = Context::new();
let _ = simple_model(&mut ctx1)?;
let trace1 = ctx1.trace()?;

let mut ctx2 = Context::new();
let _ = complex_model(&mut ctx2)?;
let trace2 = ctx2.trace()?;

// Compare using information criteria
let bic1 = -2.0 * trace1.total_log_prob() + n_params1 * data_size.ln();
let bic2 = -2.0 * trace2.total_log_prob() + n_params2 * data_size.ln();
```

### Debugging and Visualization

Explicit traces make debugging tractable:

```rust
// See what values were sampled
for (address, site) in trace.samples() {
    println!("{}: {:?} (log_p: {})", address, site.value, site.log_prob);
}

// Find problematic samples
let bad_samples: Vec<_> = trace.samples()
    .filter(|(_, site)| site.log_prob < -100.0)
    .collect();
```

## Common Pitfalls and How the Architecture Prevents Them

**Address Collisions**: Using the same address twice would silently overwrite values. Aleator returns an error instead.

**Type Mismatches**: Passing wrong value types to distributions would cause runtime errors. Rust's type system catches these at compile time.

**Forgetting to Observe**: Running inference without observations would sample from the prior. While valid, it's usually a mistake. The architecture makes observations explicit in the trace.

**Numerical Underflow**: Multiplying probabilities causes underflow. Working in log space prevents this automatically.

## Future-Proofing

The architecture anticipates future needs:

**Automatic Differentiation**: The trace structure can support gradients when AD arrives in Rust.

**GPU Execution**: Distributions could have GPU implementations while keeping the same interface.

**Compilation**: Traces could be compiled to efficient code for repeated execution.

**New Algorithms**: The `Inference` trait welcomes new algorithms without breaking existing code.

## The Bottom Line

Aleator's architecture makes specific bets:

- **Correctness over convenience**: We'd rather catch errors than hide complexity
- **Flexibility over performance**: We support any model you can imagine, even if it's not the fastest
- **Integration over isolation**: We play well with the Rust ecosystem

These choices create a system where:

- Your models are mathematically correct by construction
- You can debug when things go wrong
- You can scale from prototypes to production

The architecture isn't perfect—no architecture is. But it balances the competing demands of mathematical rigor, computational efficiency, and developer experience in a way that works for real problems.

Want to dive deeper? Check out the `src/` directory. The code is well-documented, and now you understand why it's structured the way it is.
