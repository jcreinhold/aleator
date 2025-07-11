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
let customer_type = exec.sample("type", &Categorical::new(&[0.7, 0.3])?)?;
if customer_type == 0 {
    // Regular customer path
    let purchase = exec.sample("purchase", &Bernoulli::new(0.1)?)?;
} else {
    // Premium customer path
    let purchase = exec.sample("purchase", &Bernoulli::new(0.6)?)?;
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
// This compiles - types match
let x = exec.sample("x", &Normal::new(0.0, 1.0)?)?;
exec.observe("obs", &Normal::new(x, 0.1)?, data)?;

// This won't compile - type mismatch!
let category = exec.sample("cat", &Categorical::new(&[0.3, 0.7])?)?;
exec.observe("obs", &Normal::new(category, 0.1)?, data)?; // Error!
```

The compiler becomes your mathematical colleague, catching nonsense before it runs.

## Addresses: Names That Scale

Every random variable needs a unique name. Simple programs might use "x" and "y", but real models have thousands of variables in nested structures. Aleator's address system solves this:

```rust
// Hierarchical model with groups and observations
for group in 0..n_groups {
    let group_addr = Address::new("model").extend("group").extend_index(group);
    let group_mean = exec.sample(&group_addr.extend("mean"), &Normal::new(0.0, 1.0)?)?;

    for obs in 0..n_obs {
        let obs_addr = group_addr.extend("obs").extend_index(obs);
        exec.observe(&obs_addr, &Normal::new(group_mean, 0.1)?, data[group][obs])?;
    }
}
```

This creates addresses like `model/group/3/obs/7`—readable, unique, and hierarchical.

**Why not just use strings?** String manipulation is error-prone. The `Address` type ensures well-formed names and provides methods for building them safely.

**Why hierarchical?** It matches how we think about models: groups contain observations, time series have steps, etc. It also enables pattern matching during inference—you can update all variables matching `model/group/*/mean` together.

## The Executor: Your Probabilistic Assistant

The `Executor` manages the messy details of running probabilistic programs:

```rust
pub struct Executor<R: Rng> {
    trace: Rc<RefCell<Trace>>,
    rng: Rc<RefCell<R>>,
    replay_trace: Option<Rc<RefCell<TraceReplay>>>,
}
```

Those `Rc<RefCell<_>>` wrappers might look weird. Here's why they're necessary:

**The Problem**: During execution, multiple parts of your program need to:

- Add samples to the trace
- Generate random numbers
- Read from the replay trace

In Rust, you can't have multiple mutable references. But probabilistic programs inherently need shared mutable state.

**The Solution**: `Rc` (reference counting) allows multiple owners. `RefCell` allows mutation through shared references, with runtime borrow checking.

**The Trade-off**: We lose some compile-time safety for runtime flexibility. But the alternative—threading mutable references through every function call—would make models unreadable.

Here's what the Executor does for you:

```rust
// Forward sampling - generates new random values
let mut exec = Executor::new(thread_rng());
let x = exec.sample("x", &Normal::new(0.0, 1.0)?)?;

// Trace replay - uses existing values where available
let mut exec = Executor::with_replay(thread_rng(), existing_trace);
let x = exec.sample("x", &Normal::new(0.0, 1.0)?)?; // Returns traced value
```

The same code works for both modes. This enables inference algorithms to replay and modify traces without changing your model.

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

## The Inference Trait: Algorithms as Plugins

Different problems need different inference algorithms. Aleator makes them pluggable:

```rust
pub trait Inference<R: Rng> {
    fn infer<P: Program<R>>(
        &mut self,
        program: &P,
        num_samples: usize,
    ) -> Result<Vec<Trace>, InferenceError>;
}
```

This abstraction means:

- You can swap algorithms without changing your model
- Researchers can implement new algorithms easily
- Different parts of your model can use different inference strategies

Example of switching algorithms:

```rust
// Start with simple forward sampling for prototyping
let mut inference = ForwardSampler::new();
let traces = inference.infer(&model, 1000)?;

// Graduate to MCMC for better results
let mut inference = MetropolisHastings::new();
let traces = inference.infer(&model, 1000)?;

// Same model, different algorithm, better inference
```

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
// Explicit trace management
let mut exec = Executor::new(thread_rng());
let trace = exec.run_program(&model)?;

// vs. hidden magic in other systems:
// sample(:x, Normal(0, 1))  # Where does randomness come from? What's recorded?
```

**Why explicit?** When inference goes wrong (and it will), you need to debug. Explicit traces make debugging possible. Hidden magic makes it frustrating.

### Dynamic vs. Static Structure

Aleator supports dynamic model structure—the graph can change based on random values. This is harder to implement but crucial for real models:

```rust
// Number of mixture components is random
let n_components = exec.sample("n", &Poisson::new(3.0)?)?;
for i in 0..n_components {
    let weight = exec.sample(&format!("weight_{}", i), &Beta::new(1.0, 1.0)?)?;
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
// School -> Classroom -> Student hierarchy
for school in schools {
    let school_effect = exec.sample(&addr(school, "effect"), &Normal::new(0.0, 1.0)?)?;
    for class in school.classes {
        let class_effect = exec.sample(
            &addr(class, "effect"),
            &Normal::new(school_effect, 0.5)?
        )?;
        for student in class.students {
            exec.observe(
                &addr(student, "score"),
                &Normal::new(class_effect, 0.3)?,
                student.score
            )?;
        }
    }
}
```

### Model Comparison

Traces enable fair comparison between models:

```rust
let trace1 = simple_model.run(&exec)?;
let trace2 = complex_model.run(&exec)?;

// Compare using information criteria
let bic1 = -2.0 * trace1.log_prob() + n_params1 * data_size.ln();
let bic2 = -2.0 * trace2.log_prob() + n_params2 * data_size.ln();
```

### Debugging and Visualization

Explicit traces make debugging tractable:

```rust
// See what values were sampled
for (address, site) in &trace.sites {
    println!("{}: {} (log_p: {})", address, site.value, site.log_prob);
}

// Find problematic samples
let bad_samples = trace.sites.iter()
    .filter(|(_, site)| site.log_prob < -100.0)
    .collect::<Vec<_>>();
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
