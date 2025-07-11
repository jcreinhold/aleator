# About Performance and Scalability

## The Performance Reality Check

Let's be honest: probabilistic programming is slow. Every sample needs random number generation, every inference step evaluates your entire model, and uncertainty propagation requires thousands of simulations. You're trading speed for mathematical rigor.

That said, slow doesn't mean unusable. With the right techniques, you can make probabilistic programs fast enough for real work. Here's how.

## Why Probabilistic Programming Is Inherently Expensive

### Every Answer Comes with Error Bars

Traditional code: `temperature = 72.0`

Probabilistic code: Sample 10,000 times to get `temperature = 72.0 ± 5.2`

You're not computing one answer—you're computing a distribution of answers. This fundamental difference drives all performance considerations.

### The Monte Carlo Tax

Most probabilistic programming inference works by simulation:

```rust
// Traditional: one evaluation
let result = f(x);

// Probabilistic: thousands of evaluations
let mut results = Vec::new();
for _ in 0..10000 {
    let x_sample = sample_from_posterior();
    results.push(f(x_sample));
}
let mean = results.iter().sum::<f64>() / results.len() as f64;
let std = compute_std(&results);
```

This is the "Monte Carlo tax"—you pay 10,000× in computation to get uncertainty estimates.

### Memory Overhead of Traces

Every probabilistic program execution creates a trace:

```rust
struct Trace {
    sites: HashMap<String, SampleSite>,    // O(n) sites
    log_prob: f64,                         // Total probability
    observations: HashMap<String, f64>,     // Observed data
}

// Simple model = small trace
let x = exec.sample("x", &Normal::new(0.0, 1.0)?)?;  // 1 site

// Complex model = big trace
for i in 0..1000 {
    for j in 0..100 {
        let param = exec.sample(
            &format!("param_{}_{}", i, j),
            &Normal::new(0.0, 1.0)?
        )?;  // 100,000 sites!
    }
}
```

Memory usage scales with model complexity. A hierarchical model with 100,000 parameters creates 100,000 trace sites.

## Performance Patterns: When Things Go Fast (or Slow)

### Fast: Few Parameters, Conjugate Models

```rust
// Fast: Only 2 parameters to infer
struct SimpleModel {
    observations: Vec<f64>,
}

impl<R: Rng> Program<R> for SimpleModel {
    fn run(&self, rng: &mut R) -> Result<Trace, ProgramError> {
        let mut exec = Executor::new(rng);

        let mean = exec.sample("mean", &Normal::new(0.0, 1.0)?)?;
        let std = exec.sample("std", &HalfNormal::new(1.0)?)?;

        // All observations share parameters
        for (i, &obs) in self.observations.iter().enumerate() {
            exec.observe(&format!("obs_{}", i), &Normal::new(mean, std)?, obs)?;
        }

        Ok(exec.trace())
    }
}

// Performance: O(n) where n = number of observations
// Scales well: 1000 observations ≈ 10x faster than 10 parameters
```

### Slow: Many Parameters, Complex Dependencies

```rust
// Slow: Every observation has its own parameter
struct ComplexModel {
    observations: Vec<f64>,
}

impl<R: Rng> Program<R> for ComplexModel {
    fn run(&self, rng: &mut R) -> Result<Trace, ProgramError> {
        let mut exec = Executor::new(rng);

        // Individual parameter for each observation
        for (i, &obs) in self.observations.iter().enumerate() {
            let individual_mean = exec.sample(
                &format!("mean_{}", i),
                &Normal::new(0.0, 1.0)?
            )?;
            exec.observe(
                &format!("obs_{}", i),
                &Normal::new(individual_mean, 1.0)?,
                obs
            )?;
        }

        Ok(exec.trace())
    }
}

// Performance: O(n²) where n = number of observations
// Scales terribly: 1000 observations = 1000 parameters to infer
```

### Very Slow: Tight Coupling, Poor Mixing

```rust
// Very slow: Highly correlated parameters
struct TightlyCoupledModel {
    observations: Vec<f64>,
}

impl<R: Rng> Program<R> for TightlyCoupledModel {
    fn run(&self, rng: &mut R) -> Result<Trace, ProgramError> {
        let mut exec = Executor::new(rng);

        let a = exec.sample("a", &Normal::new(0.0, 1.0)?)?;
        let b = exec.sample("b", &Normal::new(0.0, 1.0)?)?;

        // Problem: a and b are nearly interchangeable
        for (i, &obs) in self.observations.iter().enumerate() {
            let prediction = a + b;  // Can't distinguish a from b!
            exec.observe(
                &format!("obs_{}", i),
                &Normal::new(prediction, 0.1)?,
                obs
            )?;
        }

        Ok(exec.trace())
    }
}

// MCMC gets stuck: can't tell if a=1,b=0 or a=0,b=1
// Both give same predictions but very different parameter values
```

## Practical Optimization Strategies

### 1. Vectorize Your Observations

Instead of one trace site per observation:

```rust
// Slow: One observe() call per data point
for (i, &obs) in data.iter().enumerate() {
    exec.observe(&format!("obs_{}", i), &Normal::new(mu, sigma)?, obs)?;
}

// Fast: Batch observations with sufficient statistics
let n = data.len() as f64;
let sum_x = data.iter().sum::<f64>();
let sum_x_squared = data.iter().map(|&x| x * x).sum::<f64>();

// Sufficient statistics contain all info about the data
exec.observe("data_count", &Poisson::new(n)?, n)?;
exec.observe("data_sum", &Normal::new(n * mu, (n * sigma.powi(2)).sqrt())?, sum_x)?;
```

Why this works: Sufficient statistics preserve all information needed for inference while reducing trace size from O(n) to O(1).

### 2. Use Hierarchical Pooling

Share parameters across similar observations:

```rust
// Before: Every group gets independent parameters
for group in groups {
    let group_mean = exec.sample(
        &format!("mean_{}", group.id),
        &Normal::new(0.0, 1.0)?
    )?;
    // Process group...
}

// After: Groups share a common distribution
let global_mean = exec.sample("global_mean", &Normal::new(0.0, 1.0)?)?;
let global_scale = exec.sample("global_scale", &HalfNormal::new(1.0)?)?;

for group in groups {
    let group_mean = exec.sample(&format!("mean_{}", group.id),
                                &Normal::new(global_mean, global_scale)?)?;
    // Process group...
}
```

Benefits:

- Reduces effective parameter count
- Improves mixing (groups inform each other)
- Better predictions for groups with little data

### 3. Choose Fast Inference Algorithms

Different algorithms have different performance characteristics:

```rust
// Forward sampling: Simple but can be very slow
let forward = ForwardSampler::new();
let samples = forward.infer(&model, 10000)?;  // May reject 99% of samples!

// MCMC: More reliable but requires tuning
let mcmc = MetropolisHastings::new()
    .with_step_size(0.1)    // Too big: rejections. Too small: slow mixing
    .with_warmup(1000);     // Tuning phase
let samples = mcmc.infer(&model, 10000)?;

// Variational: Fastest but approximate
let vi = VariationalInference::new();
let approx_posterior = vi.fit(&model)?;  // Much faster, but approximate
```

**When to use what:**

- **Forward sampling**: Simple models, rare events, when you need exact samples
- **MCMC**: Complex models, when you can wait, when you need exact samples
- **Variational**: Large models, real-time constraints, when approximation is OK

### 4. Profile Before Optimizing

Aleator provides built-in profiling:

```rust
let mut exec = InstrumentedExecutor::new(thread_rng());

// Run your model
let trace = model.run(&mut exec)?;

// Check performance metrics
let metrics = exec.metrics();
println!("Samples per second: {}", metrics.samples_per_second);
println!("Memory usage: {} bytes", metrics.memory_usage);

// Identify bottlenecks
for (site, duration) in metrics.site_timings() {
    if duration > threshold {
        println!("Slow site: {} took {}ms", site, duration.as_millis());
    }
}
```

Common bottlenecks:

- **Expensive distributions**: Complex PDFs, numerical integration
- **Large traces**: Too many sample sites
- **String operations**: Address generation and lookup
- **Memory allocation**: Creating/destroying many objects

## Scaling to Large Problems

### Parallel Inference

The easiest speedup is parallel MCMC chains:

```rust
use rayon::prelude::*;

fn parallel_mcmc(model: &MyModel, num_chains: usize, samples_per_chain: usize)
    -> Vec<Trace> {

    (0..num_chains)
        .into_par_iter()
        .flat_map(|chain_id| {
            let mut rng = thread_rng();
            rng.set_seed(chain_id as u64);  // Different seed per chain

            let mut mcmc = MetropolisHastings::new(rng);
            mcmc.infer(model, samples_per_chain).unwrap()
        })
        .collect()
}

// 4 chains in parallel ≈ 4x speedup (if you have 4 cores)
let samples = parallel_mcmc(&model, 4, 2500);  // Total: 10,000 samples
```

### Mini-batch Processing

For large datasets, process chunks instead of individual observations:

```rust
struct MiniBatchModel {
    data_chunks: Vec<Vec<f64>>,
    total_data_size: usize,
}

impl<R: Rng> Program<R> for MiniBatchModel {
    fn run(&self, rng: &mut R) -> Result<Trace, ProgramError> {
        let mut exec = Executor::new(rng);

        let mu = exec.sample("mu", &Normal::new(0.0, 1.0)?)?;
        let sigma = exec.sample("sigma", &HalfNormal::new(1.0)?)?;

        // Process one random chunk (mini-batch)
        let chunk_idx = rng.gen_range(0..self.data_chunks.len());
        let chunk = &self.data_chunks[chunk_idx];

        // Scale likelihood by total data size / chunk size
        let scaling_factor = self.total_data_size as f64 / chunk.len() as f64;

        for (i, &obs) in chunk.iter().enumerate() {
            let log_likelihood = Normal::new(mu, sigma)?.log_prob(&obs);
            exec.observe(
                &format!("obs_{}", i),
                &LogLikelihood::new(log_likelihood * scaling_factor)?,
                ()
            )?;
        }

        Ok(exec.trace())
    }
}
```

This technique, called stochastic variational inference, processes random subsets of data to approximate the full dataset likelihood.

### Model Compression

For real-time applications, compress your models:

```rust
// Full model: High accuracy, slow
struct FullModel {
    parameters: Vec<f64>,  // 1000 parameters
}

// Compressed model: Lower accuracy, fast
struct CompressedModel {
    essential_parameters: Vec<f64>,  // 50 most important parameters
    default_values: HashMap<String, f64>,  // Defaults for others
}

impl CompressedModel {
    fn from_full_model(full: &FullModel) -> Self {
        // Use techniques like:
        // - Principal component analysis
        // - Sparsity (set small parameters to zero)
        // - Quantization (round parameters to nearest 0.1)
        unimplemented!("Model compression")
    }
}
```

## Real-World Performance Examples

### A/B Testing: Fast Enough for Production

```rust
// Simple A/B test model
struct ABTest {
    conversions_a: usize,
    trials_a: usize,
    conversions_b: usize,
    trials_b: usize,
}

// Performance: ~1ms for inference
// Good enough for real-time experimentation platforms
```

### Climate Modeling: Needs Serious Hardware

```rust
// Climate model with 10,000 parameters
struct ClimateModel {
    spatial_grid: [[[f64; 100]; 100]; 50],  // 3D grid
    time_steps: 1000,
    uncertain_physics: Vec<f64>,
}

// Performance: ~hours for inference
// Requires HPC clusters, not laptops
```

### Financial Risk: Latency Matters

```rust
// Portfolio risk model
struct PortfolioRisk {
    assets: Vec<Asset>,      // 100 assets
    correlations: Matrix,    // 100x100 correlation matrix
    scenarios: Vec<Scenario>, // 1000 economic scenarios
}

// Performance: <100ms for risk calculation
// Fast enough for trading applications
```

## The Performance vs. Accuracy Trade-off

Every optimization involves compromises:

| Technique             | Speed Gain   | Accuracy Loss | When to Use                |
| --------------------- | ------------ | ------------- | -------------------------- |
| Fewer samples         | 10x          | Medium        | Prototyping                |
| Variational inference | 100x         | Low           | Production systems         |
| Model compression     | 50x          | High          | Real-time applications     |
| Parallel chains       | 4x (4 cores) | None          | Always (if you have cores) |
| Mini-batches          | 20x          | Low           | Large datasets             |

## Common Performance Mistakes

### Mistake 1: Over-parameterization

```rust
// Bad: 1000 parameters for 100 data points
for i in 0..100 {
    for j in 0..10 {
        let param = exec.sample(&format!("param_{}_{}", i, j), dist)?;
    }
}

// Good: Share parameters across groups
let global_params = sample_global_params(&mut exec)?;
for i in 0..100 {
    apply_global_params(&global_params, &data[i]);
}
```

### Mistake 2: Ignoring Conjugacy

```rust
// Slow: Non-conjugate prior
let p = exec.sample("p", &Beta::new(2.3, 7.8)?)?;  // Weird hyperparameters
exec.observe("successes", &Binomial::new(n, p)?, k)?;

// Fast: Conjugate prior (has analytical solution!)
let p = exec.sample("p", &Beta::new(1.0, 1.0)?)?;  // Uniform prior
exec.observe("successes", &Binomial::new(n, p)?, k)?;
// Beta-Binomial conjugacy means faster inference
```

### Mistake 3: String-heavy Addressing

```rust
// Slow: Complex string operations
for i in 0..1000 {
    for j in 0..1000 {
        let addr = format!("very_long_descriptive_parameter_name_group_{}_individual_{}_parameter", i, j);
        exec.sample(&addr, dist)?;
    }
}

// Fast: Simple addressing
for i in 0..1000 {
    for j in 0..1000 {
        let addr = format!("p_{}", i * 1000 + j);  // Simpler string
        exec.sample(&addr, dist)?;
    }
}
```

## Future Performance Improvements

### GPU Acceleration (Coming)

```rust
// Future: GPU-accelerated sampling
let gpu_sampler = GPUSampler::new()?;
let samples = gpu_sampler.parallel_chains(&model, 1000)?;  // 1000 chains in parallel
```

### Automatic Optimization (Research)

```rust
// Future: Compiler optimizations
#[optimize_for_speed]  // Hypothetical attribute
struct FastModel {
    // Compiler automatically:
    // - Vectorizes operations
    // - Eliminates redundant sampling
    // - Chooses optimal inference algorithm
}
```

### Quantum Advantage (Speculative)

For specific problems involving quantum systems, quantum computers might provide exponential speedups. But don't hold your breath—classical optimization has more immediate impact.

## The Bottom Line

Aleator won't make your probabilistic programs as fast as deterministic ones. That's impossible. But it can make them fast enough for real applications by:

1. **Efficient trace management**: O(1) site lookup, minimal memory overhead
2. **Algorithm flexibility**: Choose the right tool for your problem
3. **Parallelization support**: Scale across cores naturally
4. **Performance monitoring**: Find bottlenecks before they find you

The key insight: Don't try to make everything fast. Make the right things fast enough.

**Rules of thumb:**

- <10 parameters: Anything works
- 10-100 parameters: Use MCMC, tune carefully
- 100-1000 parameters: Consider variational inference
- 1000+ parameters: You need specialized techniques

**Remember:** The goal isn't maximum speed—it's reliable uncertainty quantification at acceptable cost. Sometimes "slow" computation that gives you confidence intervals is better than "fast" computation that leaves you guessing.

When someone asks "Is probabilistic programming fast enough for production?" the answer is: "For which production system?" A web recommendation engine? Maybe not. A climate risk assessment? Absolutely.
