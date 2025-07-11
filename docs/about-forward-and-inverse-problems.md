# About Forward and Inverse Problems

## The Mystery of the Broken Printer

Imagine you're debugging a 3D printer that's producing warped parts. You have two ways to approach this:

**Forward Problem**: "If the nozzle temperature is 210°C and the bed is at 60°C, what shape will I get?"

**Inverse Problem**: "I got this warped mess. What temperature settings caused it?"

One direction is easy (forward), the other is hard (inverse). This asymmetry appears everywhere in science and engineering, and it's at the heart of probabilistic programming.

## Act I: The Forward Problem (Cause → Effect)

### The Easy Direction

Forward problems follow causality. You know the inputs, you compute the outputs. It's like following a recipe:

```rust
// Forward: Known parameters → Predicted observations
let mut exec = Executor::new(thread_rng());

// We know these parameters
let nozzle_temp = 210.0;
let bed_temp = 60.0;
let flow_rate = 1.2;

// Predict the print quality
let quality = nozzle_temp * 0.5 - bed_temp * 0.3 + flow_rate * 20.0;
let observed_quality = exec.sample("quality", &Normal::new(quality, 5.0)?)?;
```

This is straightforward because:

- Each input produces one output
- Small changes in inputs → small changes in outputs
- We can run it as many times as we want
- It's embarrassingly parallel

### Why Forward Problems Matter

Forward problems are your simulation engine. They encode your understanding of how the world works:

```rust
// A more realistic 3D printer model
fn simulate_print(params: &PrinterParams) -> Result<PrintQuality, Error> {
    let mut exec = Executor::new(thread_rng());

    // Temperature affects material flow
    let viscosity = exec.sample(
        "viscosity",
        &Normal::new(300.0 / params.nozzle_temp, 0.1)?
    )?;

    // Bed adhesion depends on temperature difference
    let adhesion = exec.sample(
        "adhesion",
        &Beta::new(params.bed_temp / 100.0, 2.0)?
    )?;

    // Layer bonding depends on flow rate
    let bonding = exec.sample(
        "bonding",
        &Normal::new(params.flow_rate * adhesion, 0.2)?
    )?;

    // Overall quality combines all factors
    let quality = viscosity * adhesion * bonding;
    Ok(PrintQuality { score: quality })
}
```

### The Hidden Complexity

Even "easy" forward problems have subtleties:

**Numerical Stability**: What happens when parameters hit extreme values?

**Random Variation**: Real systems have noise. How much?

**Model Fidelity**: How detailed should your model be?

The art is balancing realism with computational cost.

## Act II: The Inverse Problem (Effect → Cause)

### The Hard Direction

Now the printer produced a failed print. Can you figure out what went wrong?

This is an inverse problem: reasoning backward from effects to causes. It's fundamentally harder because:

1. **Multiple causes**: Many parameter combinations could produce the same bad print
2. **Noise obscures signal**: Measurement errors hide the true relationship
3. **Information loss**: The print doesn't record its printing temperature

### Your First Inverse Problem

Let's solve a simple inverse problem: inferring printer settings from print quality measurements:

```rust
struct PrinterCalibration {
    observed_qualities: Vec<f64>,
}

impl<R: Rng> Program<R> for PrinterCalibration {
    fn run(&self, rng: &mut R) -> Result<Trace, ProgramError> {
        let mut exec = Executor::new(rng);

        // Prior beliefs about printer settings
        let nozzle_temp = exec.sample("nozzle_temp", &Normal::new(200.0, 20.0)?)?;
        let bed_temp = exec.sample("bed_temp", &Normal::new(60.0, 10.0)?)?;
        let flow_rate = exec.sample("flow_rate", &Normal::new(1.0, 0.2)?)?;

        // Forward model: how settings affect quality
        for (i, &observed) in self.observed_qualities.iter().enumerate() {
            let predicted = nozzle_temp * 0.5 - bed_temp * 0.3 + flow_rate * 20.0;
            exec.observe(
                &format!("quality_{}", i),
                &Normal::new(predicted, 5.0)?,
                observed
            )?;
        }

        Ok(exec.trace())
    }
}
```

### The Rejection Sampling Struggle

The simplest approach—guess and check—quickly becomes impractical:

```rust
// This might work for simple problems...
let mut good_guesses = Vec::new();
for _ in 0..1_000_000 {
    let guess = generate_random_parameters();
    let simulated = simulate_with_parameters(guess);
    if close_enough(simulated, observed) {
        good_guesses.push(guess);
    }
}

// But success rate drops exponentially with complexity!
// 2 parameters: 10% acceptance
// 5 parameters: 0.1% acceptance
// 10 parameters: 0.000001% acceptance
```

This is why we need smarter algorithms.

## Act III: The Dance Between Forward and Inverse

### They're Two Sides of the Same Coin

Every inverse problem contains a forward problem:

```rust
// The complete loop
fn calibrate_printer(observations: Vec<PrintQuality>) -> CalibrationResult {
    // Define the inverse problem
    let model = PrinterCalibration { observed_qualities: observations };

    // Run inference (this calls the forward model repeatedly)
    let mut inference = ForwardSampler::new();
    let posterior_samples = inference.infer(&model, 1000)?;

    // Extract likely parameter values
    let nozzle_temps: Vec<f64> = posterior_samples.iter()
        .map(|trace| trace.get_value("nozzle_temp").unwrap())
        .collect();

    CalibrationResult {
        nozzle_temp: mean(&nozzle_temps),
        uncertainty: std_dev(&nozzle_temps),
    }
}
```

### Why This Dance Matters

The forward-inverse relationship reveals deep truths about your problem:

**Identifiability**: Can you actually infer this parameter from that data?

```rust
// This parameter affects predictions strongly - easy to infer
let important_param = exec.sample("important", &Normal::new(0.0, 1.0)?)?;
let output = important_param * 10.0;  // Strong effect

// This parameter barely affects predictions - hard to infer
let unimportant_param = exec.sample("unimportant", &Normal::new(0.0, 1.0)?)?;
let output2 = output + unimportant_param * 0.0001;  // Weak effect
```

**Information Content**: How much data do you need?

```rust
// With one observation, huge uncertainty
calibrate_with_n_observations(1)   // ±50°C uncertainty

// With more observations, uncertainty shrinks
calibrate_with_n_observations(10)  // ±10°C uncertainty
calibrate_with_n_observations(100) // ±3°C uncertainty
```

## Real-World Applications

### Medical Imaging: Seeing Inside

**Forward**: Given tissue properties, what X-ray image would we see?
**Inverse**: Given an X-ray, what are the tissue properties?

```rust
// Simplified CT scan model
struct CTScan {
    measurements: Array2<f64>,  // X-ray intensity at each angle/position
}

impl<R: Rng> Program<R> for CTScan {
    fn run(&self, rng: &mut R) -> Result<Trace, ProgramError> {
        let mut exec = Executor::new(rng);

        // Infer tissue density at each voxel (inverse problem)
        let mut tissue_density = Array2::zeros((100, 100));
        for i in 0..100 {
            for j in 0..100 {
                tissue_density[[i, j]] = exec.sample(
                    &format!("density_{}_{}", i, j),
                    &Normal::new(1.0, 0.3)?  // Prior: soft tissue
                )?;
            }
        }

        // Forward model: how tissue creates X-ray shadows
        let predicted_measurements = radon_transform(&tissue_density);

        // Compare with actual measurements
        for ((i, j), &measured) in self.measurements.indexed_iter() {
            exec.observe(&format!("ray_{}_{}", i, j),
                        &Normal::new(predicted_measurements[[i, j]], 0.1)?,
                        measured)?;
        }

        Ok(exec.trace())
    }
}
```

### Climate Science: From Ice Cores to Temperature

**Forward**: Given historical temperatures, what would ice cores show?
**Inverse**: Given ice core data, what were historical temperatures?

The challenge: ice cores integrate temperature over decades, losing fine detail.

### Seismology: Earthquake Location

**Forward**: Given an earthquake location, when would sensors detect it?
**Inverse**: Given sensor timings, where was the earthquake?

This inverse problem is solved thousands of times daily worldwide.

## Techniques for Tackling Inverse Problems

### When Forward Sampling Works

Use it when:

- Your prior is close to the posterior
- You have few parameters
- You need guaranteed correct samples

```rust
let sampler = ForwardSampler::new();
let samples = sampler.infer(&model, 1000)?;  // Simple but sometimes slow
```

### When You Need MCMC

Use it when:

- Forward sampling acceptance rate < 1%
- You have many parameters
- You can wait for convergence

```rust
let mcmc = MetropolisHastings::new()
    .with_step_size(0.1)
    .with_warmup(1000);
let samples = mcmc.infer(&model, 10000)?;  // More efficient for hard problems
```

### When You Need Speed

Variational inference trades accuracy for speed:

```rust
let vi = VariationalInference::new()
    .with_normal_approximation();
let approximate_posterior = vi.fit(&model)?;  // Fast but approximate
```

## The Art of Problem Formulation

### Start with the Forward Model

Always start by understanding your forward model:

1. What parameters control the system?
2. How do parameters affect observations?
3. What noise corrupts observations?

### Design for Identifiability

Make your inverse problem solvable:

```rust
// Bad: Parameters are interchangeable
let a = exec.sample("a", &Normal::new(0.0, 1.0)?)?;
let b = exec.sample("b", &Normal::new(0.0, 1.0)?)?;
let output = a + b;  // Can't distinguish a from b!

// Good: Parameters have distinct effects
let scale = exec.sample("scale", &Normal::new(1.0, 0.2)?)?;
let shift = exec.sample("shift", &Normal::new(0.0, 1.0)?)?;
let output = scale * input + shift;  // Can identify both
```

### Validate Your Solution

Always check that your inverse problem solution makes sense:

```rust
// 1. Parameter recovery test
let true_params = Parameters { temp: 200.0, flow: 1.2 };
let synthetic_data = forward_model(&true_params);
let recovered = inverse_problem(&synthetic_data);
assert!((recovered.temp - true_params.temp).abs() < 5.0);

// 2. Posterior predictive check
let posterior_predictions = forward_model(&recovered);
plot_comparison(synthetic_data, posterior_predictions);

// 3. Cross-validation
let (train, test) = split_data(observations);
let params = inverse_problem(&train);
let predictions = forward_model(&params);
let error = compute_error(predictions, test);
```

## Common Pitfalls and Solutions

### Pitfall: Unidentifiable Parameters

**Problem**: Multiple parameter sets explain the data equally well.

**Solution**: Add more informative observations or stronger priors.

### Pitfall: Computational Explosion

**Problem**: Inverse problem takes forever to solve.

**Solution**: Simplify the forward model or use approximate inference.

### Pitfall: Overconfident Inferences

**Problem**: Posterior seems too narrow given data quality.

**Solution**: Check your noise model—you might be underestimating uncertainty.

## The Power of the Framework

Understanding forward and inverse problems gives you a superpower: you can turn any scientific question into a computational problem.

**Have a theory?** Express it as a forward model.
**Have data?** Solve the inverse problem to test your theory.
**Need predictions?** Use the posterior to run the forward model.

This framework unifies:

- Parameter estimation
- Model comparison
- Prediction with uncertainty
- Experimental design

It's not just about the math—it's about turning curiosity into code, and code into understanding.

## Next Steps

1. **Practice with toy problems**: Start with linear regression where you know the answer

2. **Graduate to real applications**: Try the examples in examples/inverse_problems/

3. **Profile your forward model**: If it's slow, your inverse problem will be painful

4. **Experiment with algorithms**: Different problems need different inference approaches

5. **Always validate**: Check your inverse solutions with synthetic data

Remember: every inverse problem tells a story of hidden causes revealed through patient computation. What story will you uncover?
