# Getting Started with Aleator

Probabilistic programming for real engineering problems - no tensors, just fast f64 operations.

## Quick Start

### Installation

Add Aleator to your `Cargo.toml`:

```toml
[dependencies]
aleator = "0.1"
```

### Your First Decision: Should I Retry?

Let's solve a real problem - deciding whether to retry a failed request:

```rust
use aleator::prelude::*;

// How likely is this service to succeed if we retry?
fn should_retry(recent_successes: usize, recent_attempts: usize) -> bool {
    let mut rng = new_rng();

    // Model the service's success rate
    let success_rate = beta(
        recent_successes as f64 + 1.0,     // Prior: at least one success
        (recent_attempts - recent_successes) as f64 + 1.0  // Prior: at least one failure
    );

    // Sample our belief about the success rate
    let estimated_rate = success_rate.sample(&mut rng);

    // Retry if we think success is likely enough
    estimated_rate > 0.3  // 30% threshold
}

// Usage
if should_retry(7, 10) {  // 7 successes in last 10 attempts
    // Retry the request
}
```

### From Simple to Sophisticated

Now let's use MCMC to analyze a biased coin:

```rust
use aleator::prelude::*;
use aleator::metropolis_hastings::{MetropolisHastings, MCMCConfig};

fn coin_bias(ctx: &mut MCMCContext) -> Result<(), ContextError> {
    // Prior: slightly biased toward fair coins
    let bias = ctx.sample("bias", &beta(2.0, 2.0))?;

    // We observed 7 heads in 10 flips
    for i in 0..7 {
        ctx.observe(("heads", i), &bernoulli(bias), 1.0)?;
    }
    for i in 0..3 {
        ctx.observe(("tails", i), &bernoulli(bias), 0.0)?;
    }

    Ok(())
}

// Run inference
let config = MCMCConfig::new()
    .with_samples(5_000)
    .with_chains(4);  // Parallel chains for diagnostics

let sampler = MetropolisHastings::new(coin_bias, config)?;
let result = sampler.run()?;

println!("Estimated bias: {:.3} ± {:.3}",
         result.mean("bias"),
         result.std("bias"));
println!("R-hat: {:.3}", result.rhat("bias"));  // Should be < 1.01
```

## Example Applications

Explore real engineering use cases in `aleator/examples/`:

- **retry_strategy.rs** - Intelligent retry decisions using expected value
- **anomaly_detection.rs** - Production metric anomaly detection
- **ab_testing.rs** - Bayesian A/B test analysis
- **sensor_calibration.rs** - Sensor drift and calibration modeling
- **service_reliability.rs** - Circuit breakers and SLA calculations
- **hardware_aware_race_detection.rs** - Advanced SMC for race condition detection

## Tutorials

For step-by-step learning, see our [Tutorials](../tutorials/):

- [Your First Probabilistic Decision](../tutorials/01-first-decision.md)
- [Analyzing A/B Tests](../tutorials/02-ab-testing.md)
- [Anomaly Detection](../tutorials/03-anomaly-detection.md)
- [Service Reliability](../tutorials/04-service-reliability.md)

## Learning Path

1. **Read this page** - Get the basics down
2. **Run the examples** - Learn by doing with real engineering problems
3. **Understand concepts** - Deep dive in [Concepts](../concepts/)
4. **Build your own** - Apply to your specific use cases

## Next Steps

- Need conceptual background? Visit [Concepts](../concepts/)
- Ready for advanced topics? Check out [Guides](../guides/)
- Want technical details? See [Reference](../reference/)
