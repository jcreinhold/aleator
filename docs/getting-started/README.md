# Getting Started with Aleator

Welcome! This section will help you get up and running with Aleator.

## Quick Start

### Installation

Add Aleator to your `Cargo.toml`:

```toml
[dependencies]
aleator = "0.1"
```

### Your First Model

```rust
use aleator::prelude::*;
use aleator::inference::{metropolis_hastings, MHConfig};

fn linear_model(ctx: &mut Context) -> Result<(), ContextError> {
    // Prior on parameters
    let slope = ctx.sample("slope", &normal(0.0, 10.0))?;
    let intercept = ctx.sample("intercept", &normal(0.0, 10.0))?;

    // Observe data
    ctx.observe("y1", &normal(slope * 1.0 + intercept, 1.0), 2.5)?;
    ctx.observe("y2", &normal(slope * 2.0 + intercept, 1.0), 5.0)?;

    Ok(())
}

// Run inference
let config = MHConfig::new()
    .with_samples(10_000)
    .with_warmup(1_000);
let result = metropolis_hastings(linear_model, config)?;

println!("Slope: {} ± {}", result.mean("slope"), result.std("slope"));
```

## Example Applications

Explore real engineering use cases in `aleator/examples/`:

- **retry_strategy.rs** - Intelligent retry decisions using expected value
- **anomaly_detection.rs** - Production metric anomaly detection  
- **ab_testing.rs** - Bayesian A/B test analysis
- **sensor_calibration.rs** - Sensor drift and calibration modeling
- **service_reliability.rs** - Circuit breakers and SLA calculations

## Learning Path

1. **Read this page** - Get the basics down
2. **Run the examples** - Learn by doing with real engineering problems
3. **Understand concepts** - Deep dive in [Concepts](../concepts/)
4. **Build your own** - Apply to your specific use cases

## Next Steps

- Need conceptual background? Visit [Concepts](../concepts/)
- Ready for advanced topics? Check out [Guides](../guides/)
- Want technical details? See [Reference](../reference/)
