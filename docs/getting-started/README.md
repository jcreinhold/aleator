# Getting Started with Aleator

Welcome! This section will help you get up and running with Aleator.

## Quick Start

### Installation

Add Aleator to your `Cargo.toml`:

```toml
[dependencies]
aleator = "0.1"
aleator-core = "0.1"
```

### Your First Model

```rust
use aleator::{Context, normal, infer, InferenceConfig};
use aleator_core::backend::SimpleBackend;

fn linear_model(ctx: &mut Context<SimpleBackend>) -> Result<()> {
    // Prior on parameters
    let slope = ctx.sample("slope", &normal(0.0, 10.0))?;
    let intercept = ctx.sample("intercept", &normal(0.0, 10.0))?;

    // Observe data
    ctx.observe("y1", &normal(slope * 1.0 + intercept, 1.0), 2.5)?;
    ctx.observe("y2", &normal(slope * 2.0 + intercept, 1.0), 5.0)?;

    Ok(())
}

// Run inference
let config = InferenceConfig::new(10_000);
let result = infer(linear_model, config)?;

println!("Slope: {} ± {}", result.mean("slope"), result.std("slope"));
```

## Available Tutorials

### [Tutorials](tutorials.md)

Step-by-step tutorials covering:

- Weather prediction model
- Uncertainty modeling
- Linear regression with uncertainty

## Learning Path

1. **Read this page** - Get the basics down
2. **Try the tutorials** - Learn by doing
3. **Explore examples** - See real-world usage in `aleator/examples/`
4. **Understand concepts** - Deep dive in [Concepts](../concepts/)

## Next Steps

- Need conceptual background? Visit [Concepts](../concepts/)
- Ready for advanced topics? Check out [Guides](../guides/)
- Want technical details? See [Reference](../reference/)
