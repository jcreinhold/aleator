# Migrating from Stan to Aleator

This guide helps Stan users transition to Aleator, showing equivalent patterns and highlighting key differences.

## Key Differences

### Philosophy

| Stan                      | Aleator                             |
| ------------------------- | ----------------------------------- |
| Domain-specific language  | Rust library                        |
| Gradient-based (HMC/NUTS) | Gradient-free (Metropolis-Hastings) |
| Tensor-oriented           | Scalar-first                        |
| Compilation step          | Direct execution                    |

### Performance

- **Stan**: Excellent for complex hierarchical models with HMC
- **Aleator**: Faster startup, better for real-time decisions and simpler models

## Common Patterns

### Basic Model Definition

**Stan:**

```stan
data {
  int<lower=0> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 10);
  sigma ~ exponential(1);
  y ~ normal(mu, sigma);
}
```

**Aleator:**

```rust
use aleator::metropolis_hastings::{MCMCConfig, MetropolisHastings};
use aleator::prelude::*;

fn gaussian_model(y: &[f64]) -> impl Fn(&mut MCMCContext) -> Result<(), ContextError> {
    let y = y.to_vec();
    move |ctx| {
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        let sigma = ctx.sample("sigma", &exponential(1.0))?;

        for (i, &yi) in y.iter().enumerate() {
            ctx.observe(("y", i), &normal(mu, sigma), yi)?;
        }
        Ok(())
    }
}
```

### Hierarchical Models

**Stan:**

```stan
parameters {
  real mu_global;
  real<lower=0> tau;
  vector[J] theta;
}
model {
  mu_global ~ normal(0, 5);
  tau ~ cauchy(0, 2.5);
  theta ~ normal(mu_global, tau);

  for (j in 1:J) {
    y[j] ~ normal(theta[j], sigma[j]);
  }
}
```

**Aleator:**

```rust
fn hierarchical_model(
    y: &[Vec<f64>],
    sigma: &[f64],
) -> impl Fn(&mut MCMCContext) -> Result<(), ContextError> {
    let y = y.to_vec();
    let sigma = sigma.to_vec();

    move |ctx| {
        let mu_global = ctx.sample("mu_global", &normal(0.0, 5.0))?;
        let tau = ctx.sample("tau", &gamma(1.0, 1.0))?; // Note: no Cauchy yet

        for (j, y_group) in y.iter().enumerate() {
            let theta = ctx.sample(("theta", j), &normal(mu_global, tau))?;

            for (i, &y_ij) in y_group.iter().enumerate() {
                ctx.observe(("y", j, i), &normal(theta, sigma[j]), y_ij)?;
            }
        }
        Ok(())
    }
}
```

### Running Inference

**Stan:**

```r
fit <- stan(model_code = stan_code, data = list(N = N, y = y))
```

**Aleator:**

```rust
let config = MCMCConfig::new()
    .with_chains(4)
    .with_warmup(1000)
    .with_samples(2000);

let sampler = MetropolisHastings::new(gaussian_model(&y), config)?;
let result = sampler.run()?;
```

## Diagnostics Comparison

### Convergence Checking

**Stan:**

```r
print(fit)  # Shows Rhat, n_eff, etc.
```

**Aleator:**

```rust
println!("R-hat: {:.3}", result.rhat("mu"));
println!("ESS: {:.0}", result.ess("mu"));
println!("Mean: {:.3} ± {:.3}", result.mean("mu"), result.std("mu"));
```

### Trace Plots

**Stan:**

```r
traceplot(fit)
```

**Aleator:**

```rust
// Export samples for plotting
let samples = result.get_parameter_samples("mu");
// Use your favorite Rust plotting library
```

## When to Use Each

### Use Stan When:

- Complex hierarchical models with many parameters
- Need gradient-based samplers (HMC/NUTS)
- Model development and research
- Have time for compilation

### Use Aleator When:

- Real-time decision making
- Simple to moderate models
- Need fast startup times
- Want to embed in production Rust services

## Migration Checklist

1. **Identify gradient requirements**: Aleator doesn't support HMC
2. **Check distribution support**: Some distributions may differ
3. **Convert data structures**: Aleator uses Rust types
4. **Update diagnostics**: Different convergence metrics
5. **Benchmark performance**: Compare for your use case

## Example: Production Service

Here's how a Stan model for request latency might look in production with Aleator:

```rust
use aleator::prelude::*;

struct LatencyModel {
    baseline_mean: f64,
    baseline_std: f64,
}

impl LatencyModel {
    fn should_alert(&self, recent_latencies: &[f64]) -> bool {
        let mut rng = new_rng();

        // Quick anomaly check without MCMC
        let expected = normal(self.baseline_mean, self.baseline_std);

        recent_latencies
            .iter()
            .map(|&latency| expected.log_prob(latency))
            .any(|log_p| log_p < -6.0) // 3+ std devs
    }
}
```

This runs in microseconds rather than the seconds Stan might take to compile and run.
