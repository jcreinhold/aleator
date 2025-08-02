# Tutorial 1: Your First Probabilistic Decision

In this tutorial, you'll build a smart retry mechanism that learns from past attempts. By the end, you'll understand how to use probability to make better engineering decisions.

## What We're Building

A function that decides whether to retry a failed HTTP request based on recent success rates.

## Step 1: Setup

Create a new Rust project:

```bash
cargo new smart-retry
cd smart-retry
```

Add Aleator to `Cargo.toml`:

```toml
[dependencies]
aleator = "0.1"
```

## Step 2: Model Success Rate

Create `src/main.rs`:

```rust
use aleator::prelude::*;

fn main() {
    // Recent history: 7 successes in 10 attempts
    let successes = 7;
    let attempts = 10;

    // Create a random number generator
    let mut rng = new_rng();

    // Model our belief about the service's success rate
    // Beta distribution is perfect for modeling probabilities
    let success_rate = beta(
        successes as f64 + 1.0, // Add 1 for prior
        (attempts - successes) as f64 + 1.0,
    );

    // Sample what we think the success rate might be
    let estimate = success_rate.sample(&mut rng);
    println!("Estimated success rate: {:.1%}", estimate);
}
```

Run it:

```bash
cargo run
```

You'll see something like: `Estimated success rate: 68.2%`

## Step 3: Make the Decision

Update the code to make retry decisions:

```rust
use aleator::prelude::*;

fn should_retry(successes: usize, attempts: usize) -> bool {
    let mut rng = new_rng();

    let success_rate = beta(successes as f64 + 1.0, (attempts - successes) as f64 + 1.0);

    let estimate = success_rate.sample(&mut rng);

    // Retry if we think success rate > 30%
    estimate > 0.3
}

fn main() {
    // Test different scenarios
    println!("High success rate (7/10): retry = {}", should_retry(7, 10));

    println!("Low success rate (1/10): retry = {}", should_retry(1, 10));

    println!("No data yet (0/0): retry = {}", should_retry(0, 0));
}
```

## Step 4: Add Cost-Benefit Analysis

Make smarter decisions by considering the cost of retrying:

```rust
use aleator::prelude::*;

fn should_retry_smart(
    successes: usize,
    attempts: usize,
    retry_cost: f64,
    success_value: f64,
) -> bool {
    let mut rng = new_rng();

    // Model success rate
    let success_rate = beta(successes as f64 + 1.0, (attempts - successes) as f64 + 1.0);

    // Sample many times to estimate expected value
    let mut total_value = 0.0;
    for _ in 0..1000 {
        let p = success_rate.sample(&mut rng);
        let expected_value = p * success_value - retry_cost;
        total_value += expected_value;
    }

    let average_value = total_value / 1000.0;

    // Retry if expected value is positive
    average_value > 0.0
}

fn main() {
    // Scenario: API call costs $0.01, successful call saves $0.10
    let retry_cost = 0.01;
    let success_value = 0.10;

    println!(
        "High success rate (7/10): retry = {}",
        should_retry_smart(7, 10, retry_cost, success_value)
    );

    println!(
        "Low success rate (1/10): retry = {}",
        should_retry_smart(1, 10, retry_cost, success_value)
    );
}
```

## Step 5: Track Uncertainty

See how confident we are in our estimates:

```rust
use aleator::prelude::*;

fn analyze_retry_confidence(successes: usize, attempts: usize) {
    let mut rng = new_rng();

    let success_rate = beta(successes as f64 + 1.0, (attempts - successes) as f64 + 1.0);

    // Sample many times to understand uncertainty
    let mut samples = Vec::new();
    for _ in 0..10_000 {
        samples.push(success_rate.sample(&mut rng));
    }

    // Calculate statistics
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = samples[5_000];
    let lower = samples[250]; // 2.5th percentile
    let upper = samples[9_750]; // 97.5th percentile

    println!(
        "Success rate estimate for {}/{} attempts:",
        successes, attempts
    );
    println!("  Median: {:.1%}", median);
    println!("  95% confidence interval: {:.1%} - {:.1%}", lower, upper);
}

fn main() {
    // Compare scenarios with different amounts of data
    analyze_retry_confidence(7, 10); // Some data
    analyze_retry_confidence(70, 100); // More data
    analyze_retry_confidence(700, 1000); // Lots of data
}
```

## What You Learned

✅ Used the Beta distribution to model probabilities
✅ Made decisions based on uncertain data
✅ Incorporated costs and benefits
✅ Quantified uncertainty in estimates

## Next Steps

- Try different threshold values (0.3, 0.5, 0.7)
- Add time-based weighting (recent attempts matter more)
- Model different types of failures separately

## Troubleshooting

**Q: Why Beta distribution?**
A: Beta is the natural choice for modeling probabilities (values between 0 and 1).

**Q: Why add 1 to successes and failures?**
A: This is a weak prior that prevents extreme estimates when data is limited.

**Q: My estimates vary each run!**
A: That's correct - we're sampling from a distribution. Use `new_rng_seeded(42)` for reproducible results.

Continue to [Tutorial 2: Analyzing A/B Tests](02-ab-testing.md) →
