# Tutorial 2: Analyzing A/B Tests

In this tutorial, you'll learn how to use Bayesian inference to analyze A/B test results. By the end, you'll be able to make data-driven decisions with confidence intervals.

## What We're Building

A system that analyzes conversion rates from an A/B test and tells you:

- Which variant is likely better
- How confident we should be in the result
- Whether to continue testing or declare a winner

## Step 1: Model Conversion Rates

Start with the basic model:

```rust
use aleator::prelude::*;

// A/B test data
struct ABTestData {
    clicks_a: u32,
    views_a: u32,
    clicks_b: u32,
    views_b: u32,
}

fn analyze_simple(data: &ABTestData) {
    let mut rng = new_rng();

    // Model each variant's conversion rate
    let rate_a = beta(
        data.clicks_a as f64 + 1.0,
        (data.views_a - data.clicks_a) as f64 + 1.0,
    );

    let rate_b = beta(
        data.clicks_b as f64 + 1.0,
        (data.views_b - data.clicks_b) as f64 + 1.0,
    );

    // Sample to estimate probability B is better
    let mut b_wins = 0;
    for _ in 0..10_000 {
        if rate_b.sample(&mut rng) > rate_a.sample(&mut rng) {
            b_wins += 1;
        }
    }

    let prob_b_better = b_wins as f64 / 10_000.0;
    println!("Probability B is better: {:.1%}", prob_b_better);
}

fn main() {
    let data = ABTestData {
        clicks_a: 120,
        views_a: 1000,
        clicks_b: 145,
        views_b: 1000,
    };

    analyze_simple(&data);
}
```

## Step 2: Add Confidence Intervals

Understand the uncertainty in your estimates:

```rust
use aleator::prelude::*;

fn analyze_with_intervals(data: &ABTestData) -> ABTestResult {
    let mut rng = new_rng();

    let rate_a = beta(
        data.clicks_a as f64 + 1.0,
        (data.views_a - data.clicks_a) as f64 + 1.0,
    );

    let rate_b = beta(
        data.clicks_b as f64 + 1.0,
        (data.views_b - data.clicks_b) as f64 + 1.0,
    );

    // Sample many times
    let n_samples = 100_000;
    let mut samples_a = Vec::with_capacity(n_samples);
    let mut samples_b = Vec::with_capacity(n_samples);
    let mut b_wins = 0;

    for _ in 0..n_samples {
        let a = rate_a.sample(&mut rng);
        let b = rate_b.sample(&mut rng);

        samples_a.push(a);
        samples_b.push(b);

        if b > a {
            b_wins += 1;
        }
    }

    // Calculate statistics
    samples_a.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples_b.sort_by(|a, b| a.partial_cmp(b).unwrap());

    ABTestResult {
        rate_a_mean: samples_a.iter().sum::<f64>() / n_samples as f64,
        rate_a_ci: (samples_a[2500], samples_a[97500]), // 95% CI
        rate_b_mean: samples_b.iter().sum::<f64>() / n_samples as f64,
        rate_b_ci: (samples_b[2500], samples_b[97500]),
        prob_b_better: b_wins as f64 / n_samples as f64,
    }
}

struct ABTestResult {
    rate_a_mean: f64,
    rate_a_ci: (f64, f64),
    rate_b_mean: f64,
    rate_b_ci: (f64, f64),
    prob_b_better: f64,
}
```

## Step 3: Make Business Decisions

Add decision logic based on your requirements:

```rust
fn make_decision(result: &ABTestResult, min_improvement: f64) -> Decision {
    // Calculate relative improvement
    let relative_improvement = (result.rate_b_mean - result.rate_a_mean) / result.rate_a_mean;

    // Decision criteria
    if result.prob_b_better > 0.95 && relative_improvement > min_improvement {
        Decision::DeclareWinner(Variant::B)
    } else if result.prob_b_better < 0.05 {
        Decision::DeclareWinner(Variant::A)
    } else if result.rate_a_ci.1 < result.rate_b_ci.0 {
        // B is definitely better (CIs don't overlap)
        Decision::DeclareWinner(Variant::B)
    } else {
        // Need more data
        let samples_needed = estimate_samples_needed(result);
        Decision::ContinueTesting(samples_needed)
    }
}

enum Decision {
    DeclareWinner(Variant),
    ContinueTesting(u32), // Additional samples needed
}

enum Variant {
    A,
    B,
}

fn estimate_samples_needed(result: &ABTestResult) -> u32 {
    // Simple heuristic: if close to decision boundary, need ~1000 more
    // In practice, use power analysis
    if result.prob_b_better > 0.8 || result.prob_b_better < 0.2 {
        1000
    } else {
        5000
    }
}
```

## Step 4: Full Analysis Pipeline

Put it all together with reporting:

```rust
use aleator::prelude::*;

fn full_ab_analysis(data: ABTestData) {
    println!("=== A/B Test Analysis ===\n");

    // Basic stats
    let rate_a = data.clicks_a as f64 / data.views_a as f64;
    let rate_b = data.clicks_b as f64 / data.views_b as f64;

    println!("Observed rates:");
    println!(
        "  Variant A: {:.2%} ({}/{})",
        rate_a, data.clicks_a, data.views_a
    );
    println!(
        "  Variant B: {:.2%} ({}/{})",
        rate_b, data.clicks_b, data.views_b
    );
    println!();

    // Bayesian analysis
    let result = analyze_with_intervals(&data);

    println!("Bayesian estimates:");
    println!(
        "  A: {:.2%} [{:.2%}, {:.2%}]",
        result.rate_a_mean, result.rate_a_ci.0, result.rate_a_ci.1
    );
    println!(
        "  B: {:.2%} [{:.2%}, {:.2%}]",
        result.rate_b_mean, result.rate_b_ci.0, result.rate_b_ci.1
    );
    println!();

    println!("Probability B is better: {:.1%}", result.prob_b_better);

    // Make decision
    let decision = make_decision(&result, 0.02); // 2% minimum improvement

    match decision {
        Decision::DeclareWinner(Variant::A) => {
            println!("\n✅ Declare A the winner!");
        }
        Decision::DeclareWinner(Variant::B) => {
            println!("\n✅ Declare B the winner!");
        }
        Decision::ContinueTesting(n) => {
            println!("\n⏳ Continue testing. Need ~{} more views per variant.", n);
        }
    }
}

fn main() {
    // Early in test
    full_ab_analysis(ABTestData {
        clicks_a: 12,
        views_a: 100,
        clicks_b: 15,
        views_b: 100,
    });

    println!("\n" + &"=".repeat(40) + "\n");

    // Later with more data
    full_ab_analysis(ABTestData {
        clicks_a: 120,
        views_a: 1000,
        clicks_b: 145,
        views_b: 1000,
    });
}
```

## What You Learned

✅ Modeled conversion rates with Beta distributions
✅ Calculated probability one variant is better
✅ Added confidence intervals to quantify uncertainty
✅ Made data-driven decisions with business constraints

## Extensions

- **Multiple variants**: Extend to A/B/C/... tests
- **Sequential testing**: Stop early when confident
- **Hierarchical modeling**: Account for user segments
- **Time effects**: Model day-of-week or seasonal patterns

## Troubleshooting

**Q: Why Beta distribution for rates?**
A: Beta is the conjugate prior for binomial data (clicks/no-clicks), making updates simple.

**Q: How do I choose the prior?**
A: Beta(1,1) is uniform (no prior belief). Beta(2,2) slightly favors rates near 50%.

**Q: What's a good confidence threshold?**
A: 95% is standard, but consider the cost of wrong decisions. Higher stakes need higher confidence.

Continue to [Tutorial 3: Anomaly Detection](03-anomaly-detection.md) →
