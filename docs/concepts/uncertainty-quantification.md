# About Uncertainty Quantification

## The Weather App That Was Always Wrong

Remember the weather app that confidently told you "72°F" and then it was 58°F? The problem wasn't the prediction—it was the false certainty. A better app would say "72°F ± 8°F" and suddenly you'd know to bring a jacket.

That's uncertainty quantification (UQ): the art and science of knowing what you don't know. It's the difference between:

- "The server will handle 1000 requests/second" (overconfident)
- "The server will handle 1000 ± 200 requests/second" (honest)

In probabilistic programming, UQ turns vague doubts into precise uncertainties you can reason about.

## The Three Types of Uncertainty

### 1. Aleatory: The Dice Always Roll

Some uncertainty is irreducible—it's built into the universe. No amount of data makes dice predictable.

```rust
use aleator::{normal, Context};
use aleator_core::backend::NativeBackend;

// Manufacturing tolerances: parts vary even with perfect processes
let nominal_size = 10.0;  // mm
let manufacturing_tolerance = 0.05;  // mm standard deviation

let mut ctx = Context::<NativeBackend>::new();
let actual_size = ctx.sample(
    "part_size",
    &normal(nominal_size, manufacturing_tolerance)
)?;
```

This variation isn't a flaw—it's physics. Every manufacturing process has inherent randomness. UQ helps you design systems that work despite this randomness.

### 2. Epistemic: What We Don't Know Yet

Some uncertainty comes from ignorance. We don't know the exact failure rate of a new component, but we can learn it from data.

```rust
use aleator::{beta, normal};

// We're uncertain about the failure rate
let failure_rate = ctx.sample(
    "failure_rate",
    &beta(1.0, 1.0)  // Uniform prior: "we know nothing"
)?;

// Observe some components (approximated with normal)
let failures = 3;
let total_tested = 100;
let observed_rate = failures as f64 / total_tested as f64;
ctx.observe(
    "test_data",
    &normal(failure_rate, 0.01),  // Approximate binomial observation
    observed_rate
)?;

// Now our uncertainty about failure_rate has shrunk
```

Epistemic uncertainty decreases with data. After testing 1000 components, you know the failure rate pretty well. After testing 10, you don't.

### 3. Model: Are We Even Asking the Right Question?

The deepest uncertainty: is our model right? Should we use linear regression or something more complex?

```rust
enum DemandModel {
    Linear,      // demand = a * price + b
    Exponential, // demand = a * exp(-b * price)
    Threshold,   // demand drops sharply above threshold price
}

// Model uncertainty: which describes customer behavior?
```

This uncertainty is hardest to quantify because it questions our fundamental assumptions.

## Propagating Uncertainty: From Inputs to Outputs

### The Problem: Uncertainty Spreads

You're building a pricing model. You're uncertain about:

- Customer demand elasticity: -1.5 ± 0.3
- Competitor response: 0.8 ± 0.2
- Seasonal factors: 1.1 ± 0.15

How uncertain is your revenue forecast?

### The Solution: Monte Carlo Propagation

```rust
fn propagate_revenue_uncertainty(
    demand_samples: &[f64],
    competition_samples: &[f64],
    seasonal_samples: &[f64]
) -> Vec<f64> {
    let mut revenue_samples = Vec::new();

    // Each sample represents one possible reality
    for i in 0..demand_samples.len() {
        let demand = demand_samples[i];
        let competition = competition_samples[i];
        let seasonal = seasonal_samples[i];

        // Complex business logic here
        let base_revenue = 100_000.0;
        let revenue = base_revenue * demand * (1.0 - competition) * seasonal;

        revenue_samples.push(revenue);
    }

    revenue_samples
}

// Now we can quantify revenue uncertainty
let revenue_mean = mean(&revenue_samples);
let revenue_std = std_dev(&revenue_samples);
let revenue_95_interval = percentile_interval(&revenue_samples, 0.95);

println!("Expected revenue: ${:.0} ± ${:.0}", revenue_mean, revenue_std);
println!("95% confidence: ${:.0} to ${:.0}", revenue_95_interval.0, revenue_95_interval.1);
```

### The Insight: Nonlinear Amplification

Here's the kicker: uncertainty doesn't propagate linearly. Small input uncertainties can create large output uncertainties when:

```rust
// Uncertainty explodes near thresholds
let threshold = 100.0;
let value = exec.sample("value", &Normal::new(99.0, 2.0)?)?;
let output = if value > threshold { 1000.0 } else { 0.0 };
// Small uncertainty in value → huge uncertainty in output!

// Uncertainty compounds in products
let a = exec.sample("a", &Normal::new(10.0, 1.0)?)?;  // 10% uncertainty
let b = exec.sample("b", &Normal::new(10.0, 1.0)?)?;  // 10% uncertainty
let product = a * b;  // ~14% uncertainty (not 20%!)

// Uncertainty can cancel in sums
let x = exec.sample("x", &Normal::new(100.0, 10.0)?)?;
let y = exec.sample("y", &Normal::new(-100.0, 10.0)?)?;
let sum = x + y;  // Less uncertain than x or y alone!
```

## Practical UQ Techniques

### Credible Intervals: Your Uncertainty Brackets

A 95% credible interval tells you where a parameter probably lies:

```rust
fn compute_credible_interval(samples: &[f64]) -> (f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let lower_idx = (samples.len() as f64 * 0.025) as usize;
    let upper_idx = (samples.len() as f64 * 0.975) as usize;

    (sorted[lower_idx], sorted[upper_idx])
}

// Example: estimating server response time
let response_times = measure_response_times();
let interval = compute_credible_interval(&response_times);
println!("95% of requests complete in {:.1}-{:.1}ms", interval.0, interval.1);
```

### Prediction Intervals: Uncertainty About the Future

Prediction intervals include both parameter uncertainty AND future randomness:

```rust
// You're predicting tomorrow's sales
struct SalesModel {
    trend_uncertainty: f64, // We're unsure about the trend
    daily_variation: f64,   // Sales vary day-to-day regardless
}

fn predict_tomorrow_sales(model: &SalesModel, posterior_samples: &[f64]) -> (f64, f64) {
    let mut predictions = Vec::new();

    for &trend in posterior_samples {
        // Parameter uncertainty
        let expected_sales = 1000.0 + trend * 1.0; // tomorrow is day 1

        // Plus aleatory uncertainty
        let actual_sales = sample_normal(expected_sales, model.daily_variation);
        predictions.push(actual_sales);
    }

    compute_credible_interval(&predictions)
}
```

Prediction intervals are wider than credible intervals because they include "what might happen" not just "what we know."

### Value of Information: Should You Gather More Data?

Sometimes uncertainty is expensive. Should you pay for more data?

```rust
fn value_of_information(current_uncertainty: f64, decision_threshold: f64) -> f64 {
    // If we're very uncertain near a critical threshold,
    // more data is valuable
    let distance_to_threshold = (current_best_estimate - decision_threshold).abs();
    let relative_uncertainty = current_uncertainty / distance_to_threshold;

    if relative_uncertainty > 0.5 {
        // High value: uncertainty might change our decision
        return HIGH_VALUE;
    } else {
        // Low value: we're confident enough already
        return LOW_VALUE;
    }
}

// Example: Should we do more testing before product launch?
let quality_estimate = 0.92;  // 92% pass rate
let quality_uncertainty = 0.05;  // ±5%
let launch_threshold = 0.90;  // Need 90% to launch

let voi = value_of_information(quality_uncertainty, launch_threshold);
// Low VoI: we're already confident we're above threshold
```

## UQ in Action: Real-World Examples

### Load Testing with Honest Uncertainty

Traditional load test: "System handles 10,000 requests/second"

Better load test with UQ:

```rust
struct LoadTestResult {
    throughput_samples: Vec<f64>,
    latency_samples: Vec<f64>,
    error_rate_samples: Vec<f64>,
}

impl LoadTestResult {
    fn summarize(&self) -> LoadTestSummary {
        LoadTestSummary {
            throughput: QuantifiedValue {
                mean: mean(&self.throughput_samples),
                std_dev: std_dev(&self.throughput_samples),
                percentile_95: percentile(&self.throughput_samples, 0.95),
            },
            latency: QuantifiedValue {
                mean: mean(&self.latency_samples),
                std_dev: std_dev(&self.latency_samples),
                percentile_95: percentile(&self.latency_samples, 0.95),
            },
            error_rate: QuantifiedValue {
                mean: mean(&self.error_rate_samples),
                std_dev: std_dev(&self.error_rate_samples),
                percentile_95: percentile(&self.error_rate_samples, 0.95),
            },
        }
    }
}

// Report: "System handles 10,000 ± 500 req/s with 95% confidence
//         Latency: 45 ± 12ms (95th percentile: 72ms)
//         Error rate: 0.1% ± 0.05%"
```

Now you know not just the typical case but the variation you'll see in production.

### A/B Testing That Admits Doubt

Traditional A/B test: "B is better than A (p < 0.05)"

A/B test with UQ:

```rust
struct ABTestResult {
    improvement_samples: Vec<f64>, // B - A for each posterior sample
}

impl ABTestResult {
    fn analyze(&self) -> ABTestAnalysis {
        let prob_b_better = self
            .improvement_samples
            .iter()
            .filter(|&&x| x > 0.0)
            .count() as f64
            / self.improvement_samples.len() as f64;

        let expected_improvement = mean(&self.improvement_samples);
        let improvement_interval = compute_credible_interval(&self.improvement_samples);

        ABTestAnalysis {
            probability_b_better: prob_b_better,
            expected_improvement: expected_improvement,
            improvement_95_interval: improvement_interval,
            risk_of_being_wrong: self.compute_expected_loss(),
        }
    }

    fn compute_expected_loss(&self) -> f64 {
        // If we choose B but A is actually better, how much do we lose?
        self.improvement_samples
            .iter()
            .filter(|&&x| x < 0.0)
            .map(|&x| -x) // Convert to loss
            .sum::<f64>()
            / self.improvement_samples.len() as f64
    }
}

// Report: "B has 87% chance of being better
//         Expected improvement: 2.3% [95% CI: -0.5% to 5.1%]
//         Risk if wrong: 0.8% revenue loss"
```

This tells you not just "is B better?" but "how much better?" and "what if I'm wrong?"

### Capacity Planning with Confidence

You need to provision servers for Black Friday. How many?

```rust
struct CapacityModel {
    baseline_load: f64,
    growth_rate_uncertainty: f64,
    black_friday_multiplier_uncertainty: f64,
}

fn plan_capacity(model: &CapacityModel, safety_margin: f64) -> CapacityPlan {
    let mut peak_load_samples = Vec::new();

    for _ in 0..10000 {
        // Uncertain growth
        let growth = sample_normal(1.15, model.growth_rate_uncertainty);

        // Uncertain Black Friday surge
        let surge = sample_normal(5.0, model.black_friday_multiplier_uncertainty);

        let peak_load = model.baseline_load * growth * surge;
        peak_load_samples.push(peak_load);
    }

    // Plan for 99th percentile + safety margin
    let capacity_needed = percentile(&peak_load_samples, 0.99) * safety_margin;

    CapacityPlan {
        recommended_capacity: capacity_needed,
        overflow_probability: compute_overflow_prob(&peak_load_samples, capacity_needed),
        expected_utilization: mean(&peak_load_samples) / capacity_needed,
    }
}
```

## Common UQ Pitfalls and How to Avoid Them

### Pitfall 1: Ignoring Model Uncertainty

**Bad**: "Our linear model predicts 10% growth"

**Good**: "Our linear model predicts 10% growth, but if the relationship is actually exponential..."

**Fix**: Always test multiple models and report when they disagree.

### Pitfall 2: Symmetric Uncertainty for Skewed Quantities

**Bad**: "Processing time: 100ms ± 50ms" (implies negative times!)

**Good**: "Processing time: median 100ms, 95th percentile 180ms"

**Fix**: Use percentiles for naturally positive or skewed quantities.

### Pitfall 3: Independence Assumptions

**Bad**: Treating all uncertainties as independent when they're correlated

**Good**: Modeling correlations explicitly

```rust
// Bad: Assumes independent failures
let server1_up = sample_bernoulli(0.99);
let server2_up = sample_bernoulli(0.99);

// Good: Models correlated failures (e.g., same power source)
let power_ok = sample_bernoulli(0.999);
let server1_up = power_ok && sample_bernoulli(0.99);
let server2_up = power_ok && sample_bernoulli(0.99);
```

## Making Decisions Under Uncertainty

### Expected Value Is Not Enough

Consider two investment options:

- A: Returns $100 ± $10 (low uncertainty)
- B: Returns $100 ± $50 (high uncertainty)

Same expected value, very different risks! UQ helps you make better decisions:

```rust
fn evaluate_investment(return_samples: &[f64], risk_tolerance: f64) -> f64 {
    let expected_return = mean(return_samples);
    let downside_risk = percentile(return_samples, 0.05); // 5th percentile

    // Risk-adjusted value
    expected_return + risk_tolerance * downside_risk
}
```

### Robust Decisions

UQ enables robust decision-making:

```rust
fn robust_decision<T>(options: Vec<T>, scenarios: &[Scenario]) -> T {
    // Find option that performs well across all uncertain scenarios
    options
        .into_iter()
        .max_by_key(|option| {
            let worst_case = scenarios
                .iter()
                .map(|scenario| evaluate(option, scenario))
                .min()
                .unwrap();
            worst_case // Maximize the worst-case outcome
        })
        .unwrap()
}
```

## The Future of UQ

### Real-Time UQ

Systems that update uncertainty estimates on the fly:

```rust
struct LiveUQ {
    estimate: f64,
    uncertainty: f64,
    last_update: Instant,
}

impl LiveUQ {
    fn update(&mut self, new_observation: f64) {
        // Bayesian update
        let precision = 1.0 / self.uncertainty.powi(2);
        let obs_precision = 1.0 / measurement_noise().powi(2);

        let new_precision = precision + obs_precision;
        let new_estimate =
            (precision * self.estimate + obs_precision * new_observation) / new_precision;

        self.estimate = new_estimate;
        self.uncertainty = (1.0 / new_precision).sqrt();
        self.last_update = Instant::now();
    }
}
```

### UQ-Aware APIs

Future APIs might return uncertainties natively:

```rust
trait UncertainAPI {
    fn get_prediction(&self) -> UncertainValue<f64>;
    fn get_classification(&self) -> UncertainCategory;
}

struct UncertainValue<T> {
    value: T,
    confidence_interval: (T, T),
    distribution: Option<Box<dyn Distribution>>,
}
```

## The Bottom Line

Uncertainty quantification turns "I don't know" into "I'm 95% confident it's between X and Y." This precision about imprecision enables:

- Better decisions (risk-aware, not just expected-value-optimal)
- Honest communication (confidence intervals, not false precision)
- Adaptive systems (that know when they're out of their depth)
- Efficient experimentation (knowing when you have enough data)

In Aleator, UQ isn't an afterthought—it's built into the foundation. Every sample, every trace, every inference algorithm is designed to preserve and propagate uncertainty information accurately.

Remember: the goal isn't to eliminate uncertainty (impossible) but to quantify it (powerful). When you know what you don't know, you can make better decisions despite your ignorance.

Next time someone gives you a prediction without error bars, ask: "What's your uncertainty on that?" It's a question that could save you from costly surprises.
