//! # A/B Testing Analysis
//!
//! A practical example of analyzing A/B test results using Bayesian methods.
//! This solves the common question: "Is variant B actually better than A?"
//!
//! Unlike traditional p-value approaches, we calculate the probability that
//! B is better than A and estimate the magnitude of the difference.
//!
//! Run with: `cargo run --example ab_testing`

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use aleator::Beta;
use aleator::prelude::*;

/// Results from an A/B test experiment
#[derive(Debug, Clone)]
struct ABTestData {
    name: String,
    variant_a_conversions: u32,
    variant_a_total: u32,
    variant_b_conversions: u32,
    variant_b_total: u32,
}

impl ABTestData {
    fn new(name: &str, a_conv: u32, a_total: u32, b_conv: u32, b_total: u32) -> Self {
        Self {
            name: name.to_string(),
            variant_a_conversions: a_conv,
            variant_a_total: a_total,
            variant_b_conversions: b_conv,
            variant_b_total: b_total,
        }
    }

    fn conversion_rate_a(&self) -> f64 {
        f64::from(self.variant_a_conversions) / f64::from(self.variant_a_total)
    }

    fn conversion_rate_b(&self) -> f64 {
        f64::from(self.variant_b_conversions) / f64::from(self.variant_b_total)
    }
}

/// Bayesian A/B test analysis using Beta-Binomial conjugacy
struct BayesianABAnalysis {
    /// Prior belief about conversion rate (Beta parameters)
    prior_alpha: f64,
    prior_beta: f64,
    /// Number of samples for Monte Carlo estimation
    num_samples: usize,
}

impl Default for BayesianABAnalysis {
    fn default() -> Self {
        Self {
            // Uninformative prior: Beta(1, 1) = Uniform(0, 1)
            prior_alpha: 1.0,
            prior_beta: 1.0,
            num_samples: 100_000,
        }
    }
}

impl BayesianABAnalysis {
    /// Create analyzer with informative prior
    const fn with_prior(alpha: f64, beta: f64) -> Self {
        Self {
            prior_alpha: alpha,
            prior_beta: beta,
            num_samples: 100_000,
        }
    }

    /// Analyze A/B test results
    fn analyze(&self, data: &ABTestData) -> ABTestResult {
        // Posterior distributions using conjugate update
        // Posterior = Beta(α + successes, β + failures)
        let posterior_a = beta(
            self.prior_alpha + f64::from(data.variant_a_conversions),
            self.prior_beta + f64::from(data.variant_a_total - data.variant_a_conversions),
        );

        let posterior_b = beta(
            self.prior_alpha + f64::from(data.variant_b_conversions),
            self.prior_beta + f64::from(data.variant_b_total - data.variant_b_conversions),
        );

        // Monte Carlo sampling to estimate probabilities
        let mut rng = new_rng();
        let mut b_wins = 0;
        let mut lifts = Vec::new();

        for _ in 0..self.num_samples {
            let rate_a = posterior_a.sample(&mut rng);
            let rate_b = posterior_b.sample(&mut rng);

            if rate_b > rate_a {
                b_wins += 1;
            }

            // Calculate relative lift
            if rate_a > 0.0 {
                let lift = (rate_b - rate_a) / rate_a;
                lifts.push(lift);
            }
        }

        let prob_b_better = f64::from(b_wins) / self.num_samples as f64;

        // Calculate lift statistics
        lifts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mean_lift = lifts.iter().sum::<f64>() / lifts.len() as f64;
        let median_lift = lifts[lifts.len() / 2];
        let lift_ci_low = lifts[(lifts.len() as f64 * 0.025) as usize];
        let lift_ci_high = lifts[(lifts.len() as f64 * 0.975) as usize];

        ABTestResult {
            test_name: data.name.clone(),
            observed_rate_a: data.conversion_rate_a(),
            observed_rate_b: data.conversion_rate_b(),
            prob_b_better,
            expected_lift: mean_lift,
            median_lift,
            lift_95_ci: (lift_ci_low, lift_ci_high),
            posterior_a,
            posterior_b,
        }
    }
}

/// Results from Bayesian A/B test analysis
#[allow(dead_code)]
struct ABTestResult {
    test_name: String,
    observed_rate_a: f64,
    observed_rate_b: f64,
    prob_b_better: f64,
    expected_lift: f64,
    median_lift: f64,
    lift_95_ci: (f64, f64),
    posterior_a: Beta,
    posterior_b: Beta,
}

impl ABTestResult {
    fn summary(&self) -> String {
        format!(
            "{}: A={:.1}%, B={:.1}% | P(B>A)={:.1}% | Lift={:.1}% (95% CI: {:.1}% to {:.1}%)",
            self.test_name,
            self.observed_rate_a * 100.0,
            self.observed_rate_b * 100.0,
            self.prob_b_better * 100.0,
            self.median_lift * 100.0,
            self.lift_95_ci.0 * 100.0,
            self.lift_95_ci.1 * 100.0
        )
    }

    fn recommendation(&self) -> &'static str {
        if self.prob_b_better > 0.95 && self.lift_95_ci.0 > 0.0 {
            "Strong evidence: Deploy variant B"
        } else if self.prob_b_better > 0.95 {
            "B likely better, but effect size includes zero"
        } else if self.prob_b_better > 0.8 {
            "Moderate evidence for B, consider more data"
        } else if self.prob_b_better > 0.2 && self.prob_b_better < 0.8 {
            "No clear winner, continue testing"
        } else if self.prob_b_better < 0.05 {
            "Strong evidence: Keep variant A"
        } else {
            "A likely better, consider more data"
        }
    }
}

/// Simulate A/B test data with known true rates
fn simulate_ab_test(name: &str, true_rate_a: f64, true_rate_b: f64, size_a: u32, size_b: u32) -> ABTestData {
    let mut rng = new_rng();

    let dist_a = bernoulli(true_rate_a);
    let dist_b = bernoulli(true_rate_b);

    let mut conversions_a = 0;
    let mut conversions_b = 0;

    for _ in 0..size_a {
        if dist_a.sample(&mut rng) > 0.5 {
            conversions_a += 1;
        }
    }

    for _ in 0..size_b {
        if dist_b.sample(&mut rng) > 0.5 {
            conversions_b += 1;
        }
    }

    ABTestData::new(name, conversions_a, size_a, conversions_b, size_b)
}

/// Calculate required sample size for detecting a given lift
fn calculate_sample_size(baseline_rate: f64, minimum_detectable_lift: f64, power: f64) -> u32 {
    // Simplified sample size calculation
    // In practice, use more sophisticated power analysis
    let effect_size = baseline_rate * minimum_detectable_lift;
    let variance = baseline_rate * (1.0 - baseline_rate);

    // Rule of thumb: 16 * variance / effect_size^2 for 80% power
    let base_n = 16.0 * variance / (effect_size * effect_size);

    // Adjust for desired power
    let power_adjustment = if power > 0.8 { 1.5 } else { 1.0 };

    (base_n * power_adjustment).ceil() as u32
}

/// Demonstrate early stopping with value of information
fn early_stopping_demo() {
    println!("\n=== Early Stopping Analysis ===\n");

    let true_rate_a = 0.10; // 10% conversion
    let true_rate_b = 0.12; // 12% conversion (20% lift)

    let analyzer = BayesianABAnalysis::default();

    // Simulate progressive data collection
    let checkpoints = vec![100, 500, 1000, 5000, 10000];

    for &n in &checkpoints {
        let data = simulate_ab_test("Progressive Test", true_rate_a, true_rate_b, n, n);
        let result = analyzer.analyze(&data);

        println!("After {n} users per variant:");
        println!("  {}", result.summary());
        println!("  Decision: {}", result.recommendation());

        // Calculate value of continued testing
        let cost_per_user = 1.0; // Opportunity cost
        let value_per_conversion = 100.0;
        let potential_gain = if result.prob_b_better > 0.5 {
            (true_rate_b - true_rate_a) * value_per_conversion
        } else {
            0.0
        };

        let testing_cost = 2.0 * f64::from(n) * cost_per_user;
        let expected_value = potential_gain.mul_add(f64::from(n), -testing_cost);

        println!("  Expected value so far: ${expected_value:.2}");
    }
}

/// Demonstrate handling multiple variants
fn multi_variant_test() {
    println!("\n=== Multi-Variant Testing ===\n");

    // Test with control + 3 variants
    let variants = vec![
        ("Control", 0.10),
        ("Variant A", 0.11),
        ("Variant B", 0.13),
        ("Variant C", 0.09),
    ];

    let n_users = 5000;
    let analyzer = BayesianABAnalysis::default();

    println!("Testing {} variants with {} users each\n", variants.len(), n_users);

    // Compare each variant against control
    let _control_data = simulate_ab_test("tmp", variants[0].1, variants[0].1, n_users, n_users);

    for i in 1..variants.len() {
        let variant_data = simulate_ab_test(
            &format!("{} vs Control", variants[i].0),
            variants[0].1,
            variants[i].1,
            n_users,
            n_users,
        );

        let result = analyzer.analyze(&variant_data);
        println!("{}", result.summary());
    }

    // Find best variant using pairwise comparisons
    println!("\nPairwise comparison matrix:");
    println!("{:>12}", "");
    for v in &variants {
        print!("{:>12}", v.0);
    }
    println!();

    for (i, v1) in variants.iter().enumerate() {
        print!("{:>12}", v1.0);
        for (j, v2) in variants.iter().enumerate() {
            if i == j {
                print!("{:>12}", "-");
            } else {
                let data = simulate_ab_test("tmp", v1.1, v2.1, n_users, n_users);
                let result = analyzer.analyze(&data);
                print!("{:>12.1}%", (1.0 - result.prob_b_better) * 100.0);
            }
        }
        println!();
    }
}

fn main() {
    println!("=== A/B Testing Analysis with Aleator ===\n");

    // Example 1: Basic A/B test analysis
    println!("Example 1: Button Color Test");
    let button_test = ABTestData::new(
        "Button Color",
        432,  // conversions
        5000, // total users
        498,  // conversions
        5000, // total users
    );

    let analyzer = BayesianABAnalysis::default();
    let result = analyzer.analyze(&button_test);

    println!("{}", result.summary());
    println!("Recommendation: {}\n", result.recommendation());

    // Example 2: Test with prior information
    println!("Example 2: Using Prior Knowledge");
    println!("Prior: We expect ~5% conversion rate typically\n");

    // Beta(50, 950) has mean 0.05 with moderate confidence
    let informed_analyzer = BayesianABAnalysis::with_prior(50.0, 950.0);
    let small_test = ABTestData::new(
        "Small Sample Test",
        3,  // few conversions
        50, // small sample
        5,  // few conversions
        50, // small sample
    );

    let uninformed_result = analyzer.analyze(&small_test);
    let informed_result = informed_analyzer.analyze(&small_test);

    println!("Uninformed prior: {}", uninformed_result.summary());
    println!("Informed prior:   {}", informed_result.summary());
    println!("\nNote: Prior knowledge prevents overreacting to small samples");

    // Example 3: Sample size planning
    println!("\n\nExample 3: Sample Size Planning");
    let baseline = 0.10; // 10% baseline conversion
    let lifts = vec![0.05, 0.10, 0.20, 0.50]; // 5%, 10%, 20%, 50% lifts

    println!("Baseline conversion rate: {:.0}%", baseline * 100.0);
    println!("\nMinimum detectable lift -> Required sample size per variant:");

    for lift in lifts {
        let n = calculate_sample_size(baseline, lift, 0.8);
        println!("  {:.0}% lift: {} users", lift * 100.0, n);
    }

    // Example 4: Early stopping
    early_stopping_demo();

    // Example 5: Multiple variants
    multi_variant_test();

    println!("\n=== Key Insights ===");
    println!("• Bayesian analysis provides probability that B is better, not just significance");
    println!("• Credible intervals show the range of plausible effect sizes");
    println!("• Prior knowledge helps with small samples but has little effect on large samples");
    println!("• Early stopping is possible when evidence is strong enough");
    println!("• Multiple variants require careful comparison strategies");
}
