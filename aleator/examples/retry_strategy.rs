//! # Intelligent Retry Strategy
//!
//! A real-world example of using probabilistic reasoning to decide whether
//! to retry failed requests. This solves a common engineering problem:
//! balancing reliability with resource usage.
//!
//! Run with: `cargo run --example retry_strategy`

#![allow(clippy::arithmetic_side_effects)]

use aleator::prelude::*;

/// Represents the outcome of a request attempt
#[derive(Debug, Clone, Copy)]
enum RequestOutcome {
    Success,
    TransientError, // Network timeout, 503, etc.
    PermanentError, // 404, 401, invalid request, etc.
}

/// Configuration for our retry decision model
struct RetryConfig {
    /// Base success rate for this service (historical data)
    base_success_rate: f64,
    /// How much transient errors reduce success probability
    transient_penalty: f64,
    /// Cost of a retry (in arbitrary units)
    retry_cost: f64,
    /// Value of a successful request
    success_value: f64,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            base_success_rate: 0.95, // 95% of requests normally succeed
            transient_penalty: 0.3,  // Each transient error reduces success by 30%
            retry_cost: 1.0,         // Each retry costs 1 unit
            success_value: 100.0,    // Success is worth 100 units
        }
    }
}

/// Estimate the probability of success for the next retry
fn estimate_success_probability(config: &RetryConfig, attempt_number: u32, last_error: RequestOutcome) -> f64 {
    match last_error {
        RequestOutcome::Success => 1.0,        // Already succeeded
        RequestOutcome::PermanentError => 0.0, // Will never succeed
        RequestOutcome::TransientError => {
            // Success probability decays with each attempt
            let decay_factor = (1.0 - config.transient_penalty).powi(attempt_number as i32);
            config.base_success_rate * decay_factor
        }
    }
}

/// Calculate expected value of retrying vs giving up
fn should_retry(config: &RetryConfig, attempt_number: u32, last_error: RequestOutcome) -> (bool, f64, f64) {
    let success_prob = estimate_success_probability(config, attempt_number, last_error);

    // Expected value of retrying
    let expected_value_retry = success_prob.mul_add(config.success_value, -config.retry_cost);

    // Expected value of not retrying (always 0)
    let expected_value_stop = 0.0;

    let should_retry = expected_value_retry > expected_value_stop;

    (should_retry, expected_value_retry, success_prob)
}

/// Simulate request attempts with probabilistic failures
fn simulate_request(rng: &mut fastrand::Rng, attempt: u32) -> RequestOutcome {
    // Simulate that network issues are more likely after multiple attempts
    // (maybe the service is experiencing problems)
    let base_error_rate = 0.05;
    let error_rate = (base_error_rate * (1.2_f64).powi(attempt as i32)).min(0.8);

    if rng.f64() > error_rate {
        RequestOutcome::Success
    } else {
        // 80% of errors are transient, 20% are permanent
        if rng.f64() < 0.8 {
            RequestOutcome::TransientError
        } else {
            RequestOutcome::PermanentError
        }
    }
}

/// Run a single retry scenario
fn run_retry_scenario(config: &RetryConfig, max_retries: u32) -> (bool, u32, f64) {
    let mut rng = new_rng();
    let mut total_cost = 0.0;
    let mut succeeded = false;
    let mut attempts = 0;

    for attempt in 0..=max_retries {
        attempts = attempt + 1;
        total_cost += config.retry_cost;

        let outcome = simulate_request(&mut rng, attempt);

        match outcome {
            RequestOutcome::Success => {
                succeeded = true;
                break;
            }
            RequestOutcome::PermanentError => {
                println!("  Attempt {attempts}: Permanent error - stopping");
                break;
            }
            RequestOutcome::TransientError => {
                let (should_retry, expected_value, success_prob) = should_retry(config, attempt + 1, outcome);

                println!(
                    "  Attempt {}: Transient error - success prob for next: {:.1}%, EV: {:.1}",
                    attempts,
                    success_prob * 100.0,
                    expected_value
                );

                if !should_retry || attempt == max_retries {
                    println!("  → Stopping (EV of retry: {expected_value:.1} < 0)");
                    break;
                }
                println!("  → Retrying (EV of retry: {expected_value:.1} > 0)");
            }
        }
    }

    let net_value = if succeeded {
        config.success_value - total_cost
    } else {
        -total_cost
    };

    (succeeded, attempts, net_value)
}

/// Monte Carlo simulation to evaluate retry strategy
fn evaluate_retry_strategy(config: &RetryConfig, max_retries: u32, num_simulations: usize) {
    println!("\n=== Evaluating Retry Strategy ===");
    println!("Max retries: {max_retries}");
    println!("Simulating {num_simulations} requests...\n");

    let mut successes = 0;
    let mut total_attempts = 0;
    let mut total_value = 0.0;

    for _ in 0..num_simulations {
        let (succeeded, attempts, value) = run_retry_scenario(config, max_retries);
        if succeeded {
            successes += 1;
        }
        total_attempts += attempts;
        total_value += value;
    }

    let success_rate = f64::from(successes) / num_simulations as f64;
    let avg_attempts = f64::from(total_attempts) / num_simulations as f64;
    let avg_value = total_value / num_simulations as f64;

    println!("\nResults:");
    println!("  Success rate: {:.1}%", success_rate * 100.0);
    println!("  Average attempts: {avg_attempts:.2}");
    println!("  Average net value: {avg_value:.2}");
    println!(
        "  ROI: {:.1}%",
        (avg_value / (avg_attempts * config.retry_cost)) * 100.0
    );
}

/// Demonstrate adaptive retry strategy based on service health
fn demonstrate_adaptive_strategy() {
    println!("\n=== Adaptive Retry Strategy ===");
    println!("Adjusting retry policy based on observed success rates\n");

    // Track recent success rates with a sliding window
    let mut recent_outcomes = Vec::new();
    let window_size = 20;

    let mut config = RetryConfig::default();
    let mut rng = new_rng();

    for request_id in 1..=50 {
        // Simulate varying service health
        let service_health = if request_id < 20 {
            0.95 // Healthy service
        } else if request_id < 35 {
            0.70 // Degraded service
        } else {
            0.90 // Recovering service
        };

        // Update our estimate based on recent history
        if recent_outcomes.len() >= window_size {
            recent_outcomes.remove(0);
        }

        // Simulate request outcome based on current service health
        let succeeded = rng.f64() < service_health;
        recent_outcomes.push(succeeded);

        // Update our success rate estimate
        if recent_outcomes.len() >= 5 {
            let recent_success_rate =
                recent_outcomes.iter().filter(|&&x| x).count() as f64 / recent_outcomes.len() as f64;

            config.base_success_rate = 0.7f64.mul_add(config.base_success_rate, 0.3 * recent_success_rate);
        }

        // Decide on retry policy
        let (should_retry, _, _) = should_retry(&config, 1, RequestOutcome::TransientError);

        if request_id % 10 == 0 {
            println!(
                "Request {}: Estimated success rate: {:.1}%, Retry on transient error: {}",
                request_id,
                config.base_success_rate * 100.0,
                if should_retry { "Yes" } else { "No" }
            );
        }
    }
}

fn main() {
    println!("=== Intelligent Retry Strategy Demo ===\n");

    // Basic retry decision example
    println!("Example: Single request retry decision");
    let config = RetryConfig::default();

    println!("\nConfiguration:");
    println!("  Base success rate: {}%", config.base_success_rate * 100.0);
    println!("  Retry cost: {}", config.retry_cost);
    println!("  Success value: {}", config.success_value);

    println!("\nRetry decision after transient error:");
    for attempt in 1..=5 {
        let (should_retry, expected_value, success_prob) =
            should_retry(&config, attempt, RequestOutcome::TransientError);

        println!(
            "  After {} attempts: Success prob = {:.1}%, EV = {:.1}, Retry: {}",
            attempt,
            success_prob * 100.0,
            expected_value,
            if should_retry { "Yes" } else { "No" }
        );
    }

    // Compare different retry limits
    println!("\n=== Comparing Retry Limits ===");

    for max_retries in [0, 1, 3, 5, 10] {
        evaluate_retry_strategy(&config, max_retries, 1000);
    }

    // Demonstrate adaptive strategy
    demonstrate_adaptive_strategy();

    println!("\n=== Key Insights ===");
    println!("• Retry decisions should consider expected value, not just success probability");
    println!("• Permanent errors should stop retries immediately");
    println!("• Success probability typically decreases with each attempt");
    println!("• Adaptive strategies can adjust to changing service conditions");
    println!("• Too many retries can reduce overall system value even if they increase success rate");
}
