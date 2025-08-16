//! # Anomaly Detection for Production Metrics
//!
//! A practical example of detecting anomalies in service metrics like
//! response times, error rates, and throughput. This addresses the
//! common question: "Is this metric normal or should I be worried?"
//!
//! Run with: `cargo run --example anomaly_detection`

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use aleator::prelude::*;

/// Represents a time-series metric with recent history
#[allow(dead_code)]
struct Metric {
    name: String,
    /// Recent values (newest first)
    history: Vec<f64>,
    /// Expected baseline value
    baseline: f64,
}

impl Metric {
    fn new(name: &str, baseline: f64) -> Self {
        Self {
            name: name.to_string(),
            history: Vec::new(),
            baseline,
        }
    }

    /// Add a new observation
    fn observe(&mut self, value: f64) {
        self.history.insert(0, value);
        // Keep last 100 observations
        if self.history.len() > 100 {
            self.history.pop();
        }
    }

    /// Get recent statistics
    fn stats(&self, window: usize) -> Option<(f64, f64)> {
        if self.history.len() < window {
            return None;
        }

        let recent: Vec<f64> = self.history.iter().take(window).copied().collect();
        let mean = recent.iter().sum::<f64>() / recent.len() as f64;
        let variance = recent.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (recent.len() - 1) as f64;

        Some((mean, variance.sqrt()))
    }
}

/// Z-score based anomaly detection
fn detect_zscore_anomaly(metric: &Metric, current_value: f64, threshold: f64) -> (bool, f64) {
    // Use last 20 observations to establish baseline
    if let Some((mean, std_dev)) = metric.stats(20) {
        if std_dev > 0.0 {
            let z_score = (current_value - mean).abs() / std_dev;
            (z_score > threshold, z_score)
        } else {
            // No variance - any deviation is anomalous
            ((current_value - mean).abs() > 1e-6, f64::INFINITY)
        }
    } else {
        // Not enough history
        (false, 0.0)
    }
}

/// Probabilistic anomaly detection using normal distribution
fn detect_probabilistic_anomaly(metric: &Metric, current_value: f64) -> (bool, f64) {
    if let Some((mean, std_dev)) = metric.stats(30) {
        if std_dev > 0.0 {
            // Model metric as normal distribution
            let dist = normal(mean, std_dev);
            let log_prob = dist.log_prob(current_value);

            // Convert to probability
            let prob = log_prob.exp();

            // Very low probability indicates anomaly
            // Threshold: less than 0.1% likely
            (prob < 0.001, prob)
        } else {
            ((current_value - mean).abs() > 1e-6, 0.0)
        }
    } else {
        (false, 1.0)
    }
}

/// Adaptive threshold based on time of day/week patterns
struct AdaptiveDetector {
    /// Historical data by hour of day (0-23)
    hourly_stats: Vec<(f64, f64)>, // (mean, std_dev)
    /// Sensitivity multiplier
    sensitivity: f64,
}

impl AdaptiveDetector {
    fn new() -> Self {
        // Initialize with reasonable defaults
        let hourly_stats = (0..24)
            .map(|hour| {
                // Simulate typical daily patterns
                let base = if (9..=17).contains(&hour) {
                    100.0 // Business hours
                } else if hour >= 22 || hour <= 6 {
                    20.0 // Night time
                } else {
                    60.0 // Morning/evening
                };
                (base, base * 0.2) // 20% standard deviation
            })
            .collect();

        Self {
            hourly_stats,
            sensitivity: 3.0, // 3 sigma default
        }
    }

    fn is_anomaly(&self, value: f64, hour: usize) -> (bool, f64, f64) {
        let (expected_mean, expected_std) = self.hourly_stats[hour % 24];
        let z_score = (value - expected_mean).abs() / expected_std;
        let threshold = self.sensitivity;

        (z_score > threshold, z_score, expected_mean)
    }
}

/// Simulate realistic metric data with anomalies
fn generate_metric_data(hours: usize) -> Vec<(usize, f64, bool)> {
    let mut rng = new_rng();
    let mut data = Vec::new();

    for hour in 0..hours {
        let hour_of_day = hour % 24;

        // Base value depends on hour
        let base = if (9..=17).contains(&hour_of_day) {
            100.0 // Business hours - high load
        } else if hour_of_day >= 22 || hour_of_day <= 6 {
            20.0 // Night - low load
        } else {
            60.0 // Transition periods
        };

        // Add normal variation
        let dist = normal(base, base * 0.15);
        let mut value = dist.sample(&mut rng);

        // Inject anomalies
        let is_anomaly = if hour == 50 {
            // Spike during business hours
            value = base * 3.0;
            true
        } else if hour == 75 {
            // Drop to zero (outage)
            value = 0.0;
            true
        } else if hour == 100 {
            // Gradual degradation
            value = base * 0.3;
            true
        } else {
            false
        };

        data.push((hour, value, is_anomaly));
    }

    data
}

/// Demonstrate anomaly detection on response time metrics
fn response_time_example() {
    println!("=== Response Time Anomaly Detection ===\n");

    let mut metric = Metric::new("response_time_ms", 100.0);
    let data = generate_metric_data(120);

    println!("Monitoring response times over 120 hours...\n");

    for (hour, value, actual_anomaly) in data {
        metric.observe(value);

        // Skip initial observations while building history
        if hour < 20 {
            continue;
        }

        let (zscore_anomaly, z_score) = detect_zscore_anomaly(&metric, value, 3.0);
        let (prob_anomaly, probability) = detect_probabilistic_anomaly(&metric, value);

        if zscore_anomaly || prob_anomaly || actual_anomaly {
            println!(
                "Hour {:3}: {:.1}ms - Z-score: {:.2}, Probability: {:.6}, Detected: {}/{}, Actual: {}",
                hour,
                value,
                z_score,
                probability,
                if zscore_anomaly { "Z" } else { "-" },
                if prob_anomaly { "P" } else { "-" },
                if actual_anomaly { "!" } else { " " }
            );
        }
    }
}

/// Demonstrate error rate monitoring with different detection methods
fn error_rate_example() {
    println!("\n=== Error Rate Anomaly Detection ===\n");

    // Error rates follow different distribution (often beta or gamma)
    let mut rng = new_rng();
    let mut error_rates = Vec::new();

    // Generate baseline error rates (usually low)
    for i in 0..100 {
        let rate = if i == 60 {
            0.15 // Spike to 15%
        } else if (80..=85).contains(&i) {
            0.05 // Sustained elevation
        } else {
            // Beta distribution for rates
            let dist = beta(2.0, 198.0); // Mean ≈ 0.01
            dist.sample(&mut rng)
        };

        error_rates.push(rate);
    }

    // Analyze with sliding window
    println!("Analyzing error rates with sliding window...\n");

    for i in 20..error_rates.len() {
        let current = error_rates[i];
        let window: Vec<f64> = error_rates[(i - 20)..i].to_vec();

        let mean = window.iter().sum::<f64>() / window.len() as f64;
        let std_dev = (window.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (window.len() - 1) as f64).sqrt();

        // For rates, relative change is often more meaningful
        let relative_change = (current - mean) / mean;

        if relative_change > 2.0 || current > 3.0f64.mul_add(std_dev, mean) {
            println!(
                "Time {:3}: {:.1}% error rate (baseline: {:.1}% ± {:.1}%) - {:.0}% increase",
                i,
                current * 100.0,
                mean * 100.0,
                std_dev * 100.0,
                relative_change * 100.0
            );
        }
    }
}

/// Demonstrate adaptive anomaly detection
fn adaptive_detection_example() {
    println!("\n=== Adaptive Anomaly Detection ===\n");
    println!("Adjusting thresholds based on time patterns...\n");

    let detector = AdaptiveDetector::new();
    let data = generate_metric_data(48); // 2 days

    for (hour, value, actual_anomaly) in data {
        let (is_anomaly, z_score, expected) = detector.is_anomaly(value, hour);

        if is_anomaly || actual_anomaly {
            println!(
                "Hour {:2} ({}:00): {:.1} requests/sec (expected: {:.1}) - Z-score: {:.2} {}",
                hour,
                hour % 24,
                value,
                expected,
                z_score,
                if actual_anomaly { "ACTUAL ANOMALY" } else { "" }
            );
        }
    }
}

/// Compare different anomaly detection approaches
fn compare_detection_methods() {
    println!("\n=== Comparing Detection Methods ===\n");

    let mut rng = new_rng();
    let mut metric = Metric::new("test_metric", 100.0);

    // Build history with normal values
    for _ in 0..50 {
        let value = normal(100.0, 10.0).sample(&mut rng);
        metric.observe(value);
    }

    // Test various anomalous values
    let test_values = vec![
        ("Normal", 105.0),
        ("Slight deviation", 120.0),
        ("Moderate anomaly", 140.0),
        ("Severe anomaly", 200.0),
        ("Extreme anomaly", 500.0),
        ("Zero value", 0.0),
    ];

    println!(
        "{:<20} {:>10} {:>10} {:>15}",
        "Value Type", "Value", "Z-Score", "Probability"
    );
    println!("{}", "-".repeat(60));

    for (label, value) in test_values {
        let (_, z_score) = detect_zscore_anomaly(&metric, value, 3.0);
        let (_, probability) = detect_probabilistic_anomaly(&metric, value);

        println!("{label:<20} {value:>10.1} {z_score:>10.2} {probability:>15.9}");
    }
}

fn main() {
    println!("=== Production Metric Anomaly Detection ===\n");

    // Example 1: Response time monitoring
    response_time_example();

    // Example 2: Error rate monitoring
    error_rate_example();

    // Example 3: Adaptive detection
    adaptive_detection_example();

    // Example 4: Method comparison
    compare_detection_methods();

    println!("\n=== Key Insights ===");
    println!("• Z-score detection is simple and effective for normally distributed metrics");
    println!("• Probabilistic methods can handle different distributions");
    println!("• Adaptive thresholds prevent false positives during expected variations");
    println!("• Different metrics need different approaches (absolute vs relative thresholds)");
    println!("• Always consider the cost of false positives vs false negatives");
}
