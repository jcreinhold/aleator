# Tutorial 3: Anomaly Detection

Learn how to build a production-ready anomaly detector that adapts to your system's behavior. By the end, you'll have a system that can distinguish real problems from normal variation.

## What We're Building

An anomaly detection system that:

- Learns normal behavior from historical data
- Adapts to trends and seasonality
- Provides confidence scores for alerts
- Minimizes false positives

## Step 1: Simple Statistical Approach

Start with a baseline z-score detector:

```rust
use aleator::prelude::*;

struct SimpleDetector {
    window_size: usize,
    threshold: f64, // Standard deviations
}

impl SimpleDetector {
    fn is_anomaly(&self, history: &[f64], value: f64) -> bool {
        if history.len() < self.window_size {
            return false; // Not enough data
        }

        // Use recent window
        let window = &history[history.len() - self.window_size..];

        // Calculate statistics
        let mean = window.iter().sum::<f64>() / window.len() as f64;
        let variance = window.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / window.len() as f64;
        let std = variance.sqrt();

        // Z-score test
        ((value - mean) / std).abs() > self.threshold
    }
}

fn main() {
    let detector = SimpleDetector {
        window_size: 20,
        threshold: 3.0, // 3 sigma
    };

    let history = vec![
        10.0, 12.0, 11.0, 10.5, 11.5, 12.0, 10.0, 11.0, 10.5, 11.0, 12.0, 11.5, 10.0, 11.0, 10.5,
        12.0, 11.0, 10.0, 11.5, 100.0, // Anomaly!
    ];

    for (i, &value) in history.iter().enumerate() {
        if i > 0 && detector.is_anomaly(&history[..i], value) {
            println!("Anomaly detected at index {}: {}", i, value);
        }
    }
}
```

## Step 2: Probabilistic Approach

Use Aleator to model uncertainty:

```rust
use aleator::prelude::*;

struct ProbabilisticDetector {
    window_size: usize,
    anomaly_threshold: f64, // Log probability threshold
}

impl ProbabilisticDetector {
    fn anomaly_score(&self, history: &[f64], value: f64) -> AnomalyScore {
        if history.len() < self.window_size {
            return AnomalyScore {
                is_anomaly: false,
                log_prob: 0.0,
                expected_range: (value, value),
            };
        }

        let window = &history[history.len() - self.window_size..];

        // Estimate distribution parameters
        let mean = window.iter().sum::<f64>() / window.len() as f64;
        let variance = window.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / window.len() as f64;

        // Model with t-distribution for robustness
        // Using normal as approximation for now
        let std = variance.sqrt().max(0.001); // Avoid zero
        let dist = normal(mean, std);

        // Calculate probability
        let log_prob = dist.log_prob(value);

        // Expected range (95% confidence)
        let expected_range = (mean - 2.0 * std, mean + 2.0 * std);

        AnomalyScore {
            is_anomaly: log_prob < self.anomaly_threshold,
            log_prob,
            expected_range,
        }
    }
}

#[derive(Debug)]
struct AnomalyScore {
    is_anomaly: bool,
    log_prob: f64,
    expected_range: (f64, f64),
}
```

## Step 3: Adaptive Anomaly Detection

Handle trends and seasonality:

```rust
use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MetropolisHastings};
use aleator::prelude::*;

// Model that adapts to changing patterns
fn adaptive_model(history: &[f64]) -> impl Fn(&mut MCMCContext) -> Result<(), ContextError> {
    let history = history.to_vec();

    move |ctx| {
        // Model parameters
        let base_rate = ctx.sample("base_rate", &normal(50.0, 10.0))?;
        let trend = ctx.sample("trend", &normal(0.0, 1.0))?;
        let noise = ctx.sample("noise", &gamma(2.0, 2.0))?;

        // Observe historical data
        for (t, &value) in history.iter().enumerate() {
            let expected = base_rate + trend * t as f64;
            ctx.observe(("obs", t), &normal(expected, noise), value)?;
        }

        Ok(())
    }
}

struct AdaptiveDetector;

impl AdaptiveDetector {
    fn detect_anomalies(&self, history: &[f64]) -> Vec<(usize, f64)> {
        let mut anomalies = Vec::new();

        // Need at least 10 points to establish pattern
        if history.len() < 10 {
            return anomalies;
        }

        // Use sliding window for online detection
        for i in 10..history.len() {
            let window = &history[i.saturating_sub(30)..i];

            // Quick MCMC to estimate parameters
            let config = MCMCConfig::new()
                .with_samples(1000)
                .with_warmup(200)
                .with_chains(1);

            let sampler = MetropolisHastings::new(adaptive_model(window), config).unwrap();

            if let Ok(result) = sampler.run() {
                // Predict next value
                let base_rate = result.mean("base_rate");
                let trend = result.mean("trend");
                let noise = result.mean("noise");

                let expected = base_rate + trend * window.len() as f64;
                let actual = history[i];

                // Check if outside 3-sigma range
                if (actual - expected).abs() > 3.0 * noise {
                    anomalies.push((i, actual));
                }
            }
        }

        anomalies
    }
}
```

## Step 4: Production System

Complete system with multiple detection strategies:

```rust
use aleator::prelude::*;
use std::collections::VecDeque;

struct AnomalyDetectionSystem {
    history: VecDeque<f64>,
    max_history: usize,
    detectors: Vec<Box<dyn Detector>>,
}

trait Detector: Send + Sync {
    fn check(&self, history: &[f64], value: f64) -> DetectionResult;
    fn name(&self) -> &str;
}

struct DetectionResult {
    is_anomaly: bool,
    confidence: f64,
    reason: String,
}

// Implement different detection strategies
struct ZScoreDetector {
    threshold: f64,
}

impl Detector for ZScoreDetector {
    fn check(&self, history: &[f64], value: f64) -> DetectionResult {
        if history.len() < 10 {
            return DetectionResult {
                is_anomaly: false,
                confidence: 0.0,
                reason: "Insufficient data".to_string(),
            };
        }

        let recent = &history[history.len().saturating_sub(20)..];
        let mean = recent.iter().sum::<f64>() / recent.len() as f64;
        let std =
            (recent.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / recent.len() as f64).sqrt();

        let z_score = ((value - mean) / std).abs();

        DetectionResult {
            is_anomaly: z_score > self.threshold,
            confidence: (z_score / self.threshold).min(1.0),
            reason: format!("Z-score: {:.2}", z_score),
        }
    }

    fn name(&self) -> &str {
        "Z-Score"
    }
}

struct ProbabilisticDetector {
    log_prob_threshold: f64,
}

impl Detector for ProbabilisticDetector {
    fn check(&self, history: &[f64], value: f64) -> DetectionResult {
        if history.len() < 10 {
            return DetectionResult {
                is_anomaly: false,
                confidence: 0.0,
                reason: "Insufficient data".to_string(),
            };
        }

        let recent = &history[history.len().saturating_sub(30)..];
        let mean = recent.iter().sum::<f64>() / recent.len() as f64;
        let std = (recent.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / recent.len() as f64)
            .sqrt()
            .max(0.001);

        let dist = normal(mean, std);
        let log_prob = dist.log_prob(value);

        // Convert log prob to confidence (0-1)
        let confidence = (-log_prob / -self.log_prob_threshold).min(1.0).max(0.0);

        DetectionResult {
            is_anomaly: log_prob < self.log_prob_threshold,
            confidence,
            reason: format!("Log-prob: {:.2}", log_prob),
        }
    }

    fn name(&self) -> &str {
        "Probabilistic"
    }
}

impl AnomalyDetectionSystem {
    fn new(max_history: usize) -> Self {
        let detectors: Vec<Box<dyn Detector>> = vec![
            Box::new(ZScoreDetector { threshold: 3.0 }),
            Box::new(ProbabilisticDetector {
                log_prob_threshold: -6.0,
            }),
        ];

        Self {
            history: VecDeque::with_capacity(max_history),
            max_history,
            detectors,
        }
    }

    fn process(&mut self, value: f64) -> Option<Alert> {
        // Convert to slice for detectors
        let history_slice: Vec<f64> = self.history.iter().copied().collect();

        // Run all detectors
        let mut results = Vec::new();
        for detector in &self.detectors {
            let result = detector.check(&history_slice, value);
            if result.is_anomaly {
                results.push((detector.name(), result));
            }
        }

        // Update history
        self.history.push_back(value);
        if self.history.len() > self.max_history {
            self.history.pop_front();
        }

        // Generate alert if multiple detectors agree
        if results.len() >= 2 {
            let max_confidence = results
                .iter()
                .map(|(_, r)| r.confidence)
                .fold(0.0, f64::max);

            Some(Alert {
                value,
                confidence: max_confidence,
                detectors: results
                    .into_iter()
                    .map(|(name, r)| format!("{}: {}", name, r.reason))
                    .collect(),
            })
        } else {
            None
        }
    }
}

struct Alert {
    value: f64,
    confidence: f64,
    detectors: Vec<String>,
}

fn main() {
    let mut system = AnomalyDetectionSystem::new(100);

    // Simulate metrics with anomalies
    let mut rng = new_rng();
    let base_dist = normal(50.0, 5.0);

    for i in 0..200 {
        let value = if i == 50 || i == 150 {
            // Inject anomalies
            base_dist.sample(&mut rng) + 30.0
        } else {
            base_dist.sample(&mut rng)
        };

        if let Some(alert) = system.process(value) {
            println!(
                "⚠️  Alert at t={}: value={:.2}, confidence={:.2}%",
                i,
                alert.value,
                alert.confidence * 100.0
            );
            for detector in alert.detectors {
                println!("   - {}", detector);
            }
        }
    }
}
```

## What You Learned

✅ Built multiple anomaly detection strategies
✅ Combined detectors for robust alerts
✅ Handled uncertainty with probabilistic models
✅ Created a production-ready monitoring system

## Best Practices

1. **Multiple detectors**: Different anomalies need different approaches
2. **Adaptive thresholds**: Learn from the data, don't hard-code
3. **Confidence scores**: Not all anomalies are equal
4. **Recent history**: Weight recent data more heavily

## Troubleshooting

**Q: Too many false positives?**
A: Increase thresholds or require multiple detectors to agree.

**Q: Missing real anomalies?**
A: Try shorter window sizes or more sensitive detectors.

**Q: How to handle seasonality?**
A: Model it explicitly or use differencing to remove trends.

Continue to [Tutorial 4: Service Reliability](04-service-reliability.md) →
