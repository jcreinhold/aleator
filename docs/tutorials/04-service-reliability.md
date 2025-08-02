# Tutorial 4: Service Reliability

Learn how to model service health, predict failures, and make smart circuit breaker decisions. By the end, you'll have tools for maintaining high availability.

## What We're Building

A reliability system that:

- Tracks service health scores
- Predicts time to next failure
- Makes circuit breaker decisions
- Estimates SLA compliance

## Step 1: Basic Health Tracking

Model service health as a hidden state:

```rust
use aleator::prelude::*;

struct HealthTracker {
    success_weight: f64,
    failure_weight: f64,
    decay_factor: f64,
}

impl HealthTracker {
    fn new() -> Self {
        Self {
            success_weight: 1.0,
            failure_weight: -5.0, // Failures hurt more
            decay_factor: 0.95,   // Recent events matter more
        }
    }

    fn update(&self, history: &[bool]) -> f64 {
        let mut health = 0.5; // Start neutral

        for (i, &success) in history.iter().enumerate() {
            let age = history.len() - i - 1;
            let weight = self.decay_factor.powi(age as i32);

            if success {
                health += self.success_weight * weight;
            } else {
                health += self.failure_weight * weight;
            }
        }

        // Normalize to [0, 1]
        health.max(0.0).min(1.0)
    }
}

fn main() {
    let tracker = HealthTracker::new();

    // Recent request history (true = success)
    let history = vec![true, true, true, false, true, true, false, false, true];

    let health = tracker.update(&history);
    println!("Service health: {:.2}", health);
}
```

## Step 2: Failure Prediction

Use survival analysis to predict failures:

```rust
use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MetropolisHastings};
use aleator::prelude::*;

// Time between failures follows exponential distribution
fn failure_model(
    uptimes: &[f64], // Hours between failures
) -> impl Fn(&mut MCMCContext) -> Result<(), ContextError> {
    let uptimes = uptimes.to_vec();

    move |ctx| {
        // Mean time between failures
        let mtbf = ctx.sample("mtbf", &gamma(100.0, 1.0))?;

        // Observe historical uptimes
        for (i, &uptime) in uptimes.iter().enumerate() {
            ctx.observe(("uptime", i), &exponential(1.0 / mtbf), uptime)?;
        }

        Ok(())
    }
}

struct FailurePredictor;

impl FailurePredictor {
    fn predict_next_failure(&self, uptimes: &[f64], current_uptime: f64) -> FailurePrediction {
        // Run MCMC to estimate MTBF
        let config = MCMCConfig::new()
            .with_samples(5000)
            .with_warmup(1000)
            .with_chains(2);

        let sampler = MetropolisHastings::new(failure_model(uptimes), config).unwrap();

        let result = sampler.run().unwrap();
        let mtbf_samples = result.get_parameter_samples("mtbf");

        // Calculate survival probability
        let mut survival_probs = Vec::new();
        let mut rng = new_rng();

        for &mtbf in mtbf_samples {
            let rate = 1.0 / mtbf;
            // P(survive next hour | already survived current_uptime)
            let prob = (-rate).exp();
            survival_probs.push(prob);
        }

        survival_probs.sort_by(|a, b| a.partial_cmp(b).unwrap());

        FailurePrediction {
            mtbf: result.mean("mtbf"),
            next_hour_survival: survival_probs[survival_probs.len() / 2],
            confidence_interval: (
                survival_probs[survival_probs.len() / 40],      // 2.5%
                survival_probs[survival_probs.len() * 39 / 40], // 97.5%
            ),
        }
    }
}

struct FailurePrediction {
    mtbf: f64,
    next_hour_survival: f64,
    confidence_interval: (f64, f64),
}
```

## Step 3: Smart Circuit Breaker

Make intelligent decisions about opening/closing:

```rust
use aleator::prelude::*;

struct CircuitBreaker {
    failure_threshold: f64,
    recovery_threshold: f64,
    min_requests: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum CircuitState {
    Closed,   // Normal operation
    Open,     // Rejecting requests
    HalfOpen, // Testing recovery
}

impl CircuitBreaker {
    fn new() -> Self {
        Self {
            failure_threshold: 0.5,  // Open if >50% failures
            recovery_threshold: 0.8, // Close if >80% success
            min_requests: 10,
        }
    }

    fn decide_state(
        &self,
        current_state: CircuitState,
        recent_results: &[bool],
    ) -> (CircuitState, f64) {
        if recent_results.len() < self.min_requests {
            return (current_state, 0.5); // Not enough data
        }

        // Model success rate with Bayesian inference
        let successes = recent_results.iter().filter(|&&x| x).count();
        let failures = recent_results.len() - successes;

        // Beta posterior
        let posterior = beta(successes as f64 + 1.0, failures as f64 + 1.0);

        // Sample to get distribution of success rates
        let mut rng = new_rng();
        let mut samples = Vec::new();
        for _ in 0..1000 {
            samples.push(posterior.sample(&mut rng));
        }

        let mean_rate = samples.iter().sum::<f64>() / samples.len() as f64;

        // Decision logic with uncertainty
        let new_state = match current_state {
            CircuitState::Closed => {
                // Probability that failure rate > threshold
                let prob_bad = samples
                    .iter()
                    .filter(|&&rate| rate < self.failure_threshold)
                    .count() as f64
                    / samples.len() as f64;

                if prob_bad > 0.95 {
                    CircuitState::Open
                } else {
                    CircuitState::Closed
                }
            }
            CircuitState::Open => {
                // Wait before testing
                CircuitState::HalfOpen
            }
            CircuitState::HalfOpen => {
                // Probability that success rate > threshold
                let prob_good = samples
                    .iter()
                    .filter(|&&rate| rate > self.recovery_threshold)
                    .count() as f64
                    / samples.len() as f64;

                if prob_good > 0.8 {
                    CircuitState::Closed
                } else if mean_rate < self.failure_threshold {
                    CircuitState::Open
                } else {
                    CircuitState::HalfOpen
                }
            }
        };

        (new_state, mean_rate)
    }
}
```

## Step 4: Complete SLA Monitoring

Put it all together with SLA tracking:

```rust
use aleator::prelude::*;
use std::collections::VecDeque;

struct ReliabilitySystem {
    health_tracker: HealthTracker,
    failure_predictor: FailurePredictor,
    circuit_breaker: CircuitBreaker,

    // Tracking
    request_history: VecDeque<RequestResult>,
    uptime_history: Vec<f64>,
    current_uptime: f64,
    circuit_state: CircuitState,
}

#[derive(Clone)]
struct RequestResult {
    success: bool,
    latency_ms: f64,
    timestamp: f64,
}

struct SLAReport {
    availability: f64,
    p99_latency: f64,
    mtbf: f64,
    health_score: f64,
    circuit_state: CircuitState,
    failure_risk: f64,
}

impl ReliabilitySystem {
    fn new() -> Self {
        Self {
            health_tracker: HealthTracker::new(),
            failure_predictor: FailurePredictor,
            circuit_breaker: CircuitBreaker::new(),
            request_history: VecDeque::with_capacity(1000),
            uptime_history: Vec::new(),
            current_uptime: 0.0,
            circuit_state: CircuitState::Closed,
        }
    }

    fn process_request(&mut self, result: RequestResult) -> Option<CircuitAction> {
        // Update history
        self.request_history.push_back(result.clone());
        if self.request_history.len() > 1000 {
            self.request_history.pop_front();
        }

        // Track uptime
        if result.success {
            self.current_uptime += 0.001; // ~1 request/sec
        } else {
            if self.current_uptime > 0.1 {
                self.uptime_history.push(self.current_uptime);
            }
            self.current_uptime = 0.0;
        }

        // Get recent results for circuit breaker
        let recent: Vec<bool> = self
            .request_history
            .iter()
            .rev()
            .take(50)
            .map(|r| r.success)
            .collect();

        // Update circuit breaker
        let (new_state, success_rate) = self
            .circuit_breaker
            .decide_state(self.circuit_state, &recent);

        let action = if new_state != self.circuit_state {
            self.circuit_state = new_state;
            Some(CircuitAction {
                new_state,
                reason: format!("Success rate: {:.1%}", success_rate),
            })
        } else {
            None
        };

        action
    }

    fn generate_sla_report(&self) -> SLAReport {
        // Calculate availability
        let total_requests = self.request_history.len();
        let successful = self.request_history.iter().filter(|r| r.success).count();
        let availability = if total_requests > 0 {
            successful as f64 / total_requests as f64
        } else {
            1.0
        };

        // Calculate P99 latency
        let mut latencies: Vec<f64> = self.request_history.iter().map(|r| r.latency_ms).collect();
        latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p99_latency = if latencies.is_empty() {
            0.0
        } else {
            latencies[latencies.len() * 99 / 100]
        };

        // Get health score
        let recent_success: Vec<bool> = self.request_history.iter().map(|r| r.success).collect();
        let health_score = self.health_tracker.update(&recent_success);

        // Predict failure risk
        let failure_risk = if self.uptime_history.len() >= 3 {
            let prediction = self
                .failure_predictor
                .predict_next_failure(&self.uptime_history, self.current_uptime);
            1.0 - prediction.next_hour_survival
        } else {
            0.0 // Unknown
        };

        // Estimate MTBF
        let mtbf = if self.uptime_history.is_empty() {
            self.current_uptime
        } else {
            self.uptime_history.iter().sum::<f64>() / self.uptime_history.len() as f64
        };

        SLAReport {
            availability,
            p99_latency,
            mtbf,
            health_score,
            circuit_state: self.circuit_state,
            failure_risk,
        }
    }
}

struct CircuitAction {
    new_state: CircuitState,
    reason: String,
}

fn main() {
    let mut system = ReliabilitySystem::new();
    let mut rng = new_rng();

    // Simulate service behavior
    println!("=== Service Reliability Monitoring ===\n");

    for hour in 0..24 {
        println!("Hour {}", hour);

        // Simulate varying conditions
        let base_success_rate = match hour {
            0..=6 => 0.99,   // Low traffic, stable
            7..=9 => 0.95,   // Morning spike
            10..=14 => 0.98, // Normal
            15..=17 => 0.90, // Afternoon issues
            18..=20 => 0.85, // Evening problems
            _ => 0.95,
        };

        // Process requests for this hour
        for _ in 0..3600 {
            let success = rng.f64() < base_success_rate;
            let latency = if success {
                gamma(2.0, 0.01).sample(&mut rng) // ~20ms mean
            } else {
                1000.0 // Timeout
            };

            let result = RequestResult {
                success,
                latency_ms: latency,
                timestamp: hour as f64,
            };

            if let Some(action) = system.process_request(result) {
                println!(
                    "  🔄 Circuit breaker: {:?} ({})",
                    action.new_state, action.reason
                );
            }
        }

        // Hourly report
        let report = system.generate_sla_report();
        println!("  📊 Availability: {:.2%}", report.availability);
        println!("  ⏱️  P99 latency: {:.0}ms", report.p99_latency);
        println!("  💚 Health score: {:.2}", report.health_score);
        println!("  ⚠️  Failure risk: {:.1%}", report.failure_risk);
        println!();
    }
}
```

## What You Learned

✅ Modeled service health as a dynamic system
✅ Predicted failures using survival analysis
✅ Built smart circuit breakers with uncertainty
✅ Created comprehensive SLA monitoring

## Production Tips

1. **Tune weights**: Adjust health score weights based on your service
2. **Adaptive thresholds**: Learn normal behavior per time-of-day
3. **Multi-level breakers**: Different thresholds for different operations
4. **Graceful degradation**: Serve cached/partial results when unhealthy

## Next Steps

- Add dependency tracking (upstream/downstream services)
- Model cascading failures
- Implement predictive auto-scaling
- Add cost-aware SLA optimization

← Back to [Tutorials](README.md) | [Examples](../../aleator/examples/)
