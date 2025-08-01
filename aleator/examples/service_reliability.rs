//! # Service Reliability Engineering
//!
//! A practical example of using probabilistic methods for service reliability:
//! - Circuit breaker decisions
//! - Failover strategies
//! - SLA calculations
//! - Health score modeling
//!
//! Run with: `cargo run --example service_reliability`

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::cast_possible_wrap)]
#![allow(clippy::indexing_slicing)]

use aleator::prelude::*;

/// Service health metrics
#[derive(Debug, Clone)]
struct ServiceHealth {
    name: String,
    /// Recent success/failure history (true = success)
    history: Vec<bool>,
    /// Response times for successful requests
    response_times: Vec<f64>,
    /// Current circuit breaker state
    circuit_state: CircuitState,
    /// Time when circuit was opened
    circuit_opened_at: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum CircuitState {
    Closed,   // Normal operation
    Open,     // Failing, reject all requests
    HalfOpen, // Testing if service recovered
}

impl ServiceHealth {
    fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            history: Vec::new(),
            response_times: Vec::new(),
            circuit_state: CircuitState::Closed,
            circuit_opened_at: None,
        }
    }

    /// Record a request outcome
    fn record(&mut self, success: bool, response_time_ms: Option<f64>, current_time: u64) {
        self.history.push(success);
        if self.history.len() > 100 {
            self.history.remove(0);
        }

        if let Some(time) = response_time_ms {
            self.response_times.push(time);
            if self.response_times.len() > 100 {
                self.response_times.remove(0);
            }
        }

        // Update circuit breaker state
        self.update_circuit_state(current_time);
    }

    /// Calculate current success rate
    fn success_rate(&self) -> f64 {
        if self.history.is_empty() {
            return 1.0; // Assume healthy if no history
        }

        let successes = self.history.iter().filter(|&&x| x).count();
        successes as f64 / self.history.len() as f64
    }

    /// Calculate p95 response time
    fn p95_response_time(&self) -> Option<f64> {
        if self.response_times.len() < 20 {
            return None;
        }

        let mut sorted = self.response_times.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = (sorted.len() as f64 * 0.95) as usize;
        Some(sorted[idx.min(sorted.len() - 1)])
    }

    /// Update circuit breaker state based on recent performance
    fn update_circuit_state(&mut self, current_time: u64) {
        match self.circuit_state {
            CircuitState::Closed => {
                // Check if we should open the circuit
                let recent_history: Vec<bool> = self.history.iter().rev().take(10).copied().collect();
                if recent_history.len() >= 5 {
                    let failures = recent_history.iter().filter(|&&x| !x).count();
                    if failures >= 5 {
                        self.circuit_state = CircuitState::Open;
                        self.circuit_opened_at = Some(current_time);
                    }
                }
            }
            CircuitState::Open => {
                // Check if enough time has passed to try half-open
                if let Some(opened_at) = self.circuit_opened_at {
                    if current_time - opened_at > 30 {
                        // 30 second timeout
                        self.circuit_state = CircuitState::HalfOpen;
                    }
                }
            }
            CircuitState::HalfOpen => {
                // If recent request succeeded, close circuit
                if let Some(&success) = self.history.last() {
                    if success {
                        self.circuit_state = CircuitState::Closed;
                        self.circuit_opened_at = None;
                    } else {
                        // Failed again, reopen
                        self.circuit_state = CircuitState::Open;
                        self.circuit_opened_at = Some(current_time);
                    }
                }
            }
        }
    }
}

/// Calculate probability of meeting SLA
fn calculate_sla_probability(
    success_rate: f64,
    current_uptime_percent: f64,
    hours_remaining: f64,
    sla_target: f64,
) -> f64 {
    // How many hours of uptime needed to meet SLA?
    let total_hours = hours_remaining / (1.0 - current_uptime_percent);
    let required_uptime_hours =
        sla_target.mul_add(total_hours, -(current_uptime_percent * (total_hours - hours_remaining)));
    let required_success_rate = required_uptime_hours / hours_remaining;

    // Model future performance as Beta distribution based on recent history
    // Using Bayesian approach with uninformative prior
    let successes = (success_rate * 100.0) as u32;
    let failures = 100 - successes;

    let dist = beta(f64::from(successes + 1), f64::from(failures + 1));

    // Calculate probability of achieving required success rate
    let mut rng = new_rng();
    let samples = 10000;
    let mut meets_sla = 0;

    for _ in 0..samples {
        let future_rate = dist.sample(&mut rng);
        if future_rate >= required_success_rate {
            meets_sla += 1;
        }
    }

    f64::from(meets_sla) / f64::from(samples)
}

/// Weighted health score combining multiple factors
fn calculate_health_score(service: &ServiceHealth) -> f64 {
    let success_weight: f64 = 0.5;
    let latency_weight: f64 = 0.3;
    let circuit_weight: f64 = 0.2;

    // Success rate component (0-1)
    let success_score = service.success_rate();

    // Latency component (1 = good, 0 = bad)
    let latency_score = if let Some(p95) = service.p95_response_time() {
        // Score based on response time thresholds
        if p95 < 100.0 {
            1.0
        } else if p95 < 500.0 {
            1.0 - (p95 - 100.0) / 400.0
        } else {
            0.0
        }
    } else {
        0.5 // No data, assume medium
    };

    // Circuit breaker component
    let circuit_score = match service.circuit_state {
        CircuitState::Closed => 1.0,
        CircuitState::HalfOpen => 0.5,
        CircuitState::Open => 0.0,
    };

    circuit_weight.mul_add(
        circuit_score,
        success_weight.mul_add(success_score, latency_weight * latency_score),
    )
}

/// Intelligent load balancing based on health scores
fn select_service_endpoint(services: &[ServiceHealth]) -> Option<usize> {
    if services.is_empty() {
        return None;
    }

    // Calculate health scores
    let scores: Vec<f64> = services.iter().map(calculate_health_score).collect();

    // Filter out services with open circuits
    let available_indices: Vec<usize> = services
        .iter()
        .enumerate()
        .filter(|(_, s)| s.circuit_state != CircuitState::Open)
        .map(|(i, _)| i)
        .collect();

    if available_indices.is_empty() {
        // All circuits open, pick the best one anyway
        return scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i);
    }

    // Weighted random selection based on health scores
    let available_scores: Vec<f64> = available_indices.iter().map(|&i| scores[i]).collect();

    let total_score: f64 = available_scores.iter().sum();
    if total_score == 0.0 {
        // All scores are 0, pick randomly
        return Some(available_indices[0]);
    }

    // Weighted selection
    let mut rng = new_rng();
    let r = rng.f64() * total_score;
    let mut cumsum = 0.0;

    for (idx, &score) in available_scores.iter().enumerate() {
        cumsum += score;
        if r <= cumsum {
            return Some(available_indices[idx]);
        }
    }

    Some(available_indices[available_indices.len() - 1])
}

/// Simulate service behavior
fn simulate_service_request(service: &ServiceHealth, base_failure_rate: f64) -> (bool, Option<f64>) {
    let mut rng = new_rng();

    // Simulate varying failure patterns
    let failure_rate = if service.history.len() > 50 {
        // If many recent failures, service is degraded
        let recent_failures = service.history.iter().rev().take(10).filter(|&&x| !x).count();
        (recent_failures as f64).mul_add(0.05, base_failure_rate)
    } else {
        base_failure_rate
    };

    let success = rng.f64() > failure_rate;

    let response_time = if success {
        // Log-normal distribution for response times
        let log_mean = 3.5; // ~33ms median
        let log_std = 0.8;
        let normal_val = normal(log_mean, log_std).sample(&mut rng);
        Some(normal_val.exp())
    } else {
        None
    };

    (success, response_time)
}

/// Demonstrate circuit breaker behavior
fn circuit_breaker_demo() {
    println!("=== Circuit Breaker Demo ===\n");

    let mut service = ServiceHealth::new("API Service");
    let mut time = 0u64;

    println!("Simulating service with intermittent failures...\n");

    for phase in 0..4 {
        let phase_name = match phase {
            0 => "Healthy",
            1 => "Degrading",
            2 => "Failing",
            3 => "Recovering",
            _ => "Unknown",
        };

        let failure_rate = match phase {
            0 => 0.01, // 1% failure
            1 => 0.3,  // 30% failure
            2 => 0.8,  // 80% failure
            3 => 0.05, // 5% failure
            _ => 0.1,
        };

        println!("Phase: {} (failure rate: {:.0}%)", phase_name, failure_rate * 100.0);

        for _ in 0..30 {
            let (success, response_time) = simulate_service_request(&service, failure_rate);
            service.record(success, response_time, time);

            if time % 10 == 0 {
                println!(
                    "  t={:3}: Success rate: {:.0}%, Circuit: {:?}",
                    time,
                    service.success_rate() * 100.0,
                    service.circuit_state
                );
            }

            time += 1;
        }
        println!();
    }
}

/// Demonstrate SLA calculation
fn sla_calculation_demo() {
    println!("\n=== SLA Probability Calculator ===\n");

    let scenarios = vec![
        ("Good month", 0.995, 0.994, 720.0, 0.999),
        ("Bad start", 0.98, 0.985, 600.0, 0.999),
        ("Recovery needed", 0.999, 0.990, 168.0, 0.995),
        ("Critical", 0.95, 0.980, 72.0, 0.99),
    ];

    println!("{:<15} | Current | Target | Hours | P(Meet SLA)", "Scenario");
    println!("{:-<60}", "");

    for (name, current_rate, current_uptime, hours_left, sla_target) in scenarios {
        let prob = calculate_sla_probability(current_rate, current_uptime, hours_left, sla_target);

        println!(
            "{:<15} | {:.1}%  | {:.1}% | {:>5} | {:.1}%",
            name,
            current_uptime * 100.0,
            sla_target * 100.0,
            hours_left as u32,
            prob * 100.0
        );
    }

    println!("\nInsights:");
    println!("• Early problems are easier to recover from");
    println!("• Current performance predicts future reliability");
    println!("• Time remaining greatly affects recovery probability");
}

/// Demonstrate intelligent load balancing
fn load_balancing_demo() {
    println!("\n=== Intelligent Load Balancing ===\n");

    let mut services = vec![
        ServiceHealth::new("Service A"),
        ServiceHealth::new("Service B"),
        ServiceHealth::new("Service C"),
    ];

    // Simulate different health conditions
    let patterns = [
        vec![0.05, 0.05, 0.05], // All healthy
        vec![0.05, 0.5, 0.05],  // B degraded
        vec![0.05, 0.9, 0.7],   // B failing, C degraded
        vec![0.05, 0.05, 0.05], // Recovery
    ];

    println!("Simulating load balancing decisions...\n");

    for (phase, failure_rates) in patterns.iter().enumerate() {
        println!("Phase {}: ", phase + 1);

        // Generate some history
        for _ in 0..20 {
            for (service, &failure_rate) in services.iter_mut().zip(failure_rates) {
                let (success, response_time) = simulate_service_request(service, failure_rate);
                service.record(success, response_time, phase as u64 * 20);
            }
        }

        // Show health scores
        for service in &services {
            let score = calculate_health_score(service);
            println!(
                "  {}: Health={:.0}%, Success={:.0}%, Circuit={:?}",
                service.name,
                score * 100.0,
                service.success_rate() * 100.0,
                service.circuit_state
            );
        }

        // Make routing decisions
        let mut selections = vec![0; services.len()];
        for _ in 0..1000 {
            if let Some(idx) = select_service_endpoint(&services) {
                selections[idx] += 1;
            }
        }

        println!(
            "  Load distribution: A={:.0}%, B={:.0}%, C={:.0}%\n",
            f64::from(selections[0]) / 10.0,
            f64::from(selections[1]) / 10.0,
            f64::from(selections[2]) / 10.0
        );
    }
}

/// Calculate required redundancy for target availability
fn redundancy_calculation() {
    println!("\n=== Redundancy Requirements ===\n");

    let component_reliability: f64 = 0.99; // 99% uptime per component
    let target_availabilities: Vec<f64> = vec![0.999, 0.9999, 0.99999];

    println!("Component reliability: {:.1}%\n", component_reliability * 100.0);
    println!("Target      | Min Components | Availability");
    println!("------------|----------------|-------------");

    for &target in &target_availabilities {
        // Calculate minimum redundancy needed
        // P(all fail) = (1-p)^n < 1-target
        // n > log(1-target) / log(1-p)

        let min_components = (1.0 - target).log(1.0 - component_reliability).ceil() as u32;

        // Verify calculation
        let actual_availability = 1.0 - (1.0 - component_reliability).powi(min_components as i32);

        println!(
            "{:.3}%     | {:>14} | {:.5}%",
            target * 100.0,
            min_components,
            actual_availability * 100.0
        );
    }

    println!("\nNote: This assumes independent failures.");
}

fn main() {
    println!("=== Service Reliability Engineering ===\n");

    // Demo 1: Circuit breakers
    circuit_breaker_demo();

    // Demo 2: SLA calculations
    sla_calculation_demo();

    // Demo 3: Load balancing
    load_balancing_demo();

    // Demo 4: Redundancy planning
    redundancy_calculation();

    println!("\n=== Key Insights ===");
    println!("• Circuit breakers prevent cascade failures");
    println!("• SLA compliance depends on current state and time remaining");
    println!("• Health-based load balancing improves overall reliability");
    println!("• Redundancy requirements grow logarithmically with availability targets");
    println!("• Probabilistic methods help make better operational decisions");
}
