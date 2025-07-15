//! # Aleator Model Definition Tutorial
//!
//! This tutorial shows how to define probabilistic models in Aleator, progressing from simple to complex software engineering problems.
//!
//! ## Table of Contents
//!
//! 1. [Quick Start: Your First Model](#quick-start)
//! 2. [From Deterministic to Probabilistic](#from-deterministic-to-probabilistic)
//! 3. [Two APIs: Derive vs Builder](#two-apis)
//! 4. [Real-World Examples](#real-world-examples)
//! 5. [Numerical Stability](#numerical-stability)

// Quick Start: Your First Model
// =============================

/// Let's model a simple A/B test for a new feature rollout
#[cfg(feature = "derive")]
mod quick_start {
    use aleator_derive::Model;
    use aleator_core::types::Probability;

    #[derive(Model)]
    struct FeatureRollout {
        #[param(prior = "beta(1.0, 1.0)")]  // Uniform prior: no preference
        conversion_rate: Probability,
        
        #[data]
        user_interactions: Vec<Interaction>,
        
        #[observations]
        conversions: usize,
    }

    struct Interaction {
        user_id: String,
        timestamp: f64,
        converted: bool,
    }

    fn example() {
        // Infer the true conversion rate from data
        let interactions = vec![/* ... */];
        let conversions = 45;
        
        let posterior = FeatureRollout::infer(interactions, conversions).unwrap();
        
        println!("Estimated conversion rate: {:.1%}", 
                 posterior.mean("conversion_rate").unwrap());
    }
}

// From Deterministic to Probabilistic
// ===================================

/// Traditional Approach: Fixed Thresholds
mod deterministic {
    // Deterministic circuit breaker
    fn should_trip_circuit(failure_rate: f64) -> bool {
        failure_rate > 0.5  // Hard-coded threshold
    }
}

/// Probabilistic Approach: Learn from Data
#[cfg(feature = "derive")]
mod probabilistic {
    use aleator_derive::Model;
    use aleator_core::types::{PositiveReal, Probability};
    use aleator_core::model::Posterior;

    #[derive(Model)]
    struct AdaptiveCircuitBreaker {
        #[param(prior = "beta(1.0, 10.0)")]  // Prior: failures are rare
        failure_probability: Probability,
        
        #[param(prior = "gamma(2.0, 0.1)")]  // Recovery time distribution
        mean_recovery_time: PositiveReal,
        
        #[data]
        recent_requests: Vec<RequestOutcome>,
        
        #[observations]
        total_failures: usize,
    }

    struct RequestOutcome {
        success: bool,
        latency_ms: f64,
    }

    impl AdaptiveCircuitBreaker {
        fn should_trip(&self, posterior: &Posterior<Self>) -> bool {
            // Trip if we're 95% confident failure rate > 30%
            posterior.quantile("failure_probability", 0.05).unwrap() > 0.3
        }
        
        fn expected_recovery_time(&self, posterior: &Posterior<Self>) -> f64 {
            posterior.mean("mean_recovery_time").unwrap()
        }
    }
}

// Two APIs: Derive vs Builder
// ===========================

/// Derive Macro: Best for Static Models
/// Use the derive macro when your model structure is known at compile time:
#[cfg(feature = "derive")]
mod derive_api {
    use aleator_derive::Model;
    use aleator_core::types::{PositiveReal, Probability};

    #[derive(Model)]
    struct CachePerformance {
        #[param(prior = "exponential(0.1)")]
        staleness_rate: PositiveReal,
        
        #[param(prior = "beta(0.8, 0.2)")]  // Prior: 80% hit rate
        hit_probability: Probability,
        
        #[data]
        cache_operations: Vec<CacheOp>,
    }

    struct CacheOp {
        key: String,
        hit: bool,
        age_seconds: f64,
    }
}

/// Builder API: Best for Dynamic Models
/// Use the builder when model structure depends on runtime information:
#[cfg(feature = "std")]
mod builder_api {
    use aleator_core::model::{ModelFactory, ModelBuilderExt};
    use aleator_core::distributions::{beta, gamma};
    
    fn dynamic_model_example() {
        // Build a model for N microservices dynamically
        let services = discover_services();  // Runtime service discovery
        
        let mut model = ModelFactory::builder()
            .param("system_health", beta(0.99, 0.01));  // Overall system health
        
        // Add a parameter for each discovered service
        for service in &services {
            model = model
                .param(format!("{}_latency", service.name), gamma(5.0, 0.1))
                .param(format!("{}_error_rate", service.name), beta(0.01, 0.99));
        }
        
        let compiled = model.build().unwrap();
    }
    
    fn discover_services() -> Vec<Service> {
        vec![]  // Placeholder
    }
    
    struct Service {
        name: String,
    }
}

// Real-World Examples
// ===================

/// 1. Race Condition Detection
/// Detect and quantify race conditions in concurrent systems:
#[cfg(feature = "derive")]
mod race_detection {
    use aleator_derive::Model;
    use aleator_core::types::{PositiveReal, Probability};

    #[derive(Model)]
    struct RaceConditionDetector {
        #[param(prior = "beta(1.0, 100.0)")]  // Prior: races are very rare
        race_probability: Probability,
        
        #[param(prior = "gamma(2.0, 0.01)")]  // Lock contention time
        mean_lock_wait_ms: PositiveReal,
        
        #[data]
        thread_traces: Vec<ThreadTrace>,
        
        #[observations]
        detected_races: usize,
    }

    struct ThreadTrace {
        thread_id: usize,
        timestamp: f64,
        operation: String,
    }

    fn usage_in_testing() {
        let traces = collect_thread_traces();
        let suspicious_count = count_suspicious_behaviors();
        
        let detector = RaceConditionDetector::infer(traces, suspicious_count).unwrap();
        
        if detector.mean("race_probability").unwrap() > 0.001 {
            println!("⚠️  Potential race condition detected!");
        }
    }
    
    fn collect_thread_traces() -> Vec<ThreadTrace> { vec![] }
    fn count_suspicious_behaviors() -> usize { 0 }
}

/// 2. Intelligent Load Balancing
/// Learn optimal routing weights from system behavior:
#[cfg(feature = "std")]
mod load_balancing {
    use aleator_core::model::{ModelFactory, ModelBuilderExt, Posterior};
    use aleator_core::distributions::{beta, gamma, normal};
    
    fn intelligent_load_balancer() {
        let servers = vec!["server1", "server2", "server3"];
        
        let load_balancer = ModelFactory::builder()
            .param("global_latency", gamma(10.0, 0.1))
            .plate("servers", servers.len(), |s| {
                s.param(format!("server_{}_capacity", s.index), gamma(100.0, 0.1))
                 .param(format!("server_{}_reliability", s.index), beta(0.99, 0.01))
                 // In real implementation, would observe request latencies here
            })
            .build()
            .unwrap();
        
        // Update routing weights based on learned parameters
        let posterior = load_balancer.infer().unwrap();
        update_routing_weights(&posterior);
    }
    
    fn update_routing_weights<M>(posterior: &Posterior<M>) {
        // Implementation would update actual load balancer config
    }
}

/// 3. LLM Behavior Modeling
/// Model and predict LLM response characteristics:
#[cfg(feature = "derive")]
mod llm_behavior {
    use aleator_derive::Model;
    use aleator_core::types::{PositiveReal, Probability};

    #[derive(Model)]
    struct LLMBehavior {
        #[param(prior = "gamma(500.0, 1.0)")]  // Mean ~500 tokens
        mean_response_length: PositiveReal,
        
        #[param(prior = "beta(0.9, 0.1)")]  // Usually coherent
        coherence_probability: Probability,
        
        #[param(prior = "normal(0.0, 0.2)")]  // Temperature effect
        temperature_sensitivity: f64,
        
        #[data]
        prompts: Vec<Prompt>,
        
        #[observations]
        responses: Vec<Response>,
    }

    struct Prompt {
        text: String,
        temperature: f64,
    }

    struct Response {
        text: String,
        token_count: usize,
        coherence_score: f64,
    }

    fn analyze_model_behavior() {
        let prompts = vec![/* collected prompts */];
        let responses = vec![/* observed responses */];
        
        // Learn model behavior patterns
        let behavior = LLMBehavior::infer(prompts, responses).unwrap();
        
        // Predict response characteristics for new prompt
        let expected_length = behavior.mean("mean_response_length").unwrap();
        let coherence_prob = behavior.mean("coherence_probability").unwrap();
        
        println!("Expected response: ~{} tokens, {:.0%} coherent", 
                 expected_length, coherence_prob);
    }
}

/// 4. Database Query Optimization
/// Learn query performance distributions:
#[cfg(feature = "std")]
mod database_optimization {
    use aleator_core::model::{ModelFactory, ModelBuilderExt};
    use aleator_core::distributions::{beta, gamma, bernoulli};
    
    fn query_performance_model() {
        let query_types = vec!["simple_select", "join", "aggregate"];
        
        let query_model = ModelFactory::builder()
            .param("index_effectiveness", beta(0.7, 0.3))
            .param("cache_hit_rate", beta(0.6, 0.4))
            .plate("query_types", query_types.len(), |q| {
                q.param(format!("type_{}_base_time", q.index), gamma(2.0, 0.01))
                 // In real implementation, would add conditional logic for index usage
            })
            .build()
            .unwrap();
        
        // Use learned parameters to optimize query planning
        let posterior = query_model.infer().unwrap();
        optimize_query_planner(&posterior);
    }
    
    fn optimize_query_planner<M>(posterior: &aleator_core::model::Posterior<M>) {
        // Would update query planner heuristics based on learned parameters
    }
}

// Numerical Stability
// ===================

/// Aleator ensures numerical stability through several mechanisms:
mod numerical_stability {
    /// 1. Log-Space Computations
    /// All probability calculations use log-space to prevent underflow:
    fn log_space_example() {
        // Internal implementation example
        fn log_prob(value: f64, mean: f64, std: f64) -> f64 {
            // Computes log(p(x)) directly, not log(compute_p(x))
            let z = (value - mean) / std;
            -0.5 * z * z - std.ln() - (2.0 * std::f64::consts::PI).sqrt().ln()
        }
    }
    
    /// 2. Parameter Validation
    /// Type-safe constraints prevent invalid parameters:
    #[cfg(feature = "std")]
    fn parameter_validation() {
        use aleator_core::types::{Probability, PositiveReal};
        
        // This returns None at runtime
        let p = Probability::new(1.5);  // None - out of range
        let rate = PositiveReal::new(-1.0);  // None - negative
        
        // Safe constructors panic with clear messages
        use aleator_core::distributions::gamma;
        // let dist = gamma(-1.0, 1.0);  // Panic: "Gamma distribution requires positive shape"
    }
    
    /// 3. Edge Case Handling
    /// All distributions handle edge cases gracefully:
    #[cfg(all(test, feature = "std"))]
    fn edge_case_tests() {
        use aleator_core::distributions::{exponential, gamma};
        use proptest::prelude::*;
        
        // Automatic handling of numerical edge cases
        let very_small = exponential(1e-10);  // ✓ Uses stable implementation
        let very_large = gamma(1e10, 1e-10);  // ✓ Switches to approximation
        
        // Property-based tests ensure correctness
        proptest! {
            #[test]
            fn gamma_never_panics(shape in 0.1..1e6, rate in 0.1..1e6) {
                let dist = gamma(shape, rate);
                let mut rng = rand::thread_rng();
                prop_assert!(dist.sample(&mut rng).is_finite());
            }
        }
    }
}

/// ## Next Steps
///
/// 1. **Inference Algorithms**: Learn about available inference methods
/// 2. **Custom Distributions**: Implement domain-specific distributions  
/// 3. **Performance Tuning**: Optimize sampling for production use
/// 4. **Integration**: Connect Aleator models to your monitoring/observability stack
///
/// Remember: Start simple with the derive macro, then graduate to the builder API 
/// as your models become more dynamic. Focus on solving real software engineering 
/// problems, not just statistical exercises.

fn main() {
    println!("This is a tutorial file. Run with `cargo test --example model_tutorial` to test the examples.");
}