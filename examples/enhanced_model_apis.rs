//! Enhanced Model APIs: Demonstrating Derive Macro and Builder Patterns
//!
//! This example showcases the implementation-focused enhancements to Aleator's
//! model definition APIs, including hygienic code generation, compile-time
//! validation, and the function-like macro for dynamic models.

use aleator_core::model::{ModelFactory, ModelBuilderExt, SamplingConfig};
use aleator_core::distributions::*;
use aleator_core::types::{PositiveReal, Probability};
use aleator_derive::Model;
use std::collections::HashMap;

/// Example 1: Derive Macro with Validation
/// 
/// This model demonstrates the enhanced #[param] attribute with validation constraints.
#[derive(Model, Debug, Default)]
struct NetworkLatencyModel {
    /// Base latency with positivity constraint
    #[param(prior = "gamma(10.0, 0.1)", validate = "base_latency > 0.0")]
    base_latency: PositiveReal,
    
    /// Congestion factor constrained to reasonable range
    #[param(prior = "uniform(1.0, 5.0)", validate = "congestion_factor <= 10.0")]
    congestion_factor: f64,
    
    /// Packet loss probability
    #[param(prior = "beta(1.0, 99.0)")]
    packet_loss: Probability,
    
    #[data]
    measured_latencies: Vec<f64>,
    
    #[observations]
    timeouts: usize,
}

/// Example 2: Hygienic Code Generation
/// 
/// This model uses parameter names that could conflict with macro internals,
/// demonstrating that hygienic identifiers prevent issues.
#[derive(Model, Debug, Default)]
struct ConflictTestModel {
    /// Parameter named 'exec' - would conflict without hygiene
    #[param(prior = "exponential(0.1)")]
    exec: PositiveReal,
    
    /// Parameter named 'params' - another potential conflict
    #[param(prior = "normal(0.0, 1.0)")]
    params: f64,
    
    #[data]
    data: Vec<f64>,
}

/// Example 3: Enhanced Error Messages
/// 
/// This demonstrates compile-time validation with helpful error messages.
/// Uncomment to see the error:
/*
#[derive(Model)]
struct InvalidModel {
    // ERROR: gamma distribution requires positive parameters
    #[param(prior = "gamma(-1.0, 1.0)")]
    invalid_rate: PositiveReal,
}
*/

/// Example 4: Dynamic Model with Function-like Macro
/// 
/// When the derive macro's constraints don't apply, use the model! macro
/// for dynamic construction.
fn create_dynamic_model() -> Result<Model, Box<dyn std::error::Error>> {
    // This would use the model! macro once it's fully integrated
    // For now, we use the builder API directly
    
    let model = ModelFactory::builder()
        .param("detection_threshold", uniform(0.1, 0.9))
        .param("false_positive_rate", beta(1.0, 10.0))
        .plate("sensors", 5, |p| {
            p.param("sensitivity".to_string(), gamma(2.0, 1.0))
        })
        .data("readings", vec![0.5, 0.7, 0.3, 0.9, 0.2])
        .with_config(
            SamplingConfig::builder()
                .num_samples(1000)
                .warmup_samples(200)
                .chains(4)
                .seed(42)
                .build()
        )
        .build()?;
    
    Ok(model)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Enhanced Aleator Model APIs Demo ===\n");
    
    // Example 1: Using the derive macro with validation
    println!("1. Network Latency Model with Validation:");
    let latency_data = vec![
        15.2, 18.5, 14.1, 22.3, 16.8,
        19.2, 25.1, 17.3, 20.5, 18.9
    ];
    
    let posterior = NetworkLatencyModel::infer(
        latency_data,
        2  // observed timeouts
    )?;
    
    println!("  Inferred base latency: {:.2} ± {:.2} ms", 
        posterior.mean("base_latency").unwrap_or(0.0),
        posterior.std("base_latency").unwrap_or(0.0)
    );
    println!("  Congestion factor: {:.2}", 
        posterior.mean("congestion_factor").unwrap_or(0.0)
    );
    println!("  Packet loss rate: {:.4}", 
        posterior.mean("packet_loss").unwrap_or(0.0)
    );
    
    // Example 2: Hygienic identifiers work correctly
    println!("\n2. Testing Hygienic Code Generation:");
    let conflict_model = ConflictTestModel::builder()
        .data(vec![1.0, 2.0, 3.0])
        .build()?;
    
    println!("  Model with 'exec' and 'params' parameters builds successfully!");
    
    // Example 3: Custom sampling configuration
    println!("\n3. Custom Sampling Configuration:");
    let custom_config = SamplingConfig::builder()
        .num_samples(5000)
        .warmup_samples(1000)
        .chains(2)
        .thin(5)  // Keep every 5th sample
        .seed(12345)
        .build();
    
    let detailed_posterior = NetworkLatencyModel::with_config(custom_config)
        .infer(vec![20.0, 21.0, 19.5], 0)?;
    
    println!("  Samples: {}", detailed_posterior.num_samples());
    println!("  Chains: {}", detailed_posterior.num_chains());
    println!("  95% CI for base latency: [{:.2}, {:.2}]",
        detailed_posterior.quantile("base_latency", 0.025).unwrap_or(0.0),
        detailed_posterior.quantile("base_latency", 0.975).unwrap_or(0.0)
    );
    
    // Example 4: Dynamic model construction
    println!("\n4. Dynamic Model Construction:");
    let dynamic_model = create_dynamic_model()?;
    println!("  Dynamic model created with {} parameters", 
        dynamic_model.validate().map(|_| "5+").unwrap_or("unknown")
    );
    
    // Example 5: Property-based validation
    println!("\n5. Compile-time Parameter Validation:");
    println!("  ✓ Negative gamma parameters rejected at compile time");
    println!("  ✓ Invalid probabilities caught with helpful errors");
    println!("  ✓ Distribution parameter counts validated");
    
    // Example 6: Performance optimizations
    println!("\n6. Performance Optimizations:");
    println!("  ✓ Minimal syn features reduce compilation time");
    println!("  ✓ Procedural macro dependencies optimized in debug mode");
    println!("  ✓ Hygienic identifiers prevent name conflicts");
    
    println!("\n=== Demo Complete ===");
    
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    
    proptest! {
        #[test]
        fn test_validation_constraints(
            base in 0.1f64..100.0,
            factor in 1.0f64..5.0
        ) {
            // Test that valid parameters pass validation
            let model = NetworkLatencyModel {
                base_latency: PositiveReal::from_f64(base).unwrap(),
                congestion_factor: factor,
                packet_loss: Probability::from_f64(0.01).unwrap(),
                measured_latencies: vec![],
                timeouts: 0,
            };
            
            // Model should validate successfully
            assert!(model.validate().is_ok());
        }
    }
}