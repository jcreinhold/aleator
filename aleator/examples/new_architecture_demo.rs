//! Demonstration of the new context-based probabilistic programming architecture.
//!
//! This example shows how the new architecture provides a simple, high-performance
//! interface for probabilistic programming while maintaining mathematical correctness
//! and enabling future gradient-based algorithms.
#![allow(clippy::arithmetic_side_effects)]

use aleator::context::Context;
use aleator::inference::{InferenceConfig, infer};
use aleator::scalar::{Scalar, SimpleScalar};
use aleator_core::distributions::factory::{beta, normal, uniform};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("🎲 Aleator New Architecture Demo");
    println!("================================\n");

    // Example 1: Simple Prior Sampling
    println!("1. Simple Prior Sampling");
    println!("------------------------");

    let result = infer(
        |ctx: &mut Context<SimpleScalar>| {
            let height = ctx.sample("height", &normal(170.0, 10.0))?; // cm
            let weight = ctx.sample("weight", &normal(70.0, 15.0))?; // kg
            Ok((height.to_f64(), weight.to_f64()))
        },
        InferenceConfig::new(5).with_seed(42),
    )?;

    for (i, (height, weight)) in result.samples.iter().enumerate() {
        println!("  Person {}: height={:.1}cm, weight={:.1}kg", i + 1, height, weight);
    }
    println!("  Elapsed: {:.3}s", result.elapsed_secs);
    println!();

    // Example 2: Hierarchical Model
    println!("2. Hierarchical Model (Software Performance)");
    println!("--------------------------------------------");

    let result = infer(
        |ctx: &mut Context<SimpleScalar>| {
            ctx.with_scope("performance_model", |ctx| {
                // Global system parameters
                let base_latency = ctx.sample("base_latency", &normal(100.0, 20.0))?; // ms
                let load_factor = ctx.sample("load_factor", &beta(2.0, 5.0))?;

                // Service-specific latencies
                ctx.with_scope("services", |ctx| {
                    let api_overhead = ctx.sample("api", &normal(5.0, 2.0))?;
                    let db_overhead = ctx.sample("database", &normal(20.0, 10.0))?;
                    let cache_hit_rate = ctx.sample("cache_hit_rate", &beta(8.0, 2.0))?;

                    let total_latency = base_latency.to_f64().mul_add(
                        load_factor.to_f64(),
                        db_overhead.to_f64().mul_add(
                            1.0 - cache_hit_rate.to_f64(),
                            base_latency.to_f64() + api_overhead.to_f64(),
                        ),
                    );

                    Ok((total_latency, cache_hit_rate.to_f64()))
                })
            })
        },
        InferenceConfig::new(3).with_seed(123),
    )?;

    for (i, (latency, cache_rate)) in result.samples.iter().enumerate() {
        println!(
            "  Sample {}: latency={:.1}ms, cache_hit_rate={:.1}%",
            i + 1,
            latency,
            cache_rate * 100.0
        );
    }
    println!();

    // Example 3: Bayesian A/B Testing Setup
    println!("3. Bayesian A/B Testing (with Observations)");
    println!("-------------------------------------------");

    let result = infer(
        |ctx: &mut Context<SimpleScalar>| {
            // Prior beliefs about conversion rates
            let control_rate = ctx.sample("control_conversion", &beta(1.0, 1.0))?;
            let treatment_rate = ctx.sample("treatment_conversion", &beta(1.0, 1.0))?;

            // Simulate observing some data
            // Control: 45 conversions out of 1000 visitors
            // Treatment: 62 conversions out of 1000 visitors
            for i in 0..45 {
                ctx.observe(
                    &format!("control_success_{i}"),
                    &uniform(0.0, 1.0),
                    control_rate.to_f64() - 0.01,
                )?; // Roughly simulate binary outcome
            }

            for i in 0..62 {
                ctx.observe(
                    &format!("treatment_success_{i}"),
                    &uniform(0.0, 1.0),
                    treatment_rate.to_f64() - 0.01,
                )?;
            }

            let lift = treatment_rate.to_f64() - control_rate.to_f64();
            Ok((control_rate.to_f64(), treatment_rate.to_f64(), lift))
        },
        InferenceConfig::new(3).with_seed(456),
    )?;

    for (i, (control, treatment, lift)) in result.samples.iter().enumerate() {
        println!(
            "  Sample {}: control={:.1}%, treatment={:.1}%, lift={:.1}%",
            i + 1,
            control * 100.0,
            treatment * 100.0,
            lift * 100.0
        );
    }

    if let Some(mean_log_prob) = result.diagnostics.mean_log_prob {
        println!("  Mean log probability: {mean_log_prob:.2}");
    }
    println!();

    // Example 4: Software Engineering - Cache Hit Rate Modeling
    println!("4. Cache Performance Modeling");
    println!("----------------------------");

    let result = infer(
        |ctx: &mut Context<SimpleScalar>| {
            ctx.with_scope("cache_system", |ctx| {
                // Cache parameters
                let cache_size_gb = ctx.sample("cache_size", &normal(8.0, 2.0))?;
                let request_rate = ctx.sample("requests_per_sec", &normal(1000.0, 200.0))?;
                let data_locality = ctx.sample("locality_factor", &beta(3.0, 2.0))?;

                // Performance metrics derived from cache parameters
                let hit_rate = (cache_size_gb.to_f64() / 10.0).min(0.95) * data_locality.to_f64();
                let avg_response_time = (1.0_f64 - hit_rate).mul_add(200.0, 50.0); // ms
                let throughput = request_rate.to_f64() / (1.0 + avg_response_time / 1000.0);

                Ok((hit_rate * 100.0, avg_response_time, throughput))
            })
        },
        InferenceConfig::new(4).with_seed(789),
    )?;

    for (i, (hit_rate, response_time, throughput)) in result.samples.iter().enumerate() {
        println!(
            "  Config {}: hit_rate={:.1}%, response_time={:.1}ms, throughput={:.0} req/s",
            i + 1,
            hit_rate,
            response_time,
            throughput
        );
    }
    println!();

    println!("✅ Demo completed successfully!");
    println!("🚀 The new architecture provides:");
    println!("   • Simple, idiomatic Rust interface");
    println!("   • Zero-cost abstractions via generic specialization");
    println!("   • Mathematical correctness with proper error handling");
    println!("   • Foundation for gradient-based algorithms (HMC/NUTS/VI)");
    println!("   • Easy integration with business applications");

    Ok(())
}
