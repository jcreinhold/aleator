//! Guide to using static vs dynamic addresses in Aleator
//!
//! This example demonstrates when and how to use different address types
//! for optimal performance in probabilistic models.

use aleator::address::Address;
use aleator::context::Context;
use aleator_core::backend::NativeBackend;
use aleator_core::distributions::normal;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = NativeBackend::<f64>::new();

    println!("=== Aleator Address System Usage Guide ===\n");

    // Example 1: Static addresses for fixed model parameters
    println!("1. Static Addresses (Best Performance):");
    println!("   Use when parameter names are known at compile time.\n");

    let mut ctx = Context::new(backend.clone());
    let dist = normal(&backend, 0.0, 1.0);

    // Good: Zero allocation with string literals (automatically creates static addresses)
    let start = Instant::now();
    for _ in 0..10_000 {
        let _bias = ctx.sample("bias", &dist)?; // String literal → static address
    }
    let static_time = start.elapsed();
    println!("   Static address time: {static_time:?}");

    // Example 2: Dynamic addresses for runtime-computed names
    println!("\n2. Dynamic Addresses (Necessary for Runtime Names):");
    println!("   Use when names must be computed at runtime.\n");

    let mut ctx = Context::new(backend.clone());

    // Necessary when name is computed
    let start = Instant::now();
    for i in 0..10_000 {
        let name = format!("param_{}", i % 100);
        let _param = ctx.sample(&name, &dist)?;
    }
    let dynamic_time = start.elapsed();
    println!("   Dynamic address time: {dynamic_time:?}");

    // Example 3: Indexed addresses for array-like parameters
    println!("\n3. Indexed Addresses (Efficient for Loops):");
    println!("   Use for array-like parameters instead of format!().\n");

    let mut ctx = Context::new(backend.clone());

    // Good: Avoids string allocation in loops using tuples
    let start = Instant::now();
    for i in 0u32..10_000u32 {
        let _weight = ctx.sample(("weights", i), &dist)?; // Tuple → indexed address
    }
    let indexed_time = start.elapsed();
    println!("   Indexed address time: {indexed_time:?}");

    // Example 4: Hierarchical models
    println!("\n4. Hierarchical Addresses (Model Structure):");
    println!("   Use scopes for nested model components.\n");

    let mut ctx = Context::new(backend);

    // Model structure using ergonomic scope interface
    ctx.enter_scope("encoder");
    let _enc_weight = ctx.sample("weight", &dist)?; // String literal → static address
    let _enc_bias = ctx.sample("bias", &dist)?; // String literal → static address

    ctx.enter_scope("attention"); // Now in "encoder/attention"
    let _attn_q = ctx.sample("query", &dist)?; // String literal → static address
    let _attn_k = ctx.sample("key", &dist)?; // String literal → static address
    ctx.exit_scope(); // Back to "encoder"

    ctx.exit_scope(); // Back to root

    println!("   Created addresses: encoder/weight, encoder/bias,");
    println!("                      encoder/attention/query, encoder/attention/key");

    // Example 5: Building addresses programmatically
    println!("\n5. Programmatic Address Building:");
    println!("   Use Address methods directly for complex scenarios.\n");

    // Build addresses without string concatenation
    let model = Address::static_addr("model");
    let layer1 = Address::static_addr("layer1");
    let weights = Address::static_addr("weights");

    // Hierarchical composition
    let layer1_weights = Address::hierarchical(Address::hierarchical(model, layer1), weights);
    println!("   Built address: {layer1_weights}");

    // Indexed composition
    let weight_5 = Address::indexed(layer1_weights, 5);
    println!("   Indexed address: {weight_5}");

    // Performance comparison
    println!("\n=== Performance Summary ===");
    println!("Static addresses:  {static_time:?} (baseline)");
    println!(
        "Dynamic addresses: {dynamic_time:?} ({:.1}x slower)",
        dynamic_time.as_secs_f64() / static_time.as_secs_f64()
    );
    println!(
        "Indexed addresses: {indexed_time:?} ({:.1}x slower)",
        indexed_time.as_secs_f64() / static_time.as_secs_f64()
    );

    println!("\n✓ Use static addresses whenever possible for best performance!");
    println!("✓ Use indexed addresses for loops instead of format!()");
    println!("✓ Only use dynamic addresses when necessary");

    Ok(())
}
