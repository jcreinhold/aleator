//! Core Macro Infrastructure
//!
//! This example shows how the #[model] macro transforms sampling
//! statements to inject parameter names automatically.

use aleator_macros::model;

// Mock types for demonstration
struct Context;
struct Normal(f64, f64);

fn normal(mu: f64, sigma: f64) -> Normal {
    Normal(mu, sigma)
}

impl Context {
    fn sample_named(&mut self, name: &str, dist: &Normal) -> Result<f64, String> {
        println!("Sampling parameter '{}' from Normal({}, {})", name, dist.0, dist.1);
        Ok(1.0)
    }

    fn observe_named(&mut self, name: &str, dist: &Normal, value: f64) -> Result<(), String> {
        println!("Observing '{}' = {} from Normal({}, {})", name, value, dist.0, dist.1);
        Ok(())
    }
    
    fn observe(&mut self, dist: &Normal, value: f64) -> Result<(), String> {
        println!("Observing (unnamed) = {} from Normal({}, {})", value, dist.0, dist.1);
        Ok(())
    }
}

#[model]
fn bayesian_regression(ctx: &mut Context) -> Result<(), String> {
    // These sampling statements are automatically transformed:
    // ctx.sample(&normal(...)) becomes ctx.sample_named("slope", &normal(...))
    let slope = ctx.sample(&normal(0.0, 10.0))?;
    let intercept = ctx.sample(&normal(0.0, 10.0))?;
    let noise = ctx.sample(&normal(1.0, 1.0))?;

    // Underscore-prefixed names are still captured (transformed to observe_named("_obs1", ...))
    let _obs1 = ctx.observe(&normal(slope * 2.0 + intercept, noise), 5.0)?;
    
    // Single underscore is NOT transformed (stays as observe)
    let _ = ctx.observe(&normal(slope * 3.0 + intercept, noise), 7.0)?;

    Ok(())
}

fn main() {
    println!("Phase 1: Core Macro Infrastructure - COMPLETE\n");
    println!("The #[model] macro automatically transforms:");
    println!("  let x = ctx.sample(&dist)?");
    println!("Into:");
    println!("  let x = ctx.sample_named(\"x\", &dist)?\n");

    let mut ctx = Context;
    bayesian_regression(&mut ctx).unwrap();

    println!("\n✓ Phase 1 successfully transforms sampling statements");
    println!("✓ Parameter names are automatically extracted from let bindings");
    println!("✓ Both sample and observe methods are transformed");
}
