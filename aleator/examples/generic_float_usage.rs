//! # Generic Float Type Usage in Aleator
//!
//! This example demonstrates how to use different float types (f32, f64) with Aleator's
//! generic backend system. It covers both concrete and generic usage patterns.

use aleator::context::Context;
use aleator::inference::InferenceError;
use aleator::{CoreDistribution, bernoulli, beta, gamma, normal, uniform};
use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};

/// Example 1: Concrete f64 Usage (Most Common)
///
/// When using a concrete backend with f64, type inference works naturally
/// and you don't need explicit type annotations.
fn concrete_f64_example() {
    println!("=== Concrete f64 Usage ===");

    // Create an f64 backend (default and most common)
    let backend = NativeBackend::<f64>::new();

    // All numeric literals are inferred as f64
    let dist1 = normal(&backend, 0.0, 1.0); // 0.0 and 1.0 inferred as f64
    let _dist2 = beta(&backend, 2.0, 5.0); // 2.0 and 5.0 inferred as f64
    let _dist3 = uniform(&backend, -10.0, 10.0); // -10.0 and 10.0 inferred as f64

    // Sampling works naturally
    let mut rng = aleator_core::sampling::new_rng();
    let sample = dist1.sample(&mut rng).as_scalar();
    println!("Sample from N(0,1): {sample:.3}");
}

/// Example 2: Concrete f32 Usage (Memory Efficient)
///
/// When using f32 for memory efficiency, type inference still works well
/// with concrete backends.
fn concrete_f32_example() {
    println!("\n=== Concrete f32 Usage ===");

    // Create an f32 backend for memory efficiency
    let backend = NativeBackend::<f32>::new();

    // Literals are still inferred correctly with f32 backend
    let dist1 = normal(&backend, 0.0, 1.0); // 0.0 and 1.0 inferred as f32
    let _dist2 = gamma(&backend, 2.0, 1.0); // 2.0 and 1.0 inferred as f32

    // You can also be explicit if desired
    let _dist3 = uniform(&backend, -10.0f32, 10.0f32); // Explicit f32 literals

    let mut rng = aleator_core::sampling::new_rng();
    let sample = dist1.sample(&mut rng).as_scalar();
    println!("Sample from N(0,1) [f32]: {sample:.3}");
}

/// Example 3: Generic Code Requires Explicit Types
///
/// When writing generic functions that work with any backend,
/// you must use explicit type annotations for literals.
fn generic_model_f64(ctx: &mut Context<NativeBackend<f64>>) -> Result<(), InferenceError> {
    // With concrete backend, inference works
    let backend = ctx.backend().clone();
    let prior = normal(&backend, 0.0, 1.0);
    let theta = ctx.sample("theta", &prior)?;
    let theta_scalar = theta.as_scalar();
    let obs_dist = bernoulli(&backend, theta_scalar);
    ctx.observe("obs", &obs_dist, backend.scalar(1.0))?;

    Ok(())
}

fn generic_model_f32(ctx: &mut Context<NativeBackend<f32>>) -> Result<(), InferenceError> {
    // With f32 backend, still works with inference
    let backend = ctx.backend().clone();
    let prior = normal(&backend, 0.0, 1.0);
    let theta = ctx.sample("theta", &prior)?;
    let theta_scalar = theta.as_scalar();
    let obs_dist = bernoulli(&backend, theta_scalar);
    ctx.observe("obs", &obs_dist, backend.scalar(1.0))?;

    Ok(())
}

/// For truly generic code, you need explicit conversions
fn truly_generic_function_f64() -> <NativeBackend<f64> as ComputeBackend>::Tensor {
    let backend = NativeBackend::<f64>::new();
    let value = backend.scalar(42.0);
    backend.exp(&value)
}

fn truly_generic_function_f32() -> <NativeBackend<f32> as ComputeBackend>::Tensor {
    let backend = NativeBackend::<f32>::new();
    let value = backend.scalar(42.0);
    backend.exp(&value)
}

/// Example 4: Working with Different Backends
///
/// This shows how the same model can work with different float types.
fn run_models_with_different_types() -> Result<(), InferenceError> {
    println!("\n=== Running Models with Different Float Types ===");

    // Run with f64 backend
    println!("\nRunning with f64 backend:");
    let backend_f64 = NativeBackend::<f64>::new();
    let mut ctx_f64 = Context::new(backend_f64);
    generic_model_f64(&mut ctx_f64)?;
    println!("✓ f64 model executed successfully");

    // Run with f32 backend
    println!("\nRunning with f32 backend:");
    let backend_f32 = NativeBackend::<f32>::new();
    let mut ctx_f32 = Context::new(backend_f32);
    generic_model_f32(&mut ctx_f32)?;
    println!("✓ f32 model executed successfully");

    Ok(())
}

/// Example 5: Best Practices Summary
///
/// This function demonstrates the recommended patterns for different scenarios.
fn best_practices_demo() {
    println!("\n=== Best Practices for Float Types ===");

    // 1. For most users: stick with f64 (default)
    let backend = NativeBackend::<f64>::new();
    let _dist = normal(&backend, 0.0, 1.0); // Clean, simple, ergonomic

    // 2. For memory-constrained applications: use f32
    let backend_f32 = NativeBackend::<f32>::new();
    let _dist_f32 = normal(&backend_f32, 0.0, 1.0); // Still ergonomic!

    // 3. For library authors writing generic code
    // Call the generic function with concrete backends
    let _result_f64 = truly_generic_function_f64();
    let _result_f32 = truly_generic_function_f32();

    println!("✓ Use f64 by default (most common)");
    println!("✓ Use f32 when memory is constrained");
    println!("✓ Use explicit types in generic code");
    println!("✓ Add From<f64> bound for generic functions");
}

fn main() -> Result<(), InferenceError> {
    println!("Aleator Generic Float Type Examples\n");

    // Run all examples
    concrete_f64_example();
    concrete_f32_example();
    run_models_with_different_types()?;
    best_practices_demo();

    println!("\n✅ All examples completed successfully!");
    Ok(())
}
