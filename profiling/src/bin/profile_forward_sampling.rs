//! Profile forward sampling (prior sampling) performance

#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]

use aleator::Context;
use aleator_core::backend::NativeBackend;
use aleator_core::distributions::{beta, gamma, normal};
use std::time::Instant;

fn main() {
    println!("Forward Sampling Profiling");
    println!("=========================");

    let backend = NativeBackend::<f64>::new();
    let n_samples = 100_000;

    // Simple prior sampling
    println!("\nSampling {n_samples} values from each distribution:");

    let start = Instant::now();
    let mut ctx = Context::new(backend.clone());

    for i in 0u32..u32::try_from(n_samples).unwrap() {
        let _ = ctx.sample(("normal", i), &normal(&backend, 0.0f64, 1.0f64)).unwrap();
    }

    let elapsed = start.elapsed();
    println!(
        "Normal: {:.0} samples/sec",
        f64::from(n_samples) / elapsed.as_secs_f64()
    );

    // Beta sampling
    let start = Instant::now();
    let mut ctx = Context::new(backend.clone());

    for i in 0u32..u32::try_from(n_samples).unwrap() {
        let _ = ctx.sample(("beta", i), &beta(&backend, 2.0f64, 5.0f64)).unwrap();
    }

    let elapsed = start.elapsed();
    println!("Beta: {:.0} samples/sec", f64::from(n_samples) / elapsed.as_secs_f64());

    // Gamma sampling
    let start = Instant::now();
    let mut ctx = Context::new(backend.clone());

    for i in 0u32..u32::try_from(n_samples).unwrap() {
        let _ = ctx.sample(("gamma", i), &gamma(&backend, 2.0f64, 1.0f64)).unwrap();
    }

    let elapsed = start.elapsed();
    println!("Gamma: {:.0} samples/sec", f64::from(n_samples) / elapsed.as_secs_f64());

    println!("\n✅ Forward sampling profiling complete!");
}
