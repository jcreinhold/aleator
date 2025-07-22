//! Profile address system performance improvements

use aleator::{Context, normal};
use aleator_core::backend::NativeBackend;
use std::time::Instant;

fn main() {
    println!("Address System Performance Profiling");
    println!("===================================\n");

    let n_iterations = 10_000;
    let n_params = 100;

    // Test 1: Old string-based API
    println!("Test 1: String-based addressing (backward compatibility)");
    let backend = NativeBackend::<f64>::new();
    let mut ctx = Context::new(backend);

    let start = Instant::now();
    for i in 0..n_iterations {
        for j in 0..n_params {
            let _value = ctx
                .sample(
                    &format!("param_{}_{}", i % 10, j),
                    &normal(ctx.backend(), 0.0f64, 1.0f64),
                )
                .unwrap();
        }
    }
    let string_duration = start.elapsed();
    let string_samples_per_sec = f64::from(n_iterations * n_params) / string_duration.as_secs_f64();
    println!("  Duration: {string_duration:?}");
    println!("  Samples/sec: {string_samples_per_sec:.0}");

    // Test 2: New static address API
    println!("\nTest 2: Static addressing (zero allocation)");
    let backend = NativeBackend::<f64>::new();
    let mut ctx = Context::new(backend);

    let start = Instant::now();
    for _i in 0..n_iterations {
        for _j in 0..n_params {
            let _value = ctx
                .sample_static("param", &normal(ctx.backend(), 0.0f64, 1.0f64))
                .unwrap();
            // Note: This reuses the same address, which is not realistic
            // but shows the best-case performance
        }
    }
    let static_duration = start.elapsed();
    let static_samples_per_sec = f64::from(n_iterations * n_params) / static_duration.as_secs_f64();
    println!("  Duration: {static_duration:?}");
    println!("  Samples/sec: {static_samples_per_sec:.0}");

    // Test 3: New indexed address API
    println!("\nTest 3: Indexed addressing (efficient loops)");
    let backend = NativeBackend::<f64>::new();
    let mut ctx = Context::new(backend);

    let start = Instant::now();
    for i in 0..n_iterations {
        for j in 0..n_params {
            let index = u32::try_from((i % 10) * n_params + j).expect("index overflow");
            let _value = ctx
                .sample_indexed("param", index, &normal(ctx.backend(), 0.0f64, 1.0f64))
                .unwrap();
        }
    }
    let indexed_duration = start.elapsed();
    let indexed_samples_per_sec = f64::from(n_iterations * n_params) / indexed_duration.as_secs_f64();
    println!("  Duration: {indexed_duration:?}");
    println!("  Samples/sec: {indexed_samples_per_sec:.0}");

    // Summary
    println!("\nPerformance Summary:");
    println!("====================");
    println!("String-based:  {string_samples_per_sec:.0} samples/sec (baseline)");
    println!(
        "Static:        {:.0} samples/sec ({:.1}x faster)",
        static_samples_per_sec,
        static_samples_per_sec / string_samples_per_sec
    );
    println!(
        "Indexed:       {:.0} samples/sec ({:.1}x faster)",
        indexed_samples_per_sec,
        indexed_samples_per_sec / string_samples_per_sec
    );

    let improvement = ((indexed_samples_per_sec - string_samples_per_sec) / string_samples_per_sec) * 100.0;
    println!("\nIndexed addressing provides {improvement:.1}% performance improvement over string-based addressing");
}
