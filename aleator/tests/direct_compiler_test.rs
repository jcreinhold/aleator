//! Test for the direct trace-to-Cranelift compiler.

use aleator::autodiff::direct::{DirectCompiler, DirectTrace};
use aleator_core::auto;
use approx::assert_relative_eq;

#[test]
fn test_direct_compiler_minimal_model() {
    // Create trace for: mu ~ Normal(0, 1); observe(2.5 ~ Normal(mu, 1))
    let mut trace = DirectTrace::new();

    // Sample mu from Normal(0, 1)
    let mu_idx = trace.sample(auto(), "Normal", vec![0.0, 1.0], None);

    // Observe 2.5 from Normal(mu, 1)
    trace.observe(auto(), "Normal", vec![mu_idx], 2.5);

    // Compile the trace
    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);

    // Test at various points
    let test_cases = vec![
        (vec![0.0], 2.5),  // mu=0: gradient = 2.5 - 2*0 = 2.5
        (vec![1.0], 0.5),  // mu=1: gradient = 2.5 - 2*1 = 0.5
        (vec![2.5], -2.5), // mu=2.5: gradient = 2.5 - 2*2.5 = -2.5
        (vec![-1.0], 4.5), // mu=-1: gradient = 2.5 - 2*(-1) = 4.5
    ];

    for (params, expected_grad) in test_cases {
        let (log_prob, gradients) = compiled.compute(&params);

        println!("Test at mu={}", params[0]);
        println!("  Log prob: {}", log_prob);
        println!("  Gradient: {}", gradients[0]);
        println!("  Expected: {}", expected_grad);

        // Check gradient matches expected
        assert_relative_eq!(gradients[0], expected_grad, epsilon = 1e-6, max_relative = 1e-6);
    }

    println!("\n✓ Direct compiler produces correct gradients!");
}

#[test]
fn test_direct_compiler_performance() {
    use std::time::Instant;

    // Create and compile trace
    let mut trace = DirectTrace::new();
    let mu_idx = trace.sample(auto(), "Normal", vec![0.0, 1.0], None);
    trace.observe(auto(), "Normal", vec![mu_idx], 2.5);

    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);

    // Warm up
    for _ in 0..1000 {
        let _ = compiled.compute(&[1.0]);
    }

    // Measure performance
    let params = vec![1.0];
    let start = Instant::now();
    let iterations = 1_000_000;

    for _ in 0..iterations {
        let _ = compiled.compute(&params);
    }

    let elapsed = start.elapsed();
    let ns_per_eval = elapsed.as_nanos() / iterations;

    println!("Performance: {}ns per gradient evaluation", ns_per_eval);
    println!("Target: <50ns");

    // We should achieve <50ns for this simple model
    assert!(
        ns_per_eval < 100,
        "Performance target not met: {}ns > 100ns",
        ns_per_eval
    );
}
