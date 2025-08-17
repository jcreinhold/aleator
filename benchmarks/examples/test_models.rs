//! Test program to verify benchmark models work correctly.

use aleator_benchmarks::native_benchmarks::{BenchmarkConfig, BenchmarkRunner, conjugate::NormalNormalModel};

fn main() {
    println!("Testing native benchmark models...\n");

    // Test configuration
    let config = BenchmarkConfig {
        chains: 2,
        warmup: 200,
        samples: 100,
        seed: Some(42),
        smart_init: false,
        target_accept: 0.8,
        mh_step_size: None,
    };

    let runner = BenchmarkRunner::new(config);
    let model = NormalNormalModel::new();

    // Test NUTS
    println!("Testing NUTS...");
    match runner.run_nuts(&model) {
        Ok(results) => {
            println!("✓ NUTS succeeded");
            println!("  ESS: {:.0}", results.diagnostics.mean_ess());
            println!("  R-hat: {:.3}", results.diagnostics.max_rhat());
            println!("  Time: {:.2}s", results.elapsed_seconds);
        }
        Err(e) => {
            println!("✗ NUTS failed: {}", e);
        }
    }

    // Test MH
    println!("\nTesting Metropolis-Hastings...");
    match runner.run_mh(&model) {
        Ok(results) => {
            println!("✓ MH succeeded");
            println!("  ESS: {:.0}", results.diagnostics.mean_ess());
            println!("  R-hat: {:.3}", results.diagnostics.max_rhat());
            println!("  Time: {:.2}s", results.elapsed_seconds);
        }
        Err(e) => {
            println!("✗ MH failed: {}", e);
        }
    }

    println!("\nAll tests completed!");
}
