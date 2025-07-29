//! Demonstrates the performance improvement from delta-based trace optimization.

use aleator::address::IntoAddress;
use aleator::context::{ExecutionTrace, SampleSite};
use std::time::Instant;

fn main() {
    println!("Delta-Based Trace Optimization Performance Demo");
    println!("==============================================\n");

    // Create traces of different sizes
    for &trace_size in &[10, 50, 100, 500] {
        println!("Trace size: {trace_size} parameters");

        let mut trace = create_test_trace(trace_size);
        let address = format!("param_{}", trace_size / 2).into_address();

        // Benchmark clone-based approach
        let clone_start = Instant::now();
        let mut clone_total = 0.0;
        for _ in 0..10_000 {
            let mut cloned = trace.clone();
            cloned.update_value(&address, 2.5, -3.5);
            clone_total += cloned.total_log_prob();
        }
        let clone_duration = clone_start.elapsed();

        // Benchmark delta-based approach
        let delta_start = Instant::now();
        let mut delta_total = 0.0;
        for _ in 0..10_000 {
            let delta = trace.create_proposal_delta(&address).unwrap();
            trace.apply_proposal(&delta, 2.5, -3.5);
            delta_total += trace.total_log_prob();
            trace.rollback_proposal(&delta);
        }
        let delta_duration = delta_start.elapsed();

        // Calculate speedup
        let speedup = clone_duration.as_secs_f64() / delta_duration.as_secs_f64();

        println!(
            "  Clone approach: {:>8.2} ms for 10k iterations",
            clone_duration.as_millis()
        );
        println!(
            "  Delta approach: {:>8.2} ms for 10k iterations",
            delta_duration.as_millis()
        );
        println!("  Speedup: {speedup:.2}x faster");
        println!(
            "  Per-operation improvement: {} ns → {} ns\n",
            clone_duration.as_nanos() / 10_000,
            delta_duration.as_nanos() / 10_000
        );

        // Verify correctness
        assert!((clone_total - delta_total).abs() < 1e-10, "Results must match");
    }

    // Demonstrate MCMC-like workload
    println!("MCMC-like workload (1000 proposals, 50% acceptance)");
    println!("--------------------------------------------------");

    let mut trace = create_test_trace(50);
    let addresses: Vec<_> = (0..50).map(|i| format!("param_{i}").into_address()).collect();

    // Clone approach
    let clone_start = Instant::now();
    let mut clone_trace = trace.clone();
    let mut accepted_clone = 0;
    for i in 0..1000 {
        let param_idx = i % 50;
        let address = &addresses[param_idx];

        let mut cloned = clone_trace.clone();
        cloned.update_value(address, (i as f64) * 0.01, -(i as f64) * 0.1);

        if i % 2 == 0 {
            clone_trace = cloned;
            accepted_clone += 1;
        }
    }
    let clone_duration = clone_start.elapsed();

    // Delta approach
    let delta_start = Instant::now();
    let mut accepted_delta = 0;
    for i in 0..1000 {
        let param_idx = i % 50;
        let address = &addresses[param_idx];

        let delta = trace.create_proposal_delta(address).unwrap();
        trace.apply_proposal(&delta, (i as f64) * 0.01, -(i as f64) * 0.1);

        if i % 2 == 0 {
            accepted_delta += 1;
        } else {
            trace.rollback_proposal(&delta);
        }
    }
    let delta_duration = delta_start.elapsed();

    let mcmc_speedup = clone_duration.as_secs_f64() / delta_duration.as_secs_f64();

    println!("  Clone approach: {:>6.2} ms", clone_duration.as_millis());
    println!("  Delta approach: {:>6.2} ms", delta_duration.as_millis());
    println!("  Speedup: {mcmc_speedup:.2}x faster");
    println!("  Accepted proposals: {accepted_clone} (both approaches)");

    assert_eq!(accepted_clone, accepted_delta, "Acceptance counts must match");

    println!("\nConclusion: Delta-based optimization eliminates O(N) cloning overhead!");
}

/// Create a test trace with the specified number of parameters
fn create_test_trace(n_params: usize) -> ExecutionTrace {
    let mut trace = ExecutionTrace::with_estimated_capacity(n_params);

    for i in 0..n_params {
        let address = format!("param_{i}").into_address();
        trace.add(SampleSite {
            address,
            value: i as f64 * 0.1,
            log_prob: -(i as f64) * 0.5,
            distribution_type: "Normal",
            is_observed: false,
        });
    }

    trace
}
