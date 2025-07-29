use aleator::address::IntoAddress;
use aleator::context::{ExecutionTrace, SampleSite};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

/// Benchmark the old clone-based approach for comparison
fn bench_clone_approach(c: &mut Criterion) {
    let mut group = c.benchmark_group("trace_modification");
    group.measurement_time(Duration::from_secs(10));

    for trace_size in &[10, 50, 100, 500] {
        let mut trace = create_test_trace(*trace_size);
        let address = "param_25".into_address();

        group.bench_with_input(BenchmarkId::new("clone_based", trace_size), trace_size, |b, _| {
            b.iter(|| {
                // Old approach: clone entire trace
                let mut cloned = trace.clone();
                cloned.update_value(&address, 2.5, -3.5);
                black_box(cloned.total_log_prob())
            });
        });

        group.bench_with_input(BenchmarkId::new("delta_based", trace_size), trace_size, |b, _| {
            b.iter(|| {
                // New approach: delta-based modification
                let delta = trace.create_proposal_delta(&address).unwrap();
                trace.apply_proposal(&delta, 2.5, -3.5);
                let result = black_box(trace.total_log_prob());
                trace.rollback_proposal(&delta);
                result
            });
        });
    }

    group.finish();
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

/// Benchmark just the delta operations
fn bench_delta_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("delta_operations");

    let mut trace = create_test_trace(100);
    let address = "param_50".into_address();

    group.bench_function("create_delta", |b| {
        b.iter(|| black_box(trace.create_proposal_delta(&address)));
    });

    let delta = trace.create_proposal_delta(&address).unwrap();

    group.bench_function("apply_proposal", |b| {
        b.iter(|| {
            trace.apply_proposal(&delta, 2.5, -3.5);
            trace.rollback_proposal(&delta); // Reset for next iteration
        });
    });

    group.bench_function("rollback_proposal", |b| {
        b.iter(|| {
            trace.apply_proposal(&delta, 2.5, -3.5); // Setup
            trace.rollback_proposal(&delta);
        });
    });

    group.finish();
}

/// Measure the improvement in MCMC-like workload
fn bench_mcmc_workload(c: &mut Criterion) {
    let mut group = c.benchmark_group("mcmc_workload");
    group.measurement_time(Duration::from_secs(10));

    let mut trace = create_test_trace(50);
    let addresses: Vec<_> = (0..50).map(|i| format!("param_{i}").into_address()).collect();

    group.bench_function("1000_proposals_clone", |b| {
        b.iter(|| {
            let mut accepted = 0;
            for i in 0..1000 {
                let param_idx = i % 50;
                let address = &addresses[param_idx];

                // Clone approach
                let mut cloned = trace.clone();
                cloned.update_value(address, (i as f64) * 0.01, -(i as f64) * 0.1);

                // Simulate acceptance (50% rate)
                if i % 2 == 0 {
                    trace = cloned;
                    accepted += 1;
                }
            }
            black_box(accepted)
        });
    });

    group.bench_function("1000_proposals_delta", |b| {
        b.iter(|| {
            let mut accepted = 0;
            for i in 0..1000 {
                let param_idx = i % 50;
                let address = &addresses[param_idx];

                // Delta approach
                let delta = trace.create_proposal_delta(address).unwrap();
                trace.apply_proposal(&delta, (i as f64) * 0.01, -(i as f64) * 0.1);

                // Simulate acceptance (50% rate)
                if i % 2 == 0 {
                    accepted += 1;
                } else {
                    trace.rollback_proposal(&delta);
                }
            }
            black_box(accepted)
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_clone_approach,
    bench_delta_operations,
    bench_mcmc_workload
);
criterion_main!(benches);
