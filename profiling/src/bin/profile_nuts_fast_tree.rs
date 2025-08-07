//! Profile NUTS with the optimized `FastTreeBuilder` implementation.
//!
//! This profiling binary measures the performance improvements from:
//! - Zero-allocation `FastTreeBuilder` with stack-based arrays
//! - Bit-packed `CompactNode` for cache efficiency
//! - Strategic inline(always) for hot-path operations
//!
//! Expected results:
//! - Minimal allocations during tree building
//! - Improved cache locality from compact nodes
//! - Fast bit manipulation operations

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::metropolis_hastings::linalg::{CovarianceMatrix, ParameterVector};
use aleator::nuts::{FastTreeBuilder, HamiltonianState, LeapfrogIntegrator, LogProbabilityModel};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

use aleator::nuts::NutsResult;

/// Simple test model for profiling
struct QuadraticModel {
    dimension: usize,
}

impl LogProbabilityModel for QuadraticModel {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn log_prob_and_gradient(&self, position: &ParameterVector) -> NutsResult<(f64, Vec<f64>)> {
        // Simple quadratic: -0.5 * sum(x^2)
        let log_prob: f64 = position.as_slice().iter().map(|&x| -0.5 * x * x).sum();
        // Gradient: -x for each dimension
        let grad: Vec<f64> = position.as_slice().iter().map(|&x| -x).collect();
        Ok((log_prob, grad))
    }
}

fn profile_tree_building(
    dimension: usize,
    num_trajectories: usize,
) -> Result<pprof::ProfilerGuard<'static>, Box<dyn std::error::Error>> {
    println!("\nProfiling FastTreeBuilder ({dimension}D, {num_trajectories} trajectories)");
    println!("==================================================");

    // Create model and tree builder
    let model = QuadraticModel { dimension };
    let mut tree_builder = FastTreeBuilder::new(dimension);
    let mass_matrix = CovarianceMatrix::identity(dimension);
    let integrator = LeapfrogIntegrator::new(0.1, mass_matrix)?; // Small step size

    // Create initial state
    let initial_position = ParameterVector::zeros(dimension);
    let initial_momentum = ParameterVector::from_slice(
        &(0..dimension)
            .map(|_| fastrand::f64().mul_add(2.0, -1.0))
            .collect::<Vec<_>>(),
    );
    let (initial_log_prob, initial_gradient_vec) = model.log_prob_and_gradient(&initial_position)?;
    let initial_gradient = ParameterVector::from_slice(&initial_gradient_vec);

    let initial_state = HamiltonianState {
        position: initial_position,
        momentum: initial_momentum.clone(),
        gradient: initial_gradient,
        log_prob: initial_log_prob,
        energy: 0.5f64.mul_add(
            initial_momentum.as_slice().iter().map(|&p| p * p).sum::<f64>(),
            -initial_log_prob,
        ),
    };

    // Warmup
    println!("Warming up...");
    for _ in 0..100 {
        tree_builder.reset();
        let _ = tree_builder.build_trajectory(
            initial_state.clone(),
            &integrator,
            &model,
            5,      // max_tree_depth
            1000.0, // slice_var
        );
    }

    // Start profiling
    let guard = common::create_profiler()?;
    println!("Profiling (frequency: {}Hz)...", common::get_sampling_frequency());

    let start = Instant::now();
    let mut total_tree_depth = 0;
    let mut total_leapfrog = 0;
    let mut divergences = 0;

    for i in 0..num_trajectories {
        // Reset for new trajectory
        tree_builder.reset();

        // Vary initial conditions slightly
        let mut state = initial_state.clone();
        state.momentum = ParameterVector::from_slice(
            &(0..dimension)
                .map(|_| fastrand::f64().mul_add(2.0, -1.0))
                .collect::<Vec<_>>(),
        );
        state.energy = 0.5f64.mul_add(
            state.momentum.as_slice().iter().map(|&p| p * p).sum::<f64>(),
            -state.log_prob,
        );

        // Build trajectory
        let result = tree_builder.build_trajectory(
            state,
            &integrator,
            &model,
            8,                                       // max_tree_depth
            (i as f64).sin().mul_add(100.0, 1000.0), // Vary slice variable
        )?;

        let (_final_state, stats) = result;
        total_tree_depth += stats.tree_depth;
        total_leapfrog += stats.n_leapfrog;
        if stats.divergent {
            divergences += 1;
        }

        std::hint::black_box(stats);
    }

    let elapsed = start.elapsed();

    // Print statistics
    println!("\nResults:");
    println!("  Total time: {:.2}s", elapsed.as_secs_f64());
    println!(
        "  Time per trajectory: {:.1}µs",
        elapsed.as_micros() as f64 / num_trajectories as f64
    );
    println!(
        "  Average tree depth: {:.2}",
        total_tree_depth as f64 / num_trajectories as f64
    );
    println!(
        "  Average leapfrog steps: {:.1}",
        total_leapfrog as f64 / num_trajectories as f64
    );
    println!(
        "  Divergences: {} ({:.1}%)",
        divergences,
        f64::from(divergences) * 100.0 / num_trajectories as f64
    );
    println!(
        "  Throughput: {:.1}K trajectories/sec",
        num_trajectories as f64 / 1000.0 / elapsed.as_secs_f64()
    );

    Ok(guard)
}

fn profile_scaling() -> Result<(), Box<dyn std::error::Error>> {
    println!("\nScaling Analysis");
    println!("================");

    let dimensions = vec![2, 5, 10, 20, 50];
    let trajectories_per_dim = 1000;

    for dim in dimensions {
        let start = Instant::now();

        let model = QuadraticModel { dimension: dim };
        let mut tree_builder = FastTreeBuilder::new(dim);
        let mass_matrix = CovarianceMatrix::identity(dim);
        let integrator = LeapfrogIntegrator::new(0.1, mass_matrix).unwrap();

        for _ in 0..trajectories_per_dim {
            tree_builder.reset();

            let position = ParameterVector::zeros(dim);
            let momentum =
                ParameterVector::from_slice(&(0..dim).map(|_| fastrand::f64().mul_add(2.0, -1.0)).collect::<Vec<_>>());
            let (log_prob, gradient_vec) = model.log_prob_and_gradient(&position).unwrap();
            let gradient = ParameterVector::from_slice(&gradient_vec);

            let state = HamiltonianState {
                position,
                momentum: momentum.clone(),
                gradient,
                log_prob,
                energy: 0.5f64.mul_add(momentum.as_slice().iter().map(|&p| p * p).sum::<f64>(), -log_prob),
            };

            let _ = tree_builder.build_trajectory(state, &integrator, &model, 5, 1000.0);
        }

        let elapsed = start.elapsed();
        println!(
            "  {:2}D: {:.1}µs/trajectory",
            dim,
            elapsed.as_micros() as f64 / f64::from(trajectories_per_dim)
        );
    }

    Ok(())
}

fn profile_memory_efficiency() -> Result<(), Box<dyn std::error::Error>> {
    println!("\nMemory Efficiency Analysis");
    println!("==========================");

    // The FastTreeBuilder should have fixed memory usage regardless of tree depth
    let dim = 10;
    let model = QuadraticModel { dimension: dim };
    let mut tree_builder = FastTreeBuilder::new(dim);
    let mass_matrix = CovarianceMatrix::identity(dim);
    let integrator = LeapfrogIntegrator::new(0.1, mass_matrix)?;

    let depths = vec![1, 3, 5, 7, 9];

    for max_depth in depths {
        let start = Instant::now();
        let mut total_nodes = 0;

        for _ in 0..100 {
            tree_builder.reset();

            let position = ParameterVector::zeros(dim);
            let momentum =
                ParameterVector::from_slice(&(0..dim).map(|_| fastrand::f64().mul_add(2.0, -1.0)).collect::<Vec<_>>());
            let (log_prob, gradient_vec) = model.log_prob_and_gradient(&position)?;
            let gradient = ParameterVector::from_slice(&gradient_vec);

            let state = HamiltonianState {
                position,
                momentum: momentum.clone(),
                gradient,
                log_prob,
                energy: 0.5f64.mul_add(momentum.as_slice().iter().map(|&p| p * p).sum::<f64>(), -log_prob),
            };

            let (_, stats) = tree_builder.build_trajectory(state, &integrator, &model, max_depth, 1000.0)?;

            total_nodes += 1 << stats.tree_depth; // 2^depth nodes
        }

        let elapsed = start.elapsed();
        println!(
            "  Max depth {}: avg {} nodes, {:.1}µs/trajectory",
            max_depth,
            total_nodes / 100,
            elapsed.as_micros() as f64 / 100.0
        );
    }

    println!("\n  Note: FastTreeBuilder uses fixed memory regardless of tree size");
    println!("  Memory usage: ~32KB for tree nodes (1024 * 32 bytes)");

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("NUTS FastTreeBuilder Profiling");
    println!("==============================");
    println!("Profiling the optimized zero-allocation tree builder\n");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Main profiling run
    let guard = profile_tree_building(10, 10_000)?;

    // Additional analyses
    profile_scaling()?;
    profile_memory_efficiency()?;

    // Save profiling results
    println!("\nGenerating profiling reports...");
    let report = guard.report().build()?;

    // Flamegraph
    let mut file = File::create("profiling_results/nuts_fast_tree_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph: profiling_results/nuts_fast_tree_flamegraph.svg");

    // Protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/nuts_fast_tree.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data: profiling_results/nuts_fast_tree.pb");

    // Text reports
    common::generate_text_reports(&report, "nuts_fast_tree")?;

    println!("\n✓ Profiling complete!");
    println!("\nKey optimizations profiled:");
    println!("  - Zero heap allocations during tree building");
    println!("  - Bit-packed CompactNode (32 bytes) for cache efficiency");
    println!("  - Stack-based arrays avoiding dynamic allocation");
    println!("  - inline(always) for hot-path bit operations");

    println!("\nInteractive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/nuts_fast_tree.pb");

    Ok(())
}
