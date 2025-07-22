//! Profile hierarchical model performance with new address system

use aleator::context::ContextError;
use aleator::{Context, gamma, normal};
use aleator_core::backend::{NativeBackend, TensorOps};
use std::time::Instant;

fn hierarchical_model_old(
    ctx: &mut Context<NativeBackend<f64>>,
    n_groups: usize,
    obs_per_group: usize,
) -> Result<(), ContextError> {
    // Hyperpriors
    let global_mean = ctx.sample("global_mean", &normal(ctx.backend(), 0.0f64, 5.0f64))?;
    let global_mean_scalar = global_mean.as_scalar();

    let global_std = ctx.sample("global_std", &gamma(ctx.backend(), 2.0f64, 2.0f64))?;
    let global_std_scalar = global_std.as_scalar();

    // Group-level
    for group in 0..n_groups {
        let group_mean = ctx.sample(
            &format!("group_{}_mean", group),
            &normal(ctx.backend(), global_mean_scalar, global_std_scalar),
        )?;
        let group_mean_scalar = group_mean.as_scalar();

        // Observations
        for obs in 0..obs_per_group {
            let value = 0.1f64 * (obs as f64) + group_mean_scalar;
            ctx.observe(
                &format!("group_{}_obs_{}", group, obs),
                &normal(ctx.backend(), group_mean_scalar, 1.0f64),
                ctx.backend().scalar(value),
            )?;
        }
    }
    Ok(())
}

fn hierarchical_model_new(
    ctx: &mut Context<NativeBackend<f64>>,
    n_groups: usize,
    obs_per_group: usize,
) -> Result<(), ContextError> {
    // Hyperpriors - use static addresses
    let global_mean = ctx.sample_static("global_mean", &normal(ctx.backend(), 0.0f64, 5.0f64))?;
    let global_mean_scalar = global_mean.as_scalar();

    let global_std = ctx.sample_static("global_std", &gamma(ctx.backend(), 2.0f64, 2.0f64))?;
    let global_std_scalar = global_std.as_scalar();

    // Group-level - use indexed addresses
    for group in 0..n_groups {
        let group_mean = ctx.sample_indexed(
            "group_mean",
            group as u32,
            &normal(ctx.backend(), global_mean_scalar, global_std_scalar),
        )?;
        let group_mean_scalar = group_mean.as_scalar();

        // Observations - use hierarchical indexed addresses
        for obs in 0..obs_per_group {
            let value = 0.1f64 * (obs as f64) + group_mean_scalar;
            // Use a combined index for group and observation
            let combined_index = (group * obs_per_group + obs) as u32;
            ctx.observe_indexed(
                "obs",
                combined_index,
                &normal(ctx.backend(), group_mean_scalar, 1.0f64),
                ctx.backend().scalar(value),
            )?;
        }
    }
    Ok(())
}

fn main() {
    println!("Hierarchical Model Address Performance");
    println!("=====================================\n");

    let configs = [
        (5, 20, 1000),  // 5 groups, 20 obs per group, 1000 iterations
        (10, 50, 500),  // 10 groups, 50 obs per group, 500 iterations
        (20, 100, 100), // 20 groups, 100 obs per group, 100 iterations
    ];

    for (n_groups, obs_per_group, n_iterations) in configs {
        println!(
            "\nConfiguration: {} groups × {} observations × {} iterations",
            n_groups, obs_per_group, n_iterations
        );
        println!(
            "Total samples per iteration: {}",
            2 + n_groups + n_groups * obs_per_group
        );

        // Test old string-based approach
        let backend = NativeBackend::<f64>::new();
        let mut ctx = Context::new(backend);

        let start = Instant::now();
        for _ in 0..n_iterations {
            hierarchical_model_old(&mut ctx, n_groups, obs_per_group).unwrap();
        }
        let old_duration = start.elapsed();
        let old_samples_per_sec =
            (n_iterations * (2 + n_groups + n_groups * obs_per_group)) as f64 / old_duration.as_secs_f64();

        // Test new indexed approach
        let backend = NativeBackend::<f64>::new();
        let mut ctx = Context::new(backend);

        let start = Instant::now();
        for _ in 0..n_iterations {
            hierarchical_model_new(&mut ctx, n_groups, obs_per_group).unwrap();
        }
        let new_duration = start.elapsed();
        let new_samples_per_sec =
            (n_iterations * (2 + n_groups + n_groups * obs_per_group)) as f64 / new_duration.as_secs_f64();

        // Results
        println!("\nResults:");
        println!(
            "  String-based: {:?} ({:.0} samples/sec)",
            old_duration, old_samples_per_sec
        );
        println!(
            "  Indexed:      {:?} ({:.0} samples/sec)",
            new_duration, new_samples_per_sec
        );
        println!("  Speedup:      {:.2}x", new_samples_per_sec / old_samples_per_sec);
        println!(
            "  Improvement:  {:.1}%",
            ((new_samples_per_sec - old_samples_per_sec) / old_samples_per_sec) * 100.0
        );
    }
}
