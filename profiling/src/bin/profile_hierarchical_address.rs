//! Profile hierarchical model performance with new address system

use aleator::context::ContextError;
use aleator::{Context, gamma, normal};
use std::time::Instant;

fn hierarchical_model_old(ctx: &mut Context, n_groups: usize, obs_per_group: usize) -> Result<(), ContextError> {
    // Hyperpriors
    let global_mean = ctx.sample("global_mean", &normal(0.0f64, 5.0f64))?;

    let global_std = ctx.sample("global_std", &gamma(2.0f64, 2.0f64))?;

    // Group-level
    for group in 0u32..u32::try_from(n_groups).unwrap() {
        let group_mean = ctx.sample(("group_mean", group), &normal(global_mean, global_std))?;

        // Observations
        for obs in 0u32..u32::try_from(obs_per_group).unwrap() {
            let value = 0.1f64.mul_add(f64::from(obs), group_mean);
            ctx.observe(
                ("group_obs", group * u32::try_from(obs_per_group).unwrap() + obs),
                &normal(group_mean, 1.0f64),
                value,
            )?;
        }
    }
    Ok(())
}

fn hierarchical_model_new(ctx: &mut Context, n_groups: usize, obs_per_group: usize) -> Result<(), ContextError> {
    // Hyperpriors - use static addresses
    let global_mean = ctx.sample("global_mean", &normal(0.0f64, 5.0f64))?;

    let global_std = ctx.sample("global_std", &gamma(2.0f64, 2.0f64))?;

    // Group-level - use indexed addresses
    for group in 0..n_groups {
        let group_mean = ctx.sample(
            ("group_mean", u32::try_from(group).unwrap()),
            &normal(global_mean, global_std),
        )?;

        // Observations - use hierarchical indexed addresses
        for obs in 0..obs_per_group {
            let value = 0.1f64.mul_add(obs as f64, group_mean);
            // Use a combined index for group and observation
            let combined_index = u32::try_from(group * obs_per_group + obs).unwrap();
            ctx.observe(("obs", combined_index), &normal(group_mean, 1.0f64), value)?;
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
        println!("\nConfiguration: {n_groups} groups × {obs_per_group} observations × {n_iterations} iterations");
        println!(
            "Total samples per iteration: {}",
            2 + n_groups + n_groups * obs_per_group
        );

        // Test old string-based approach
        let mut ctx = Context::new();

        let start = Instant::now();
        for _ in 0..n_iterations {
            hierarchical_model_old(&mut ctx, n_groups, obs_per_group).unwrap();
        }
        let old_duration = start.elapsed();
        let old_samples_per_sec =
            (n_iterations * (2 + n_groups + n_groups * obs_per_group)) as f64 / old_duration.as_secs_f64();

        // Test new indexed approach
        let mut ctx = Context::new();

        let start = Instant::now();
        for _ in 0..n_iterations {
            hierarchical_model_new(&mut ctx, n_groups, obs_per_group).unwrap();
        }
        let new_duration = start.elapsed();
        let new_samples_per_sec =
            (n_iterations * (2 + n_groups + n_groups * obs_per_group)) as f64 / new_duration.as_secs_f64();

        // Results
        println!("\nResults:");
        println!("  String-based: {old_duration:?} ({old_samples_per_sec:.0} samples/sec)",);
        println!("  Indexed:      {new_duration:?} ({new_samples_per_sec:.0} samples/sec)",);
        println!("  Speedup:      {:.2}x", new_samples_per_sec / old_samples_per_sec);
        println!(
            "  Improvement:  {:.1}%",
            ((new_samples_per_sec - old_samples_per_sec) / old_samples_per_sec) * 100.0
        );
    }
}
