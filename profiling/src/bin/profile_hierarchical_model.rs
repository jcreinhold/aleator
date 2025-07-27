//! Profile hierarchical model performance specifically

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{gamma, normal};
use std::time::Instant;

fn main() {
    println!("Hierarchical Model Profiling");
    println!("===========================");

    // Test different hierarchy depths
    let configs = [
        (3, 5, 10),  // 3 groups, 5 obs per group, 10 iterations
        (5, 10, 10), // 5 groups, 10 obs per group
        (10, 20, 5), // 10 groups, 20 obs per group
    ];

    for (n_groups, obs_per_group, _) in configs {
        println!("\nHierarchy: {n_groups} groups × {obs_per_group} observations");

        let sampler = MetropolisHastings::new(0.1).unwrap();
        let config = MCMCConfig::new().chains(1).warmup(500).samples(1000);

        let start = Instant::now();

        let result = sampler
            .sample(
                |ctx: &mut MCMCContext| {
                    // Hyperpriors
                    let global_mean = ctx.sample("global_mean", &normal(0.0f64, 5.0f64))?;

                    let global_std = ctx.sample("global_std", &gamma(2.0f64, 2.0f64))?;

                    // Group-level
                    for group in 0u32..n_groups {
                        let group_mean = ctx.sample(("group_mean", group), &normal(global_mean, global_std))?;

                        // Observations
                        for obs in 0u32..obs_per_group {
                            #[allow(clippy::cast_lossless)]
                            let value = 0.1f64.mul_add(obs as f64, group_mean);
                            let observation = value;
                            ctx.observe(
                                ("obs", group * obs_per_group + obs),
                                &normal(group_mean, 1.0f64),
                                observation,
                            )?;
                        }
                    }

                    Ok(global_mean)
                },
                config,
            )
            .expect("Sampling should succeed");

        let elapsed = start.elapsed();
        let total_params = 2 + n_groups; // global_mean, global_std, group_means
        let total_obs = n_groups * obs_per_group;

        println!("  Time: {:.2}s", elapsed.as_secs_f64());
        println!("  Parameters: {total_params}");
        println!("  Observations: {total_obs}");
        println!("  Acceptance: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
    }

    println!("\n✅ Hierarchical model profiling complete!");
}
