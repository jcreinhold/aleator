//! # Simple Probabilistic Race Detection using SMC
//!
//! This example demonstrates a simplified approach to race detection that
//! works correctly with SMC's trace replay mechanism.

#![allow(clippy::arithmetic_side_effects)]

use aleator::prelude::*;
use aleator::smc::{SMC, SMCConfig, SMCContext};
use aleator::{Context, ContextError};
use tracing::info;

/// Simplified system state
#[derive(Debug, Clone)]
struct SimpleRaceState {
    /// Number of threads accessing shared memory at this time
    _active_threads: u32,
    /// Cumulative race count
    total_races: u32,
}

/// System observation
#[derive(Debug, Clone)]
struct SystemLoad {
    /// Number of threads that want to access memory
    requesting_threads: u32,
    /// System congestion factor (0.0 to 1.0)
    congestion: f64,
}

/// SMC model for simplified race detection
fn simple_race_model(
    n_threads: u32,
) -> impl Fn(&mut SMCContext, &SystemLoad, Option<&SimpleRaceState>, usize) -> Result<SimpleRaceState, ContextError>
+ Send
+ Sync {
    move |ctx: &mut SMCContext,
          obs: &SystemLoad,
          prev_state: Option<&SimpleRaceState>,
          _time: usize|
          -> Result<SimpleRaceState, ContextError> {
        // Initialize or evolve state
        let prev_races = prev_state.map_or(0, |s| s.total_races);

        // Sample how many threads actually get access (affected by congestion)
        // Use consistent addresses that don't depend on time
        let access_prob = ctx.sample(
            "thread_access_probability",
            &beta(2.0, obs.congestion.mul_add(3.0, 1.0)),
        )?;

        // Determine active threads by sampling each thread's access
        let mut active_threads = 0;
        for i in 0..obs.requesting_threads {
            let gets_access = ctx.sample(format!("thread_{i}_access"), &bernoulli(access_prob))?;
            if gets_access > 0.5 {
                active_threads += 1;
            }
        }

        // Races occur when 2+ threads access simultaneously
        let new_races = if active_threads >= 2 {
            // Number of race pairs: C(n,2) = n*(n-1)/2
            active_threads * (active_threads - 1) / 2
        } else {
            0
        };

        // Observation model: active threads should correlate with congestion
        let expected_congestion = (f64::from(active_threads) / f64::from(n_threads)).min(1.0);
        ctx.observe(
            "congestion_observation",
            &normal(expected_congestion, 0.1),
            obs.congestion,
        )?;

        Ok(SimpleRaceState {
            _active_threads: active_threads,
            total_races: prev_races + new_races,
        })
    }
}

/// Generate observations
fn generate_simple_observations(n_steps: usize, n_threads: u32) -> Vec<SystemLoad> {
    let mut rng = new_rng_seeded(42);

    (0..n_steps)
        .map(|t| {
            // Simulate varying load
            let phase = (t as f64 * 0.1).sin();
            let base_load = 0.3f64.mul_add(phase, 0.5);

            let requesting_threads = (base_load * f64::from(n_threads)) as u32;
            let congestion = 0.1f64.mul_add(rng.f64(), base_load).min(1.0);

            SystemLoad {
                requesting_threads,
                congestion,
            }
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt().with_max_level(tracing::Level::INFO).init();

    println!("🔬 Simple Probabilistic Race Detection using SMC");
    println!("==============================================\n");

    let n_threads = 4;
    let n_steps = 30;
    let n_particles = 500;

    println!("Configuration:");
    println!("  Threads: {n_threads}");
    println!("  Time steps: {n_steps}");
    println!("  Particles: {n_particles}\n");

    // Generate observations
    let observations = generate_simple_observations(n_steps, n_threads);

    // Configure SMC
    let mut config = SMCConfig::new(n_particles).seed(42).resampling_threshold(0.5);
    config.parallel_execution = true;

    // Run SMC
    let model = simple_race_model(n_threads);
    let smc = SMC::new();

    info!("Starting SMC inference...");
    let start = std::time::Instant::now();
    let result = smc.run(model, &observations, &config)?;
    let elapsed = start.elapsed();

    // Analyze results
    let race_counts: Vec<_> = result.particles.iter().map(|p| p.value.total_races).collect();

    let particles_with_races = race_counts.iter().filter(|&&r| r > 0).count();

    let mean_races = f64::from(race_counts.iter().sum::<u32>()) / n_particles as f64;
    let max_races = *race_counts.iter().max().unwrap_or(&0);

    println!("Results:");
    println!(
        "  Race probability: {:.1}%",
        particles_with_races as f64 / n_particles as f64 * 100.0
    );
    println!("  Mean races: {mean_races:.1}");
    println!("  Max races: {max_races}");
    println!("  Log marginal likelihood: {:.2}", result.log_marginal_likelihood);
    println!("  Inference time: {:.2}s", elapsed.as_secs_f64());

    println!("\nResampling occurred {} times", result.resampling_times.len());
    if !result.effective_sample_sizes.is_empty() {
        let min_ess = result
            .effective_sample_sizes
            .iter()
            .fold(f64::INFINITY, |a, &b| a.min(b));
        println!("Minimum ESS: {min_ess:.1}");
    }

    println!("\nThis simplified model demonstrates:");
    println!("• Proper SMC state evolution with consistent addresses");
    println!("• Observation incorporation through particle weighting");
    println!("• Race probability estimation from particle diversity");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_race_counting() {
        // Test race pair counting logic
        assert_eq!(0 * (0 - 1) / 2, 0); // 0 threads
        assert_eq!(1 * (1 - 1) / 2, 0); // 1 thread
        assert_eq!(2 * (2 - 1) / 2, 1); // 2 threads = 1 race
        assert_eq!(3 * (3 - 1) / 2, 3); // 3 threads = 3 races
        assert_eq!(4 * (4 - 1) / 2, 6); // 4 threads = 6 races
    }

    #[test]
    fn test_observation_generation() {
        let obs = generate_simple_observations(10, 4);
        assert_eq!(obs.len(), 10);

        for o in &obs {
            assert!(o.requesting_threads <= 4);
            assert!(o.congestion >= 0.0 && o.congestion <= 1.0);
        }
    }
}
