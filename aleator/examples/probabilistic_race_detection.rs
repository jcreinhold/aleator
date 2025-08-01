//! # Probabilistic Race Detection using Sequential Monte Carlo
//!
//! This example demonstrates how Sequential Monte Carlo (SMC) can detect race
//! conditions in concurrent systems by modeling execution as a time series.
//!
//! ## Key Innovation
//!
//! Traditional race detection provides binary answers: a race exists or doesn't.
//! SMC provides **probabilistic estimates** that evolve over time, revealing:
//! - How likely races are under different conditions
//! - When races are most likely to occur
//! - Which memory locations are most at risk
//!
//! ## Mathematical Model
//!
//! We model concurrent execution as a Hidden Markov Model where:
//! - **State**: Which threads access which memory locations at time t
//! - **Observations**: Thread scheduling and system load
//! - **Evolution**: Threads start/complete memory accesses probabilistically
//! - **Race Detection**: Overlapping accesses to same address with ≥1 write
//!
//! The SMC algorithm maintains multiple particles (execution scenarios) that
//! evolve according to realistic timing distributions, weighted by how well
//! they match observed system behavior.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use aleator::prelude::*;
use aleator::smc::{SMC, SMCConfig, SMCContext, thread_time_indexed, time_indexed};
use aleator::{Context, ContextError};
use std::fmt;
use tracing::{info, trace};

/// A memory access operation by a thread
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct MemoryAccess {
    /// Memory address being accessed
    address: u64,
    /// True if write operation, false if read
    is_write: bool,
    /// Time steps remaining for this access
    duration_remaining: u32,
    /// Operation identifier for tracing
    operation_id: usize,
}

/// System state at time t
#[derive(Debug, Clone)]
struct RaceState {
    /// Current memory access for each thread (None = idle)
    thread_accesses: Vec<Option<MemoryAccess>>,
    /// Cumulative count of detected races
    race_count: u32,
    /// Races detected in current time step
    races_this_step: u32,
    /// Current time step
    time: usize,
}

impl RaceState {
    /// Create initial state with n threads
    fn new(n_threads: usize) -> Self {
        Self {
            thread_accesses: vec![None; n_threads],
            race_count: 0,
            races_this_step: 0,
            time: 0,
        }
    }

    /// Detect races among currently active accesses
    fn detect_races(&self) -> u32 {
        let mut races = 0;

        // Check all pairs of active accesses
        for i in 0..self.thread_accesses.len() {
            if let Some(access1) = &self.thread_accesses[i] {
                for j in (i + 1)..self.thread_accesses.len() {
                    if let Some(access2) = &self.thread_accesses[j] {
                        // Race if: same address AND at least one write
                        if access1.address == access2.address && (access1.is_write || access2.is_write) {
                            races += 1;
                            trace!(
                                "Race detected at address 0x{:x} between threads {} and {}",
                                access1.address, i, j
                            );
                        }
                    }
                }
            }
        }

        races
    }
}

/// Observation of thread scheduling at time t
#[derive(Debug, Clone)]
struct ThreadObservation {
    /// Which threads are scheduled (true = can execute)
    scheduled: Vec<bool>,
    /// Current system load (0.0 = idle, 1.0 = fully loaded)
    system_load: f64,
}

/// Configuration for a simulated workload
#[derive(Debug, Clone)]
struct WorkloadConfig {
    /// Number of threads
    n_threads: usize,
    /// Memory addresses that can be accessed
    memory_addresses: Vec<u64>,
    /// Probability of write vs read operation
    write_probability: f64,
    /// Base duration for memory operations
    base_duration: u32,
    /// How much system load affects timing
    load_sensitivity: f64,
}

impl Default for WorkloadConfig {
    fn default() -> Self {
        Self {
            n_threads: 4,
            memory_addresses: vec![0x1000, 0x2000, 0x3000],
            write_probability: 0.3,
            base_duration: 3,
            load_sensitivity: 2.0,
        }
    }
}

/// SMC model for race detection
///
/// This function defines how the system state evolves and incorporates
/// observations to weight different execution scenarios.
///
/// ## Address Strategy for SMC Compatibility
///
/// SMC requires careful address management for trace replay:
/// - At t=0: Initialize with fresh samples
/// - At t>0: Some addresses from previous time steps may not exist in trace
///
/// We handle this by checking if we're in initialization (`prev_state.is_none()`)
/// and using a hybrid approach that works with SMC's trace replay mechanism.
fn race_detection_model(
    config: &WorkloadConfig,
) -> impl Fn(&mut SMCContext, &ThreadObservation, Option<&RaceState>, usize) -> Result<RaceState, ContextError> + Send + Sync
{
    let cfg = config.clone();

    move |ctx: &mut SMCContext,
          obs: &ThreadObservation,
          prev_state: Option<&RaceState>,
          time: usize|
          -> Result<RaceState, ContextError> {
        // Initialize or evolve state
        let mut state = match prev_state {
            None => RaceState::new(cfg.n_threads),
            Some(prev) => {
                let mut new_state = prev.clone();
                new_state.time = time;
                new_state.races_this_step = 0;

                // Advance existing operations
                for access in &mut new_state.thread_accesses {
                    if let Some(ma) = access {
                        if ma.duration_remaining > 0 {
                            ma.duration_remaining -= 1;
                        }
                        if ma.duration_remaining == 0 {
                            *access = None; // Operation completed
                        }
                    }
                }

                new_state
            }
        };

        // Process each thread
        for (thread_id, &is_scheduled) in obs.scheduled.iter().enumerate() {
            if !is_scheduled {
                continue; // Thread not scheduled
            }

            // If thread is idle, possibly start new operation
            if state.thread_accesses[thread_id].is_none() {
                // For SMC compatibility, we need stable random streams per thread
                // that don't depend on time, but we add randomness through the distribution params
                let thread_seed = thread_id as f64 * 0.1;

                // Probability of starting operation (varies with load and time)
                let start_prob = ctx.sample(
                    thread_time_indexed("thread_start", thread_id, time),
                    &beta(
                        3.0 + thread_seed,
                        (time as f64).mul_add(0.01, obs.system_load.mul_add(2.0, 1.0)),
                    ),
                )?;

                if start_prob > 0.3 {
                    // Choose memory address to access
                    let address = if cfg.memory_addresses.len() == 1 {
                        // Single address case - no need to sample
                        cfg.memory_addresses[0]
                    } else {
                        let addr_idx = ctx.sample(
                            thread_time_indexed("thread_addr", thread_id, time),
                            &uniform_categorical(cfg.memory_addresses.len()),
                        )? as usize;
                        cfg.memory_addresses[addr_idx]
                    };

                    // Determine if read or write
                    let is_write = ctx.sample(
                        thread_time_indexed("thread_write", thread_id, time),
                        &bernoulli(cfg.write_probability),
                    )? > 0.5;

                    // Sample operation duration (affected by system load)
                    let load_factor = obs.system_load.mul_add(cfg.load_sensitivity, 1.0);
                    let duration = ctx.sample(
                        thread_time_indexed("thread_dur", thread_id, time),
                        &gamma(2.0, f64::from(cfg.base_duration) * load_factor / 2.0),
                    )? as u32
                        + 1;

                    state.thread_accesses[thread_id] = Some(MemoryAccess {
                        address,
                        is_write,
                        duration_remaining: duration,
                        operation_id: time * 1000 + thread_id,
                    });

                    trace!(
                        "Thread {} started {} at 0x{:x} for {} steps",
                        thread_id,
                        if is_write { "write" } else { "read" },
                        address,
                        duration
                    );
                }
            }
        }

        // Detect races in current configuration
        state.races_this_step = state.detect_races();
        state.race_count += state.races_this_step;

        // Observation model: how well does this execution match observed load?
        // More active threads should correlate with higher system load
        let active_threads = state.thread_accesses.iter().filter(|a| a.is_some()).count() as f64;
        let expected_load = active_threads / cfg.n_threads as f64;

        // Weight particles by how well they match observed system state
        // Use time-specific address for observations since they're not replayed
        ctx.observe(
            time_indexed("load_obs", time),
            &normal(expected_load, 0.2),
            obs.system_load,
        )?;

        Ok(state)
    }
}

/// Generate realistic thread scheduling observations
fn generate_observations(n_threads: usize, n_steps: usize, scenario: &str) -> Vec<ThreadObservation> {
    let mut rng = new_rng_seeded(42);

    (0..n_steps)
        .map(|t| {
            let (scheduled, system_load) = match scenario {
                "high_contention" => {
                    // All threads frequently scheduled, high load
                    let scheduled = (0..n_threads).map(|_| rng.f64() > 0.2).collect();
                    let load = 0.2f64.mul_add(rng.f64(), 0.7);
                    (scheduled, load)
                }
                "bursty" => {
                    // Alternating periods of high and low activity
                    let burst = (t / 10) % 2 == 0;
                    let scheduled = (0..n_threads)
                        .map(|_| rng.f64() > if burst { 0.3 } else { 0.8 })
                        .collect();
                    let load = if burst {
                        0.2f64.mul_add(rng.f64(), 0.8)
                    } else {
                        0.2f64.mul_add(rng.f64(), 0.2)
                    };
                    (scheduled, load)
                }
                _ => {
                    // Normal operation
                    let scheduled = (0..n_threads).map(|_| rng.f64() > 0.5).collect();
                    let load = 0.3f64.mul_add(rng.f64(), 0.4);
                    (scheduled, load)
                }
            };

            ThreadObservation { scheduled, system_load }
        })
        .collect()
}

/// Results from race analysis
#[derive(Debug)]
#[allow(dead_code)]
struct RaceAnalysis {
    /// Probability of at least one race
    race_probability: f64,
    /// Average number of races
    mean_races: f64,
    /// Maximum races in any particle
    max_races: u32,
    /// Time series of race rates
    race_timeline: Vec<f64>,
    /// Effective sample sizes over time
    ess_history: Vec<f64>,
    /// When resampling occurred
    resampling_times: Vec<usize>,
}

impl fmt::Display for RaceAnalysis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Race Analysis:")?;
        writeln!(f, "  Probability: {:.2}%", self.race_probability * 100.0)?;
        writeln!(f, "  Mean races: {:.1}", self.mean_races)?;
        writeln!(f, "  Max races: {}", self.max_races)?;
        write!(f, "  Resampling: {} times", self.resampling_times.len())?;
        Ok(())
    }
}

/// Analyze race conditions using SMC
fn analyze_races(
    config: &WorkloadConfig,
    observations: &[ThreadObservation],
    n_particles: usize,
) -> Result<RaceAnalysis, Box<dyn std::error::Error>> {
    info!(
        "Analyzing {} threads over {} time steps with {} particles",
        config.n_threads,
        observations.len(),
        n_particles
    );

    let mut smc_config = SMCConfig::new(n_particles).seed(42).resampling_threshold(0.5);
    smc_config.parallel_execution = true;

    let model = race_detection_model(config);
    let smc = SMC::new();

    let start = std::time::Instant::now();
    let result = smc.run(model, observations, &smc_config)?;
    let elapsed = start.elapsed();

    info!("SMC completed in {:.2}s", elapsed.as_secs_f64());

    // Extract race statistics
    let final_states: Vec<_> = result.particles.iter().map(|p| &p.value).collect();

    let total_races: Vec<_> = final_states.iter().map(|s| s.race_count).collect();

    let particles_with_races = total_races.iter().filter(|&&r| r > 0).count();

    let race_probability = particles_with_races as f64 / n_particles as f64;
    let mean_races = f64::from(total_races.iter().sum::<u32>()) / n_particles as f64;
    let max_races = *total_races.iter().max().unwrap_or(&0);

    // Build timeline (simplified - would need to track per-step in real implementation)
    let race_timeline = (0..observations.len())
        .map(|t| mean_races * (t + 1) as f64 / observations.len() as f64)
        .collect();

    Ok(RaceAnalysis {
        race_probability,
        mean_races,
        max_races,
        race_timeline,
        ess_history: result.effective_sample_sizes,
        resampling_times: result.resampling_times,
    })
}

/// Demonstrate basic race detection
fn demo_basic() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Basic Race Detection with SMC ===\n");

    let config = WorkloadConfig {
        n_threads: 2,
        memory_addresses: vec![0x1000], // Single shared location
        write_probability: 0.5,
        base_duration: 5,
        load_sensitivity: 1.0,
    };

    println!("Scenario: 2 threads, 1 shared memory location");
    println!("Write probability: 50%");
    println!("Operation duration: ~5 time steps\n");

    let observations = generate_observations(2, 50, "high_contention");
    let analysis = analyze_races(&config, &observations, 1000)?;

    println!("{analysis}");

    if analysis.race_probability > 0.5 {
        println!("\n⚠️  High race risk detected!");
    }

    Ok(())
}

/// Demonstrate scaling behavior
fn demo_scaling() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Race Probability vs Thread Count ===\n");

    for n_threads in [2, 4, 8, 16] {
        let config = WorkloadConfig {
            n_threads,
            memory_addresses: vec![0x1000, 0x2000], // Two shared locations
            write_probability: 0.3,
            base_duration: 3,
            load_sensitivity: 1.5,
        };

        let observations = generate_observations(n_threads, 30, "normal");
        let analysis = analyze_races(&config, &observations, 500)?;

        println!(
            "{:2} threads: {:.1}% race probability, {:.1} mean races",
            n_threads,
            analysis.race_probability * 100.0,
            analysis.mean_races
        );
    }

    Ok(())
}

/// Demonstrate different workload patterns
fn demo_workloads() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Workload Pattern Analysis ===\n");

    let config = WorkloadConfig::default();

    for scenario in ["normal", "high_contention", "bursty"] {
        let observations = generate_observations(config.n_threads, 40, scenario);
        let analysis = analyze_races(&config, &observations, 500)?;

        println!(
            "{:15}: {:.1}% race probability",
            scenario,
            analysis.race_probability * 100.0
        );
    }

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing for debugging
    tracing_subscriber::fmt().with_max_level(tracing::Level::WARN).init();

    println!("🔬 Probabilistic Race Detection using SMC");
    println!("========================================\n");

    println!("This example demonstrates how Sequential Monte Carlo can:");
    println!("• Track race probabilities as systems evolve");
    println!("• Weight execution scenarios by observed behavior");
    println!("• Provide probabilistic (not just binary) race analysis\n");

    demo_basic()?;
    demo_scaling()?;
    demo_workloads()?;

    println!("\n=== Key Advantages of SMC for Race Detection ===\n");
    println!("1. **Temporal Analysis**: See how race risk evolves over time");
    println!("2. **Probabilistic Results**: Get risk percentages, not just yes/no");
    println!("3. **System-Aware**: Incorporates load and scheduling observations");
    println!("4. **Efficient**: Particles focus on likely execution paths");
    println!("5. **Actionable**: Identifies high-risk memory locations and conditions");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_race_detection_logic() {
        let mut state = RaceState::new(3);

        // No races initially
        assert_eq!(state.detect_races(), 0);

        // Two threads reading same address - no race
        state.thread_accesses[0] = Some(MemoryAccess {
            address: 0x1000,
            is_write: false,
            duration_remaining: 5,
            operation_id: 1,
        });
        state.thread_accesses[1] = Some(MemoryAccess {
            address: 0x1000,
            is_write: false,
            duration_remaining: 3,
            operation_id: 2,
        });
        assert_eq!(state.detect_races(), 0);

        // One thread writing - race detected
        state.thread_accesses[1] = Some(MemoryAccess {
            address: 0x1000,
            is_write: true,
            duration_remaining: 3,
            operation_id: 3,
        });
        assert_eq!(state.detect_races(), 1);

        // Multiple races
        state.thread_accesses[2] = Some(MemoryAccess {
            address: 0x1000,
            is_write: true,
            duration_remaining: 2,
            operation_id: 4,
        });
        assert_eq!(state.detect_races(), 3); // All pairs race
    }

    #[test]
    fn test_state_evolution() {
        let mut state = RaceState::new(2);

        // Add an operation with duration 3
        state.thread_accesses[0] = Some(MemoryAccess {
            address: 0x1000,
            is_write: true,
            duration_remaining: 3,
            operation_id: 1,
        });

        // Clone and evolve
        let mut evolved = state.clone();
        for access in &mut evolved.thread_accesses {
            if let Some(ma) = access {
                ma.duration_remaining -= 1;
                if ma.duration_remaining == 0 {
                    *access = None;
                }
            }
        }

        // Check duration decreased
        assert_eq!(evolved.thread_accesses[0].as_ref().unwrap().duration_remaining, 2);

        // Evolve twice more
        for _ in 0..2 {
            for access in &mut evolved.thread_accesses {
                if let Some(ma) = access {
                    ma.duration_remaining -= 1;
                    if ma.duration_remaining == 0 {
                        *access = None;
                    }
                }
            }
        }

        // Operation should be completed
        assert!(evolved.thread_accesses[0].is_none());
    }

    #[test]
    fn test_observation_generation() {
        let obs = generate_observations(4, 10, "normal");
        assert_eq!(obs.len(), 10);

        for o in &obs {
            assert_eq!(o.scheduled.len(), 4);
            assert!(o.system_load >= 0.0 && o.system_load <= 1.0);
        }
    }

    #[test]
    fn test_workload_config() {
        let config = WorkloadConfig::default();
        assert_eq!(config.n_threads, 4);
        assert!(!config.memory_addresses.is_empty());
        assert!(config.write_probability > 0.0 && config.write_probability < 1.0);
    }
}
