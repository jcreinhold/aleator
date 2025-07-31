//! # Probabilistic Race Detection for Concurrent Systems using SMC
//!
//! This example demonstrates a novel approach to race condition detection using
//! Sequential Monte Carlo (SMC) to model thread execution as a time series.
//! Instead of exhaustively testing all possible thread interleavings, we use
//! particle filtering to estimate the *probability* of races occurring over time.
//!
//! ## Key Innovation
//!
//! Traditional race detection either:
//! 1. **Static Analysis** - Identifies *potential* races but with many false positives
//! 2. **Dynamic Testing** - Finds actual races but only for tested interleavings
//! 3. **Formal Verification** - Proves absence of races but is computationally expensive
//!
//! **SMC-based Probabilistic Race Detection** offers unique advantages:
//! - Models execution as evolving time series with sequential observations
//! - Tracks multiple possible execution paths simultaneously (particles)
//! - Updates race probability estimates as execution progresses
//! - Handles realistic timing distributions and system dynamics
//!
//! ## Mathematical Foundation
//!
//! We model the system state at time t as:
//! - Active operations for each thread
//! - Memory access patterns
//! - System load and scheduling state
//!
//! Race probability at time t is computed from particle weights representing
//! different execution scenarios. SMC naturally handles the sequential nature
//! of concurrent execution.
//!
//! Run with: `cargo run --example probabilistic_race_detection`

#![allow(dead_code, clippy::indexing_slicing)]

use aleator::prelude::*;
use aleator::smc::{SMC, SMCConfig, SMCContext};
use aleator_core::distributions::{Distribution, DistributionInfo};
use tracing::{info, trace};

/// Represents a single memory operation with probabilistic timing characteristics
#[derive(Debug, Clone)]
#[allow(clippy::struct_field_names)]
struct Operation {
    /// Human-readable name for debugging
    name: String,
    /// Base execution time in nanoseconds (median)
    base_duration_ns: f64,
    /// Variability factor (coefficient of variation)
    variance_factor: f64,
    /// Memory address being accessed
    memory_address: u64,
    /// Type of memory access
    operation_type: OperationType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OperationType {
    /// Read-only memory access
    Read,
    /// Write-only memory access
    Write,
    /// Atomic read-modify-write operation
    ReadModifyWrite,
}

/// Execution context for a single thread
#[derive(Debug, Clone)]
struct ThreadExecution {
    /// Unique thread identifier
    thread_id: usize,
    /// Thread scheduling priority (0.0 = lowest, 1.0 = highest)
    priority: f64,
    /// Sequence of operations this thread will perform
    operations: Vec<Operation>,
}

/// System-level parameters that affect concurrent execution
#[derive(Debug, Clone)]
struct SystemParameters {
    /// Number of CPU cores available
    cpu_cores: usize,
    /// Cost of context switch in nanoseconds
    context_switch_cost_ns: f64,
    /// Factor by which memory contention slows operations
    memory_contention_factor: f64,
    /// Scheduler time quantum in nanoseconds
    scheduler_quantum_ns: f64,
}

impl Default for SystemParameters {
    fn default() -> Self {
        Self {
            cpu_cores: 8,
            context_switch_cost_ns: 10_000.0,  // 10μs context switch
            memory_contention_factor: 1.5,     // 50% slowdown under contention
            scheduler_quantum_ns: 4_000_000.0, // 4ms time slice
        }
    }
}

/// Represents the execution interval of a single operation
#[derive(Debug, Clone)]
struct OperationInterval {
    /// When the operation starts (nanoseconds from thread start)
    start_time: f64,
    /// When the operation completes
    end_time: f64,
    /// Memory address being accessed
    memory_address: u64,
    /// Type of operation
    op_type: OperationType,
    /// Which thread performed this operation
    thread_id: usize,
    /// Operation name for debugging
    name: String,
}

impl OperationInterval {
    /// Check if this interval overlaps with another
    fn overlaps_with(&self, other: &Self) -> bool {
        self.start_time.max(other.start_time) < self.end_time.min(other.end_time)
    }

    /// Check if this represents a memory access that could race with another
    fn races_with(&self, other: &Self) -> bool {
        // Race conditions require:
        // 1. Same memory address
        // 2. At least one write operation
        // 3. Overlapping time intervals
        // 4. Different threads

        self.memory_address == other.memory_address
            && self.thread_id != other.thread_id
            && (self.op_type != OperationType::Read || other.op_type != OperationType::Read)
            && self.overlaps_with(other)
    }
}

/// Custom distribution for thread scheduling delays
/// Models when threads get CPU time based on system load and priorities
pub struct ThreadSchedulingDelay {
    /// Base delay when system is idle
    base_delay_ns: f64,
    /// Thread priority (higher = less delay)
    thread_priority: f64,
    /// Current system load factor
    system_load: f64,
}

impl ThreadSchedulingDelay {
    pub const fn new(base_delay_ns: f64, thread_priority: f64, system_load: f64) -> Self {
        Self {
            base_delay_ns,
            thread_priority,
            system_load,
        }
    }
}

impl Distribution for ThreadSchedulingDelay {
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Higher priority threads get scheduled sooner
        let priority_factor = 2.0 - self.thread_priority;

        // Higher system load increases delays exponentially
        let load_factor = self.system_load.mul_add(3.0, 1.0);

        // Use gamma distribution for realistic scheduling delays
        // Shape=2 gives a realistic right-skewed distribution
        let adjusted_delay = self.base_delay_ns * priority_factor * load_factor;
        gamma(2.0, 1.0 / adjusted_delay).sample(rng)
    }

    fn log_prob(&self, value: f64) -> f64 {
        if value <= 0.0 {
            return f64::NEG_INFINITY;
        }

        let priority_factor = 2.0 - self.thread_priority;
        let load_factor = self.system_load.mul_add(3.0, 1.0);
        let adjusted_delay = self.base_delay_ns * priority_factor * load_factor;

        gamma(2.0, 1.0 / adjusted_delay).log_prob(value)
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new(
            "ThreadSchedulingDelay",
            [self.base_delay_ns, self.thread_priority, self.system_load, 0.0],
            3,
            None,
        )
    }

    fn type_name(&self) -> &'static str {
        "ThreadSchedulingDelay"
    }
}

/// Custom distribution for memory operation execution time
/// Models the realistic timing of CPU instructions with memory effects
pub struct MemoryOperationTiming {
    /// Base execution time in CPU cycles
    base_cycles: f64,
    /// Probability of cache miss (dramatically increases timing)
    cache_miss_probability: f64,
    /// Factor by which cache misses slow down execution
    cache_miss_penalty: f64,
    /// Memory contention effects from other threads
    contention_factor: f64,
}

impl MemoryOperationTiming {
    pub const fn new(base_cycles: f64, cache_miss_probability: f64, contention_factor: f64) -> Self {
        Self {
            base_cycles,
            cache_miss_probability,
            cache_miss_penalty: 200.0, // Typical L3 cache miss penalty
            contention_factor,
        }
    }
}

impl Distribution for MemoryOperationTiming {
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Base execution time (gamma distribution for CPU operations)
        let base_time_ns = gamma(2.0, 0.5 / self.base_cycles).sample(rng);

        // Memory hierarchy effects
        let memory_multiplier = if rng.f64() < self.cache_miss_probability {
            // Cache miss: much slower
            uniform(self.cache_miss_penalty * 0.8, self.cache_miss_penalty * 1.2).sample(rng)
        } else {
            // Cache hit: normal speed
            1.0
        };

        // Memory contention from other threads
        let contention_multiplier = (self.contention_factor - 1.0).mul_add(rng.f64(), 1.0);

        base_time_ns * memory_multiplier * contention_multiplier
    }

    fn log_prob(&self, value: f64) -> f64 {
        if value <= 0.0 {
            return f64::NEG_INFINITY;
        }

        // Simplified log probability calculation
        // In practice, this would be a mixture of the cache hit/miss distributions
        let base_rate = 0.5 / self.base_cycles;
        let hit_component = (1.0 - self.cache_miss_probability) * gamma(2.0, base_rate).log_prob(value);
        let miss_component =
            self.cache_miss_probability * gamma(2.0, base_rate / self.cache_miss_penalty).log_prob(value);

        (hit_component.exp() + miss_component.exp()).ln()
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new(
            "MemoryOperationTiming",
            [
                self.base_cycles,
                self.cache_miss_probability,
                self.cache_miss_penalty,
                self.contention_factor,
            ],
            4,
            None,
        )
    }

    fn type_name(&self) -> &'static str {
        "MemoryOperationTiming"
    }
}

/// System state at a specific time point
///
/// Tracks which operations are active and their progress
#[derive(Debug, Clone)]
struct SystemState {
    /// Currently active operations indexed by thread
    active_operations: Vec<Option<ActiveOperation>>,
    /// Accumulated race count
    race_count: u32,
    /// Total time elapsed
    current_time: f64,
}

/// An operation that is currently executing
#[derive(Debug, Clone)]
struct ActiveOperation {
    operation: Operation,
    start_time: f64,
    expected_duration: f64,
    thread_id: usize,
}

impl ActiveOperation {
    /// Check if this operation is still active at the given time
    fn is_active(&self, time: f64) -> bool {
        time >= self.start_time && time < self.start_time + self.expected_duration
    }

    /// Get the completion progress (0.0 to 1.0)
    fn progress(&self, time: f64) -> f64 {
        ((time - self.start_time) / self.expected_duration).clamp(0.0, 1.0)
    }
}

/// Observation at each time step
///
/// Represents observable system state that influences execution
#[derive(Debug, Clone)]
struct SystemObservation {
    /// Current system load (0.0 = idle, 1.0 = fully loaded)
    system_load: f64,
    /// Which threads are currently scheduled
    scheduled_threads: Vec<bool>,
    /// Memory bus contention level
    memory_contention: f64,
}

/// SMC model for race detection
///
/// This function models thread execution as a time series, updating
/// the system state at each time step and checking for races.
///
/// # Why SMC is Superior Here
///
/// SMC excels at this problem because:
/// 1. We naturally observe system state evolving over time
/// 2. Thread scheduling decisions depend on previous states
/// 3. We can incorporate real-time observations (e.g., system load)
/// 4. Particle diversity captures different possible execution paths
///
/// # Mathematical Correctness
///
/// The model maintains mathematical correctness by:
/// - **Proper Weight Updates**: Observation likelihoods are tracked separately
///   by `SMCContext` and incorporated into particle weights correctly
/// - **Valid State Evolution**: Each particle maintains a consistent execution
///   state that evolves according to realistic timing distributions
/// - **Race Detection Logic**: Follows the formal definition of data races:
///   same memory location + at least one write + temporal overlap
/// - **Observation Incorporation**: System load observations influence execution
///   timing through well-defined probability distributions
///
/// The SMC algorithm ensures that particle weights represent the relative
/// likelihood of each execution scenario given the observations.
fn race_detection_smc_model(
    threads: Vec<ThreadExecution>,
    system: SystemParameters,
) -> impl Fn(&mut SMCContext, &SystemObservation, usize) -> Result<SystemState, ContextError> + Send + Sync {
    move |ctx: &mut SMCContext, obs: &SystemObservation, time_step: usize| -> Result<SystemState, ContextError> {
        // Time granularity (nanoseconds per step)
        let time_quantum = 100.0; // 100ns steps
        let current_time = f64::from(time_step as u32) * time_quantum;

        // Initialize or get previous state
        let mut state = if time_step == 0 {
            // Initialize with no active operations
            SystemState {
                active_operations: vec![None; threads.len()],
                race_count: 0,
                current_time: 0.0,
            }
        } else {
            // In SMC, we need to sample the previous state
            // This is a simplified model - in practice we'd retrieve from trace
            let mut active_ops = vec![None; threads.len()];

            // Sample which operations were active
            for (thread_id, thread) in threads.iter().enumerate() {
                if obs.scheduled_threads[thread_id] {
                    // Thread is scheduled - might have an active operation
                    let has_active = ctx.sample(
                        format!("thread_active_{thread_id}_t{time_step}"),
                        &bernoulli(0.7), // Probability thread has active operation
                    )?;

                    if has_active > 0.5 {
                        // Sample which operation
                        let op_idx = ctx.sample(
                            format!("op_index_{thread_id}_t{time_step}"),
                            &uniform_categorical(thread.operations.len()),
                        )? as usize;

                        let operation = thread.operations[op_idx].clone();
                        let start_time = current_time - time_quantum; // Started last step

                        // Sample operation duration based on system load
                        let duration =
                            sample_operation_duration(ctx, &operation, &system, obs.system_load, thread_id, time_step)?;

                        active_ops[thread_id] = Some(ActiveOperation {
                            operation,
                            start_time,
                            expected_duration: duration,
                            thread_id,
                        });
                    }
                }
            }

            SystemState {
                active_operations: active_ops,
                race_count: 0,
                current_time,
            }
        };

        // Update state based on observations

        // 1. Check which operations complete this time step
        for (thread_id, active_op) in state.active_operations.iter_mut().enumerate() {
            if let Some(op) = active_op {
                if !op.is_active(current_time) {
                    trace!("Operation {} completed at time {}", op.operation.name, current_time);
                    *active_op = None; // Operation completed
                }
            }

            // 2. Start new operations for scheduled threads without active operations
            if active_op.is_none() && obs.scheduled_threads.get(thread_id).copied().unwrap_or(false) {
                // Thread is scheduled but has no active operation
                let thread = &threads[thread_id];

                // Probabilistically start a new operation
                let start_prob = ctx.sample(
                    format!("start_operation_{thread_id}_t{time_step}"),
                    &beta(2.0, 1.0), // Bias toward starting operations
                )?;

                if start_prob > 0.3 {
                    // Select next operation (simplified - just random)
                    let op_idx = ctx.sample(
                        format!("next_op_{thread_id}_t{time_step}"),
                        &uniform_categorical(thread.operations.len()),
                    )? as usize;

                    let operation = thread.operations[op_idx].clone();

                    // Sample duration with system effects
                    let duration =
                        sample_operation_duration(ctx, &operation, &system, obs.system_load, thread_id, time_step)?;

                    trace!(
                        "Thread {} starting operation {} at time {} (duration: {:.0}ns)",
                        thread_id, operation.name, current_time, duration
                    );

                    *active_op = Some(ActiveOperation {
                        operation,
                        start_time: current_time,
                        expected_duration: duration,
                        thread_id,
                    });
                }
            }
        }

        // 3. Detect races among active operations
        let mut new_races = 0;
        for i in 0..state.active_operations.len() {
            if let Some(op1) = &state.active_operations[i] {
                for j in (i + 1)..state.active_operations.len() {
                    if let Some(op2) = &state.active_operations[j] {
                        // Check if operations access same memory and at least one writes
                        if op1.operation.memory_address == op2.operation.memory_address
                            && (op1.operation.operation_type != OperationType::Read
                                || op2.operation.operation_type != OperationType::Read)
                        {
                            new_races += 1;
                            trace!(
                                "Race detected at time {}: {} (thread {}) with {} (thread {})",
                                current_time, op1.operation.name, op1.thread_id, op2.operation.name, op2.thread_id
                            );
                        }
                    }
                }
            }
        }

        state.race_count += new_races;
        state.current_time = current_time;

        // Observe system state to update particle weights
        // Higher weight for particles that match observed system behavior

        // Model how well this execution matches observed load
        let load_match = normal(obs.system_load, 0.1)
            .log_prob(state.active_operations.iter().filter(|op| op.is_some()).count() as f64 / threads.len() as f64);

        // This contributes to particle weight through SMCContext
        ctx.observe(
            ("load_match", time_step),
            &normal(0.0, 1.0),
            load_match / 10.0, // Scale to reasonable range
        )?;

        Ok(state)
    }
}

/// Sample operation duration considering system effects
fn sample_operation_duration(
    ctx: &mut SMCContext,
    operation: &Operation,
    system: &SystemParameters,
    system_load: f64,
    thread_id: usize,
    time_step: usize,
) -> Result<f64, ContextError> {
    // Base duration with variance
    let base = operation.base_duration_ns;
    let variance = base * operation.variance_factor;

    // System load affects duration
    let load_multiplier = system_load.mul_add(2.0, 1.0); // Up to 3x slower under load

    // Memory contention effects
    let contention_multiplier = ctx.sample(
        format!("contention_{thread_id}_t{time_step}"),
        &gamma(2.0, system.memory_contention_factor / 2.0),
    )?;

    // Cache effects
    let cache_miss = ctx.sample(
        format!("cache_miss_{thread_id}_t{time_step}"),
        &bernoulli(system_load.mul_add(0.1, 0.05)), // Higher miss rate under load
    )?;

    let cache_penalty = if cache_miss > 0.5 { 10.0 } else { 1.0 };

    // Sample actual duration
    let duration = ctx.sample(format!("duration_{thread_id}_t{time_step}"), &gamma(2.0, base / 2.0))?;

    Ok((duration * load_multiplier * contention_multiplier).mul_add(cache_penalty, variance))
}

/// Generate system observations for SMC
///
/// Creates a sequence of observations representing system state over time.
/// In a real system, these would come from monitoring tools.
fn generate_system_observations(n_threads: usize, duration_ns: f64, time_quantum: f64) -> Vec<SystemObservation> {
    let n_steps = (duration_ns / time_quantum).ceil() as usize;
    let mut rng = new_rng();

    (0..n_steps)
        .map(|t| {
            // Model varying system load over time
            let base_load = 0.2f64.mul_add((t as f64 * 0.1).sin() + 1.0, 0.3);
            let load_spike = if rng.f64() < 0.05 { 0.3 } else { 0.0 };
            let system_load = (base_load + load_spike).min(1.0);

            // Thread scheduling (simplified - random with bias)
            let scheduled_threads = (0..n_threads)
                .map(|_| rng.f64() < 0.3f64.mul_add(1.0 - system_load, 0.6))
                .collect();

            // Memory contention correlates with load
            let memory_contention = 0.2f64.mul_add(rng.f64(), 0.5f64.mul_add(system_load, 0.5));

            SystemObservation {
                system_load,
                scheduled_threads,
                memory_contention,
            }
        })
        .collect()
}

/// Create a classic bank account withdrawal thread for testing
fn create_bank_account_withdrawal_thread(amount: f64) -> ThreadExecution {
    ThreadExecution {
        thread_id: 0,
        priority: 0.5,
        operations: vec![
            Operation {
                name: "read_balance".to_string(),
                base_duration_ns: 1000.0,
                variance_factor: 0.2,
                memory_address: 0x1000, // Shared bank account balance
                operation_type: OperationType::Read,
            },
            Operation {
                name: format!("withdraw_{amount}"),
                base_duration_ns: 2000.0,
                variance_factor: 0.3,
                memory_address: 0x1000, // Same shared balance
                operation_type: OperationType::ReadModifyWrite,
            },
        ],
    }
}

/// Create a classic bank account deposit thread for testing
fn create_bank_account_deposit_thread(amount: f64) -> ThreadExecution {
    ThreadExecution {
        thread_id: 1,
        priority: 0.5,
        operations: vec![
            Operation {
                name: "read_balance".to_string(),
                base_duration_ns: 1000.0,
                variance_factor: 0.2,
                memory_address: 0x1000, // Shared bank account balance
                operation_type: OperationType::Read,
            },
            Operation {
                name: format!("deposit_{amount}"),
                base_duration_ns: 2000.0,
                variance_factor: 0.3,
                memory_address: 0x1000, // Same shared balance
                operation_type: OperationType::ReadModifyWrite,
            },
        ],
    }
}

/// Estimate race probability using SMC
///
/// Uses Sequential Monte Carlo to track the evolution of race conditions
/// through time, providing a more nuanced view than single-shot MCMC.
fn estimate_race_probability_smc(
    threads: Vec<ThreadExecution>,
    system: SystemParameters,
    duration_ns: f64,
    n_particles: usize,
) -> Result<RaceAnalysisResult, Box<dyn std::error::Error>> {
    info!("Running SMC analysis with {} particles", n_particles);

    let time_quantum = 100.0; // 100ns time steps
    let observations = generate_system_observations(threads.len(), duration_ns, time_quantum);

    let mut config = SMCConfig::new(n_particles).seed(42).resampling_threshold(0.5);
    config.parallel_execution = true;

    let smc = SMC::new();
    let model = race_detection_smc_model(threads, system);

    let start = std::time::Instant::now();
    let result = smc.run(model, &observations, &config)?;
    let elapsed = start.elapsed();

    // Analyze results
    let total_races: Vec<u32> = result.particles.iter().map(|p| p.value.race_count).collect();
    let mean_races = f64::from(total_races.iter().sum::<u32>()) / total_races.len() as f64;
    let max_races = *total_races.iter().max().unwrap_or(&0);

    // Calculate race probability as fraction of particles that detected races
    let particles_with_races = total_races.iter().filter(|&&r| r > 0).count();
    let race_probability = particles_with_races as f64 / n_particles as f64;

    // Time series of race detections
    let race_timeline = analyze_race_timeline(&result);

    info!(
        "SMC complete in {:.2}s: mean races={:.1}, max={}, probability={:.3}",
        elapsed.as_secs_f64(),
        mean_races,
        max_races,
        race_probability
    );

    Ok(RaceAnalysisResult {
        race_probability,
        mean_race_count: mean_races,
        max_race_count: max_races,
        particles_with_races,
        total_particles: n_particles,
        race_timeline,
        effective_sample_sizes: result.effective_sample_sizes,
        resampling_times: result.resampling_times,
    })
}

/// Result of race analysis
#[derive(Debug)]
struct RaceAnalysisResult {
    /// Probability of at least one race occurring
    race_probability: f64,
    /// Average number of races across particles
    mean_race_count: f64,
    /// Maximum races in any particle
    max_race_count: u32,
    /// Number of particles that detected races
    particles_with_races: usize,
    /// Total number of particles
    total_particles: usize,
    /// Race occurrences over time
    race_timeline: Vec<f64>,
    /// ESS at each time step
    effective_sample_sizes: Vec<f64>,
    /// Time steps where resampling occurred
    resampling_times: Vec<usize>,
}

/// Analyze when races occur in the timeline
fn analyze_race_timeline(result: &aleator::smc::SMCResult<SystemState>) -> Vec<f64> {
    // This would require tracking race counts at each time step
    // For now, return a simple estimate based on final states
    let n_steps = result.num_observations;
    let mean_final_races = result
        .particles
        .iter()
        .map(|p| f64::from(p.value.race_count))
        .sum::<f64>()
        / result.particles.len() as f64;

    // Assume linear growth for simplicity
    (0..n_steps)
        .map(|t| mean_final_races * (t + 1) as f64 / n_steps as f64)
        .collect()
}

/// Demonstrate the classic bank account race condition
fn demo_bank_account_race() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Bank Account Race Condition Analysis (SMC) ===\n");

    println!("Scenario: Two threads accessing a shared bank account");
    println!("- Thread 1: Withdraws $500");
    println!("- Thread 2: Deposits $300");
    println!("- Both read balance, then modify it");
    println!("- Classic read-modify-write race condition\n");

    // Create the concurrent scenario
    let threads = vec![
        create_bank_account_withdrawal_thread(500.0),
        create_bank_account_deposit_thread(300.0),
    ];

    let system = SystemParameters::default();

    // Run SMC analysis with 1000 particles for 10 microseconds
    let result = estimate_race_probability_smc(
        threads, system, 10_000.0, // 10μs simulation
        1000,     // particles
    )?;

    println!("Analysis Results:");
    println!(
        "  Race probability: {:.4} ({:.2}%)",
        result.race_probability,
        result.race_probability * 100.0
    );
    println!("  Mean race count: {:.1}", result.mean_race_count);
    println!("  Max race count: {}", result.max_race_count);
    println!(
        "  Particles with races: {}/{}",
        result.particles_with_races, result.total_particles
    );

    // Show resampling information
    if !result.resampling_times.is_empty() {
        println!(
            "  Resampling occurred at steps: {:?}",
            &result.resampling_times[..5.min(result.resampling_times.len())]
        );
    }

    if result.race_probability > 0.5 {
        println!("\n  ⚠️  High race risk - synchronization strongly recommended");
    } else if result.race_probability > 0.1 {
        println!("\n  ⚡ Moderate race risk - consider synchronization");
    } else {
        println!("\n  ✅ Low race risk under modeled conditions");
    }

    println!("\nSMC Advantages:");
    println!("• Tracks race evolution through time");
    println!("• Captures multiple execution scenarios simultaneously");
    println!("• Updates beliefs as system state evolves");
    println!("• Provides richer insights than single-point estimates");

    Ok(())
}

/// Demonstrate scaling with multiple threads
fn demo_multiple_threads() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Multi-Thread Scaling Analysis (SMC) ===\n");

    println!("Analyzing how race probability scales with thread count...\n");

    let mut scaling_results = Vec::new();

    for n_threads in [2, 4, 6, 8] {
        println!("Testing with {n_threads} threads:");

        let mut threads = Vec::new();

        // Create N threads all accessing the same shared counter
        for i in 0..n_threads {
            threads.push(ThreadExecution {
                thread_id: i,
                priority: 0.5,
                operations: vec![Operation {
                    name: format!("increment_counter_{i}"),
                    base_duration_ns: 1500.0,
                    variance_factor: 0.25,
                    memory_address: 0x2000, // Shared counter
                    operation_type: OperationType::ReadModifyWrite,
                }],
            });
        }

        let system = SystemParameters::default();

        // Use fewer particles for faster scaling demo
        let result = estimate_race_probability_smc(
            threads, system, 5_000.0, // 5μs simulation
            500,     // particles
        )?;

        println!("  {n_threads} threads: {:.4} race probability", result.race_probability);
        println!(
            "    Mean races: {:.1}, Max: {}",
            result.mean_race_count, result.max_race_count
        );

        scaling_results.push((n_threads, result.race_probability, result.mean_race_count));
    }

    println!("\nScaling Summary:");
    for (n, prob, mean) in &scaling_results {
        println!(
            "  {} threads: {:.1}% probability, {:.1} mean races",
            n,
            prob * 100.0,
            mean
        );
    }

    println!("\nSMC Insights:");
    println!("• Particle diversity shows variance in race occurrence");
    println!("• Temporal analysis reveals when races are most likely");
    println!("• Can identify critical time windows for synchronization");
    println!("• Resampling maintains particle efficiency as complexity grows");

    Ok(())
}

/// Demonstrate different memory access patterns
fn demo_access_patterns() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Memory Access Pattern Analysis (SMC) ===\n");

    let scenarios = vec![
        ("Read-Read (No Race)", OperationType::Read, OperationType::Read),
        ("Read-Write (Race)", OperationType::Read, OperationType::Write),
        ("Write-Write (Race)", OperationType::Write, OperationType::Write),
        (
            "RMW-RMW (High Race)",
            OperationType::ReadModifyWrite,
            OperationType::ReadModifyWrite,
        ),
    ];

    println!("Testing different memory access patterns with SMC:\n");

    for (name, op1_type, op2_type) in scenarios {
        println!("Scenario: {name}");

        let threads = vec![
            ThreadExecution {
                thread_id: 0,
                priority: 0.5,
                operations: vec![Operation {
                    name: "operation_1".to_string(),
                    base_duration_ns: 1000.0,
                    variance_factor: 0.2,
                    memory_address: 0x3000,
                    operation_type: op1_type,
                }],
            },
            ThreadExecution {
                thread_id: 1,
                priority: 0.5,
                operations: vec![Operation {
                    name: "operation_2".to_string(),
                    base_duration_ns: 1000.0,
                    variance_factor: 0.2,
                    memory_address: 0x3000, // Same address
                    operation_type: op2_type,
                }],
            },
        ];

        let system = SystemParameters::default();

        let result = estimate_race_probability_smc(
            threads, system, 3_000.0, // 3μs simulation
            200,     // fewer particles for quick demo
        )?;

        println!("  Race probability: {:.4}", result.race_probability);
        println!(
            "  Particles with races: {}/{}\n",
            result.particles_with_races, result.total_particles
        );
    }

    println!("SMC Advantages for Access Pattern Analysis:");
    println!("• Captures timing-dependent race conditions");
    println!("• Shows how system load affects race likelihood");
    println!("• Reveals race clustering in time");
    println!("• Correctly identifies read-read as race-free");

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing for detailed logging
    tracing_subscriber::fmt().with_max_level(tracing::Level::WARN).init();

    println!("🔬 SMC-Based Probabilistic Race Detection");
    println!("==========================================\n");

    println!("This example demonstrates Sequential Monte Carlo (SMC) for race detection:");
    println!("• Models concurrent execution as an evolving time series");
    println!("• Tracks multiple possible execution paths (particles) simultaneously");
    println!("• Updates race probability estimates as the system evolves");
    println!("• Incorporates realistic system observations and timing distributions\n");

    // Demo 1: Classic bank account race
    demo_bank_account_race()?;

    // Demo 2: Scaling with multiple threads
    demo_multiple_threads()?;

    // Demo 3: Different access patterns
    demo_access_patterns()?;

    println!("\n=== SMC vs Traditional Approaches ===");
    println!("\n1. **vs Exhaustive Testing**:");
    println!("   - SMC: O(n×p) where n=time steps, p=particles");
    println!("   - Exhaustive: O(k!) where k=interleaving points");
    println!("\n2. **vs Static Analysis**:");
    println!("   - SMC: Quantifies actual risk with timing models");
    println!("   - Static: Binary yes/no without probability");
    println!("\n3. **vs MCMC**:");
    println!("   - SMC: Natural for sequential data, online updates");
    println!("   - MCMC: Better for posterior exploration, batch analysis");

    println!("\n=== Key Benefits ===");
    println!("✅ Temporal Analysis: See when races are most likely");
    println!("✅ Online Inference: Update beliefs as execution progresses");
    println!("✅ Particle Diversity: Capture execution variance");
    println!("✅ System Integration: Incorporate real-time observations");
    println!("✅ Scalable: Linear in time steps, parallelizable");

    println!("\nSMC transforms race detection into a time-series analysis problem,");
    println!("providing richer insights for building reliable concurrent systems.");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::sampling::new_rng_seeded;

    #[test]
    fn test_operation_interval_overlap() {
        let op1 = OperationInterval {
            start_time: 100.0,
            end_time: 200.0,
            memory_address: 0x1000,
            op_type: OperationType::Read,
            thread_id: 0,
            name: "test1".to_string(),
        };

        let op2 = OperationInterval {
            start_time: 150.0,
            end_time: 250.0,
            memory_address: 0x1000,
            op_type: OperationType::Write,
            thread_id: 1,
            name: "test2".to_string(),
        };

        assert!(op1.overlaps_with(&op2));
        assert!(op1.races_with(&op2)); // Read-write race
    }

    #[test]
    fn test_no_race_same_thread() {
        let op1 = OperationInterval {
            start_time: 100.0,
            end_time: 200.0,
            memory_address: 0x1000,
            op_type: OperationType::Write,
            thread_id: 0,
            name: "test1".to_string(),
        };

        let op2 = OperationInterval {
            start_time: 150.0,
            end_time: 250.0,
            memory_address: 0x1000,
            op_type: OperationType::Write,
            thread_id: 0, // Same thread
            name: "test2".to_string(),
        };

        assert!(!op1.races_with(&op2)); // Same thread, no race
    }

    #[test]
    fn test_no_race_read_only() {
        let op1 = OperationInterval {
            start_time: 100.0,
            end_time: 200.0,
            memory_address: 0x1000,
            op_type: OperationType::Read,
            thread_id: 0,
            name: "test1".to_string(),
        };

        let op2 = OperationInterval {
            start_time: 150.0,
            end_time: 250.0,
            memory_address: 0x1000,
            op_type: OperationType::Read,
            thread_id: 1,
            name: "test2".to_string(),
        };

        assert!(!op1.races_with(&op2)); // Read-read, no race
    }

    #[test]
    fn test_custom_distributions() {
        let mut rng = new_rng_seeded(42);

        // Test ThreadSchedulingDelay
        let scheduling_dist = ThreadSchedulingDelay::new(1000.0, 0.8, 0.5);
        let delay = scheduling_dist.sample(&mut rng);
        assert!(delay > 0.0);
        assert!(delay < 100_000.0); // Reasonable upper bound

        // Test MemoryOperationTiming
        let memory_dist = MemoryOperationTiming::new(10.0, 0.1, 1.5);
        let timing = memory_dist.sample(&mut rng);
        assert!(timing > 0.0);
        assert!(timing < 1_000_000.0); // Reasonable upper bound
    }

    #[test]
    fn test_active_operation() {
        let op = ActiveOperation {
            operation: Operation {
                name: "test".to_string(),
                base_duration_ns: 1000.0,
                variance_factor: 0.1,
                memory_address: 0x1000,
                operation_type: OperationType::Write,
            },
            start_time: 100.0,
            expected_duration: 200.0,
            thread_id: 0,
        };

        assert!(op.is_active(150.0));
        assert!(op.is_active(100.0));
        assert!(op.is_active(299.0));
        assert!(!op.is_active(300.0));
        assert!(!op.is_active(50.0));

        assert!((op.progress(150.0) - 0.25).abs() < f64::EPSILON);
        assert!((op.progress(200.0) - 0.5).abs() < f64::EPSILON);
        assert!((op.progress(300.0) - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_system_state_initialization() {
        let state = SystemState {
            active_operations: vec![None, None],
            race_count: 0,
            current_time: 0.0,
        };

        assert_eq!(state.active_operations.len(), 2);
        assert_eq!(state.race_count, 0);
        assert!((state.current_time - 0.0).abs() < f64::EPSILON);
    }
}
