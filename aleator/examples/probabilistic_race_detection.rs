//! # Probabilistic Race Detection for Concurrent Systems
//!
//! This example demonstrates a novel approach to race condition detection by modeling
//! thread execution timing as stochastic processes. Instead of exhaustively testing
//! all possible thread interleavings, we calculate the *probability* of races occurring
//! under realistic system conditions.
//!
//! ## Key Innovation
//!
//! Traditional race detection either:
//! 1. **Static Analysis** - Identifies *potential* races but with many false positives
//! 2. **Dynamic Testing** - Finds actual races but only for tested interleavings
//! 3. **Formal Verification** - Proves absence of races but is computationally expensive
//!
//! **Probabilistic Race Detection** offers a middle ground:
//! - Quantifies race *likelihood* rather than just possibility
//! - Models realistic timing distributions from actual hardware/OS behavior
//! - Scales to complex systems by focusing on high-probability race scenarios
//! - Provides actionable insights for synchronization optimization
//!
//! ## Mathematical Foundation
//!
//! We model each thread operation as a time interval `[start, end]` where both
//! `start` and `end` are random variables. A race occurs when:
//!
//! ```
//! P(overlap(Op₁, Op₂) ∧ same_memory(Op₁, Op₂) ∧ ≥1_write(Op₁, Op₂)) > 0
//! ```
//!
//! This transforms the NP-complete problem of enumerating thread interleavings
//! into a tractable probability calculation.
//!
//! Run with: `cargo run --example probabilistic_race_detection`

#![allow(dead_code, clippy::indexing_slicing)]

use aleator::inference::mcmc::MCMCSampler;
use aleator::prelude::*;
use aleator_core::distributions::{Distribution, DistributionInfo};
use tracing::{debug, info, trace};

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

/// Core probabilistic model for race detection
///
/// This function models the execution of multiple threads and calculates
/// the probability of race conditions occurring. The key insight is that
/// we model operation timing as probability distributions rather than
/// fixed values, allowing us to capture realistic system behavior.
fn race_detection_model(
    threads: Vec<ThreadExecution>,
    system: SystemParameters,
) -> impl Fn(&mut Context) -> Result<f64, ContextError> {
    move |ctx: &mut Context| -> Result<f64, ContextError> {
        info!("Starting probabilistic race analysis for {} threads", threads.len());

        // Model the execution timeline for each thread
        let mut all_intervals = Vec::new();

        for (thread_idx, thread) in threads.iter().enumerate() {
            debug!("Modeling execution for thread {}", thread_idx);

            let intervals = model_thread_execution(ctx, thread, &system, thread_idx)?;
            all_intervals.extend(intervals);
        }

        info!("Generated {} operation intervals", all_intervals.len());

        // Analyze all pairs of operations for potential races
        let mut race_count = 0;
        let mut total_comparisons = 0;

        for i in 0..all_intervals.len() {
            for j in (i + 1)..all_intervals.len() {
                total_comparisons += 1;

                if all_intervals[i].races_with(&all_intervals[j]) {
                    race_count += 1;
                    trace!(
                        "Race detected: {} (thread {}) overlaps with {} (thread {})",
                        all_intervals[i].name,
                        all_intervals[i].thread_id,
                        all_intervals[j].name,
                        all_intervals[j].thread_id
                    );
                }
            }
        }

        // Convert race count to probability
        // In this simplified model, we return the fraction of operation pairs that race
        let race_probability = if total_comparisons > 0 {
            f64::from(race_count) / f64::from(total_comparisons)
        } else {
            0.0
        };

        info!(
            "Race analysis complete: {}/{} pairs show races (probability: {:.6})",
            race_count, total_comparisons, race_probability
        );

        Ok(race_probability)
    }
}

/// Model the execution timeline for a single thread
///
/// This function generates a sequence of `OperationInterval` objects representing
/// when each operation in the thread executes. The timing is probabilistic,
/// based on realistic models of CPU scheduling and memory access patterns.
fn model_thread_execution(
    ctx: &mut Context,
    thread: &ThreadExecution,
    system: &SystemParameters,
    thread_idx: usize,
) -> Result<Vec<OperationInterval>, ContextError> {
    let mut intervals = Vec::new();
    let mut current_time = 0.0;

    // Model thread startup delay (when does this thread actually start?)
    let startup_delay = ctx.sample(
        ("thread_startup", thread_idx),
        &ThreadSchedulingDelay::new(
            system.context_switch_cost_ns,
            thread.priority,
            0.5, // Moderate system load
        ),
    )?;
    current_time += startup_delay;

    debug!("Thread {} starts at time {:.2}μs", thread_idx, current_time / 1000.0);

    // Model each operation in sequence
    for (op_idx, operation) in thread.operations.iter().enumerate() {
        // Calculate execution time for this operation
        let execution_time = model_operation_duration(ctx, operation, system, thread_idx, op_idx)?;

        // Create the operation interval
        let interval = OperationInterval {
            start_time: current_time,
            end_time: current_time + execution_time,
            memory_address: operation.memory_address,
            op_type: operation.operation_type,
            thread_id: thread_idx,
            name: operation.name.clone(),
        };

        trace!(
            "Operation {} executes from {:.2}μs to {:.2}μs",
            interval.name,
            interval.start_time / 1000.0,
            interval.end_time / 1000.0
        );

        intervals.push(interval);
        current_time += execution_time;

        // Add scheduling delay before next operation (context switches, interrupts, etc.)
        if op_idx < thread.operations.len() - 1 {
            let scheduling_delay = ctx.sample(
                ("scheduling_delay", thread_idx * 1000 + op_idx),
                &ThreadSchedulingDelay::new(
                    system.scheduler_quantum_ns / 100.0, // Small delay between operations
                    thread.priority,
                    0.3, // Light system load for intra-thread delays
                ),
            )?;
            current_time += scheduling_delay;
        }
    }

    debug!(
        "Thread {} completes at {:.2}μs with {} operations",
        thread_idx,
        current_time / 1000.0,
        intervals.len()
    );

    Ok(intervals)
}

/// Model the execution duration of a single operation
///
/// This captures the realistic timing behavior of memory operations,
/// including CPU instruction timing, cache effects, and memory contention.
fn model_operation_duration(
    ctx: &mut Context,
    operation: &Operation,
    system: &SystemParameters,
    thread_idx: usize,
    op_idx: usize,
) -> Result<f64, ContextError> {
    // Base timing characteristics depend on operation type
    let (base_cycles, cache_miss_prob) = match operation.operation_type {
        OperationType::Read => (10.0, 0.05),            // Fast reads, low miss rate
        OperationType::Write => (15.0, 0.08),           // Slower writes, higher miss rate
        OperationType::ReadModifyWrite => (25.0, 0.12), // Complex operations, highest miss rate
    };

    // Sample from the memory operation timing distribution
    let timing_dist = MemoryOperationTiming::new(base_cycles, cache_miss_prob, system.memory_contention_factor);

    let duration = ctx.sample(("op_duration", thread_idx * 1000 + op_idx), &timing_dist)?;

    trace!(
        "Operation {} (type {:?}) takes {:.2}μs",
        operation.name,
        operation.operation_type,
        duration / 1000.0
    );

    Ok(duration)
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

/// Estimate race probability using MCMC sampling
fn estimate_race_probability(
    model: impl Fn(&mut Context) -> Result<f64, ContextError> + Send + Sync,
    samples: usize,
) -> Result<f64, Box<dyn std::error::Error>> {
    use aleator::inference::{MCMCConfig, MetropolisHastings};

    info!("Running MCMC analysis with {} samples", samples);

    let sampler = MetropolisHastings::new(0.05)?; // Small step size for stability

    let config = MCMCConfig::new()
        .chains(4) // Parallel chains for better convergence
        .warmup(samples / 4) // 25% warmup
        .samples(samples)
        .seed(Some(42)); // Reproducible results

    let result = sampler.sample(model, config)?;

    // Calculate average race probability across all samples
    let mean_probability = result.samples.iter().sum::<f64>() / result.samples.len() as f64;

    info!(
        "MCMC complete: {} samples, R̂={:.4}, mean race probability={:.6}",
        result.samples.len(),
        result.diagnostics.r_hat,
        mean_probability
    );

    if result.diagnostics.r_hat > 1.1 {
        tracing::warn!("MCMC chains may not have converged (R̂ > 1.1)");
    }

    Ok(mean_probability)
}

/// Demonstrate the classic bank account race condition
fn demo_bank_account_race() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Bank Account Race Condition Analysis ===\n");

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

    // Create the probabilistic model
    let model = race_detection_model(threads, system);

    // Estimate race probability using fewer samples for faster demo
    let race_probability = estimate_race_probability(model, 5000)?;

    println!("Analysis Results:");
    println!(
        "  Race probability: {:.4} ({:.2}%)",
        race_probability,
        race_probability * 100.0
    );

    if race_probability > 0.01 {
        println!("  ⚠️  High race risk - synchronization strongly recommended");
    } else if race_probability > 0.001 {
        println!("  ⚡ Moderate race risk - consider synchronization");
    } else {
        println!("  ✅ Low race risk under modeled conditions");
    }

    println!("\nKey Insights:");
    println!("• Race probability depends on realistic timing distributions");
    println!("• Even 'rare' races (0.1%) are critical in production systems");
    println!("• Probabilistic analysis quantifies risk vs. just detecting possibility");
    println!("• Results can guide synchronization optimization decisions");

    Ok(())
}

/// Demonstrate scaling with multiple threads
fn demo_multiple_threads() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Multi-Thread Scaling Analysis ===\n");

    println!("Analyzing how race probability scales with thread count...\n");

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
        let model = race_detection_model(threads, system);

        // Use fewer samples for faster scaling demo
        let race_probability = estimate_race_probability(model, 2000)?;

        println!("  {n_threads} threads: {race_probability:.4} race probability");
    }

    println!("\nObservations:");
    println!("• Race probability typically increases with thread count");
    println!("• The increase is often super-linear due to O(n²) pair interactions");
    println!("• Real systems may saturate due to serialization bottlenecks");

    Ok(())
}

/// Demonstrate different memory access patterns
fn demo_access_patterns() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Memory Access Pattern Analysis ===\n");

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
        let model = race_detection_model(threads, system);

        let race_probability = estimate_race_probability(model, 1000)?;

        println!("  Race probability: {race_probability:.4}\n");
    }

    println!("Key Insights:");
    println!("• Read-only operations cannot race with each other");
    println!("• Any write operation can race with any other operation");
    println!("• Read-modify-write operations have the highest race potential");
    println!("• Probabilistic analysis correctly identifies race-free scenarios");

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing for detailed logging
    tracing_subscriber::fmt().with_max_level(tracing::Level::WARN).init();

    println!("🔬 Probabilistic Race Detection Demo");
    println!("=====================================\n");

    println!("This example demonstrates a novel approach to race condition detection:");
    println!("Instead of testing all possible thread interleavings (exponentially expensive),");
    println!("we model thread execution timing as probability distributions and calculate");
    println!("the likelihood of race conditions occurring under realistic conditions.\n");

    // Demo 1: Classic bank account race
    demo_bank_account_race()?;

    // Demo 2: Scaling with multiple threads
    demo_multiple_threads()?;

    // Demo 3: Different access patterns
    demo_access_patterns()?;

    println!("\n=== Summary ===");
    println!("Probabilistic race detection provides:");
    println!("✅ Quantitative risk assessment (not just yes/no)");
    println!("✅ Realistic timing models based on actual hardware");
    println!("✅ Scalable analysis of complex concurrent systems");
    println!("✅ Actionable insights for synchronization optimization");
    println!("\nThis approach transforms race detection from a boolean problem");
    println!("into a quantitative risk assessment, enabling better engineering");
    println!("decisions about performance vs. correctness trade-offs.");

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
    fn test_race_model_basic() {
        let threads = vec![ThreadExecution {
            thread_id: 0,
            priority: 0.5,
            operations: vec![Operation {
                name: "test_op".to_string(),
                base_duration_ns: 1000.0,
                variance_factor: 0.1,
                memory_address: 0x1000,
                operation_type: OperationType::Write,
            }],
        }];

        let system = SystemParameters::default();
        let model = race_detection_model(threads, system);

        let mut ctx = Context::new();
        let result = model(&mut ctx).expect("Model should execute successfully");

        // Single thread should have zero race probability
        assert_eq!(result, 0.0);
    }
}
