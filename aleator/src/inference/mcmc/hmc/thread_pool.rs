//! Thread pool implementation for parallel HMC chain execution
//!
//! This module provides a custom thread pool optimized for HMC workloads using
//! `std::thread` directly. The design prioritizes:
//!
//! - Pre-allocated threads to avoid spawn overhead
//! - Thread-local memory pools for zero-allocation sampling
//! - CPU affinity for optimal cache utilization
//! - Lock-free work distribution
//!
//! # Architecture
//!
//! Unlike general-purpose thread pools, this is optimized for the specific
//! pattern of HMC: long-running chains with minimal inter-thread communication.

use super::affinity::{self, PerformanceConfig, ThreadPlacement};
use super::chain_runner::run_chain_with_state;
use super::memory_pool::{MemoryPool, TransformWorkspace};
use crate::inference::{InferenceError, Program};
use aleator_core::backend::burn::BurnBackend;
use aleator_core::backend::float_type::AleatorFloat;
use burn::tensor::backend::AutodiffBackend;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread;
use tracing;

/// Thread-local state for HMC sampling
///
/// # Design Rationale
///
/// Each thread maintains its own state to avoid synchronization:
/// - Memory pool for allocations
/// - Pre-allocated buffers for gradients/momentum
/// - Transform workspace
/// - Thread ID for debugging
pub struct HMCThreadState {
    /// Thread-local memory pool for zero-allocation gradient computation
    pub memory_pool: MemoryPool,
    /// Pre-allocated gradient storage (aligned for SIMD)
    pub gradient_buffer: Vec<f64>,
    /// Pre-allocated momentum storage (aligned for SIMD)
    pub momentum_buffer: Vec<f64>,
    /// Pre-allocated position storage (aligned for SIMD)
    pub position_buffer: Vec<f64>,
    /// Workspace for transform operations
    pub transform_workspace: TransformWorkspace,
    /// Thread ID for debugging and affinity
    pub thread_id: usize,
}

impl HMCThreadState {
    /// Create new thread state with pre-allocated buffers
    ///
    /// # Arguments
    /// * `max_params` - Maximum number of parameters to support
    /// * `thread_id` - Thread identifier
    pub fn new(max_params: usize, thread_id: usize) -> Self {
        // Pre-allocate all buffers with proper alignment
        // Using Vec::with_capacity ensures proper alignment for f64
        let mut gradient_buffer = Vec::with_capacity(max_params);
        let mut momentum_buffer = Vec::with_capacity(max_params);
        let mut position_buffer = Vec::with_capacity(max_params);

        // Initialize to zero
        gradient_buffer.resize(max_params, 0.0);
        momentum_buffer.resize(max_params, 0.0);
        position_buffer.resize(max_params, 0.0);

        Self {
            memory_pool: MemoryPool::new(thread_id),
            gradient_buffer,
            momentum_buffer,
            position_buffer,
            transform_workspace: TransformWorkspace::new(max_params),
            thread_id,
        }
    }

    /// Reset state for next chain
    #[inline]
    pub fn reset(&mut self) {
        self.memory_pool.reset();
        self.transform_workspace.reset();
        // Buffers don't need reset - they'll be overwritten
    }
}

/// Configuration for a single chain
#[derive(Clone, Debug)]
pub struct ChainConfig {
    pub warmup: usize,
    pub samples: usize,
    pub seed: Option<u64>,
    pub step_size: f64,
    pub num_steps: usize,
}

/// Result from a single chain
#[derive(Debug)]
pub struct ChainResult {
    pub chain_id: usize,
    pub samples: Vec<Vec<f64>>,
    pub accept_rate: f64,
    pub divergences: usize,
}

/// Work item for a thread
pub enum WorkItem<P, B: burn::prelude::Backend> {
    RunChain {
        chain_id: usize,
        program: Arc<P>,
        backend: Arc<BurnBackend<B>>,
        config: ChainConfig,
        result_sender: Sender<Result<ChainResult, InferenceError>>,
    },
    Shutdown,
}

/// Thread pool optimized for HMC workloads
///
/// # Design Rationale
///
/// HMC chains are compute-intensive with predictable patterns:
/// - Long-running (seconds to minutes per chain)
/// - No inter-chain communication needed
/// - Memory access patterns favor thread-local storage
///
/// This justifies a custom thread pool over general solutions like Rayon.
pub struct HMCThreadPool<P, B: burn::prelude::Backend> {
    /// Worker thread handles
    workers: Vec<thread::JoinHandle<()>>,
    /// Channel for sending work to threads
    work_sender: Sender<WorkItem<P, B>>,
    /// Number of threads in the pool
    num_threads: usize,
    /// Maximum parameters for buffer allocation
    max_params: usize,
    /// Flag to check if pool is active
    active: Arc<AtomicBool>,
}

impl<P, B> HMCThreadPool<P, B>
where
    P: Program<BurnBackend<B>> + Send + Sync + 'static,
    B: AutodiffBackend + Send + Sync + 'static,
    B::FloatElem: AleatorFloat + Send,
{
    /// Create a new thread pool with default performance configuration
    ///
    /// # Arguments
    /// * `num_threads` - Number of worker threads
    /// * `max_params` - Maximum number of parameters
    pub fn new(num_threads: usize, max_params: usize) -> Self {
        let perf_config = PerformanceConfig::auto_detect();
        Self::with_config(num_threads, max_params, perf_config)
    }

    /// Create a new thread pool with specific performance configuration
    ///
    /// # Arguments
    /// * `num_threads` - Number of worker threads
    /// * `max_params` - Maximum number of parameters
    /// * `perf_config` - Performance configuration
    pub fn with_config(num_threads: usize, max_params: usize, perf_config: PerformanceConfig) -> Self {
        let (work_sender, work_receiver) = channel();
        let work_receiver = Arc::new(Mutex::new(work_receiver));
        let active = Arc::new(AtomicBool::new(true));

        // Set thread count for affinity calculation
        affinity::set_thread_count(num_threads);

        let workers = (0..num_threads)
            .map(|thread_id| {
                let work_receiver = Arc::clone(&work_receiver);
                let active = Arc::clone(&active);
                let affinity_strategy = perf_config.affinity;
                let numa_policy = perf_config.numa_policy;

                thread::Builder::new()
                    .name(format!("hmc-worker-{thread_id}"))
                    .spawn(move || {
                        // Set CPU affinity for this thread
                        let core_id = affinity::set_thread_affinity(thread_id, affinity_strategy);

                        // Set NUMA policy
                        affinity::set_numa_policy(numa_policy);

                        // Log thread placement for debugging
                        let _placement = ThreadPlacement::current(thread_id);
                        tracing::debug!("HMC worker {} started on core {:?}", thread_id, core_id);

                        // Initialize thread-local state
                        let mut state = HMCThreadState::new(max_params, thread_id);

                        // Main work loop
                        while active.load(Ordering::Relaxed) {
                            // Get next work item
                            let work_item = {
                                let receiver = work_receiver.lock().unwrap();
                                receiver.recv()
                            };

                            match work_item {
                                Ok(WorkItem::RunChain {
                                    chain_id,
                                    program,
                                    backend,
                                    config,
                                    result_sender,
                                }) => {
                                    // Reset state for new chain
                                    state.reset();

                                    // Run the chain
                                    let result =
                                        run_chain_with_state(&mut state, chain_id, &*program, &*backend, &config);

                                    // Send result back
                                    let _ = result_sender.send(result);
                                }
                                Ok(WorkItem::Shutdown) | Err(_) => {
                                    // Exit thread
                                    break;
                                }
                            }
                        }

                        tracing::debug!("HMC worker {} shutting down", thread_id);
                    })
                    .expect("Failed to spawn worker thread")
            })
            .collect();

        Self {
            workers,
            work_sender,
            num_threads,
            max_params,
            active,
        }
    }

    /// Run multiple chains in parallel
    ///
    /// # Arguments
    /// * `program` - The probabilistic program
    /// * `backend` - The autodiff backend
    /// * `configs` - Configuration for each chain
    ///
    /// # Returns
    /// Results from all chains, sorted by chain ID
    pub fn run_chains(
        &self,
        program: Arc<P>,
        backend: Arc<BurnBackend<B>>,
        configs: Vec<ChainConfig>,
    ) -> Result<Vec<ChainResult>, InferenceError> {
        let num_chains = configs.len();
        let (result_sender, result_receiver) = channel();

        // Submit all chains
        for (chain_id, config) in configs.into_iter().enumerate() {
            self.work_sender
                .send(WorkItem::RunChain {
                    chain_id,
                    program: Arc::clone(&program),
                    backend: Arc::clone(&backend),
                    config,
                    result_sender: result_sender.clone(),
                })
                .map_err(|_| InferenceError::Algorithm("Failed to submit work".to_string()))?;
        }

        // Collect results
        let mut results = Vec::with_capacity(num_chains);
        for _ in 0..num_chains {
            let result = result_receiver
                .recv()
                .map_err(|_| InferenceError::Algorithm("Failed to receive result".to_string()))??;
            results.push(result);
        }

        // Sort by chain_id to maintain order
        results.sort_by_key(|r| r.chain_id);
        Ok(results)
    }

    /// Shutdown the thread pool gracefully
    pub fn shutdown(mut self) {
        // Mark as inactive
        self.active.store(false, Ordering::Relaxed);

        // Send shutdown signal to all workers
        for _ in 0..self.num_threads {
            let _ = self.work_sender.send(WorkItem::Shutdown);
        }

        // Wait for all threads to finish
        for worker in std::mem::take(&mut self.workers) {
            let _ = worker.join();
        }
    }
}

impl<P, B: burn::prelude::Backend> Drop for HMCThreadPool<P, B> {
    fn drop(&mut self) {
        // Ensure clean shutdown
        self.active.store(false, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thread_state_creation() {
        let state = HMCThreadState::new(100, 0);
        assert_eq!(state.gradient_buffer.len(), 100);
        assert_eq!(state.momentum_buffer.len(), 100);
        assert_eq!(state.position_buffer.len(), 100);
        assert_eq!(state.thread_id, 0);
    }

    #[test]
    fn test_chain_config() {
        let config = ChainConfig {
            warmup: 1000,
            samples: 1000,
            seed: Some(42),
            step_size: 0.1,
            num_steps: 10,
        };

        let cloned = config.clone();
        assert_eq!(cloned.warmup, config.warmup);
        assert_eq!(cloned.seed, config.seed);
    }
}
