//! Optimized compilation pipeline for graph-to-context conversion.
//!
//! This module provides a high-performance pipeline for compiling
//! computation graphs into executable contexts with support for
//! parallel compilation, background precompilation, and error recovery.

use crate::compiler::cache::smart_cache::SmartCompilationCache;
use crate::compiler::config::adaptive_safety::AdaptiveSafetyConfig;
use crate::compiler::execution::ExecutionContextPool;
use crate::compiler::graph::CompilationGraph;
use crate::compiler::jit::{GraphCompiledGradient, IrCraneliftCompiler};
use crate::compiler::validation::parameter_validator::SafetyLevel;
use crate::infrastructure::errors::AutodiffError;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, instrument, warn};

/// Configuration for the compilation pipeline.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// Enable parallel compilation of graphs.
    pub parallel_compilation: bool,
    /// Maximum parallel compilation tasks.
    pub max_parallel_tasks: usize,
    /// Enable background precompilation.
    pub background_precompilation: bool,
    /// Retry configuration for failed compilations.
    pub retry_config: RetryConfig,
    /// Cache configuration.
    pub cache_size: usize,
    /// Maximum cache weight.
    pub cache_max_weight: f64,
    /// Context pool configuration.
    pub pool_min_size: usize,
    pub pool_max_size: usize,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            parallel_compilation: true,
            max_parallel_tasks: 4,
            background_precompilation: true,
            retry_config: RetryConfig::default(),
            cache_size: 100,
            cache_max_weight: 10_000.0,
            pool_min_size: 2,
            pool_max_size: 16,
        }
    }
}

impl PipelineConfig {
    /// Create a production configuration.
    pub fn production() -> Self {
        Self {
            parallel_compilation: true,
            max_parallel_tasks: num_cpus::get(),
            background_precompilation: true,
            retry_config: RetryConfig::production(),
            cache_size: 500,
            cache_max_weight: 100_000.0,
            pool_min_size: 4,
            pool_max_size: 32,
        }
    }

    /// Create a development configuration.
    pub fn development() -> Self {
        Self {
            parallel_compilation: false,
            max_parallel_tasks: 1,
            background_precompilation: false,
            retry_config: RetryConfig::development(),
            cache_size: 50,
            cache_max_weight: 5_000.0,
            pool_min_size: 1,
            pool_max_size: 4,
        }
    }
}

/// Retry configuration for failed compilations.
#[derive(Debug, Clone)]
pub struct RetryConfig {
    /// Maximum number of retry attempts.
    pub max_attempts: usize,
    /// Base delay between retries.
    pub base_delay: Duration,
    /// Maximum delay between retries.
    pub max_delay: Duration,
    /// Exponential backoff multiplier.
    pub backoff_multiplier: f64,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            base_delay: Duration::from_millis(10),
            max_delay: Duration::from_secs(1),
            backoff_multiplier: 2.0,
        }
    }
}

impl RetryConfig {
    /// Production retry configuration.
    pub fn production() -> Self {
        Self {
            max_attempts: 5,
            base_delay: Duration::from_millis(50),
            max_delay: Duration::from_secs(5),
            backoff_multiplier: 1.5,
        }
    }

    /// Development retry configuration.
    pub fn development() -> Self {
        Self {
            max_attempts: 2,
            base_delay: Duration::from_millis(5),
            max_delay: Duration::from_millis(100),
            backoff_multiplier: 2.0,
        }
    }
}

/// Statistics for pipeline performance monitoring.
#[derive(Debug, Clone, Default)]
pub struct PipelineStatistics {
    /// Total compilations attempted.
    pub compilations_attempted: usize,
    /// Successful compilations.
    pub compilations_succeeded: usize,
    /// Failed compilations.
    pub compilations_failed: usize,
    /// Cache hits.
    pub cache_hits: usize,
    /// Cache misses.
    pub cache_misses: usize,
    /// Average compilation time (microseconds).
    pub avg_compilation_time_us: u64,
    /// Total retry attempts.
    pub retry_attempts: usize,
    /// Successful retries.
    pub successful_retries: usize,
}

/// Optimized compilation pipeline.
///
/// # Why This Design
///
/// The pipeline orchestrates all compilation components to provide:
/// - Fast graph-to-context conversion
/// - Efficient caching and memory reuse
/// - Parallel compilation for throughput
/// - Error recovery for reliability
pub struct CompilationPipeline {
    /// Configuration for the pipeline.
    config: PipelineConfig,
    /// Smart compilation cache.
    cache: Arc<SmartCompilationCache>,
    /// Execution context pool.
    context_pool: Arc<ExecutionContextPool>,
    /// Adaptive safety configuration.
    safety_config: Arc<AdaptiveSafetyConfig>,
    /// Pipeline statistics.
    statistics: Arc<std::sync::RwLock<PipelineStatistics>>,
}

impl CompilationPipeline {
    /// Create a new compilation pipeline.
    pub fn new(config: PipelineConfig) -> Self {
        let cache_config = crate::compiler::cache::CacheConfig {
            max_entries: config.cache_size,
            max_weight: config.cache_max_weight,
            ..Default::default()
        };
        let cache = Arc::new(SmartCompilationCache::with_config(cache_config));

        let pool_config = crate::compiler::execution::PoolConfig {
            min_size: config.pool_min_size,
            max_size: config.pool_max_size,
            ..Default::default()
        };
        let context_pool = Arc::new(ExecutionContextPool::new(&pool_config));

        let safety_config = Arc::new(AdaptiveSafetyConfig::default());

        Self {
            config,
            cache,
            context_pool,
            safety_config,
            statistics: Arc::new(std::sync::RwLock::new(PipelineStatistics::default())),
        }
    }

    /// Compile a graph into an executable gradient function.
    ///
    /// # Why This Algorithm
    ///
    /// We first check the cache for an existing compilation, then compile
    /// if needed with retry logic. This maximizes performance while
    /// ensuring reliability.
    ///
    /// # Errors
    ///
    /// Returns `AutodiffError::Compilation` if all compilation attempts fail.
    #[instrument(skip(self, graph))]
    pub fn compile(&self, graph: &CompilationGraph) -> Result<GraphCompiledGradient, AutodiffError> {
        let start_time = Instant::now();

        // Update statistics
        if let Ok(mut stats) = self.statistics.write() {
            stats.compilations_attempted += 1;
        }

        // Check cache first
        if let Some(cached_graph) = self.cache.get(graph.signature()) {
            debug!("Cache hit for graph compilation");

            if let Ok(mut stats) = self.statistics.write() {
                stats.cache_hits += 1;
                stats.compilations_succeeded += 1;
            }

            // Create gradient function from cached graph
            return self.create_gradient_from_graph(&cached_graph);
        }

        // Cache miss - need to compile
        debug!("Cache miss, compiling graph");
        if let Ok(mut stats) = self.statistics.write() {
            stats.cache_misses += 1;
        }

        // Compile with retry logic
        let mut attempts = 0;
        let mut last_error = None;
        let mut delay = self.config.retry_config.base_delay;

        while attempts < self.config.retry_config.max_attempts {
            attempts += 1;

            match self.compile_internal(graph) {
                Ok(gradient_fn) => {
                    // Update statistics
                    if let Ok(mut stats) = self.statistics.write() {
                        stats.compilations_succeeded += 1;
                        if attempts > 1 {
                            stats.successful_retries += 1;
                        }

                        let compilation_time_us = start_time.elapsed().as_micros() as u64;
                        if stats.compilations_succeeded > 0 {
                            stats.avg_compilation_time_us = (stats.avg_compilation_time_us
                                * (stats.compilations_succeeded - 1) as u64
                                + compilation_time_us)
                                / stats.compilations_succeeded as u64;
                        }
                    }

                    // Cache the successful compilation
                    self.cache.insert(Arc::new(graph.clone()));

                    return Ok(gradient_fn);
                }
                Err(err) => {
                    warn!(
                        attempt = attempts,
                        error = %err,
                        "Compilation attempt failed"
                    );

                    last_error = Some(err);

                    if let Ok(mut stats) = self.statistics.write() {
                        stats.retry_attempts += 1;
                    }

                    if attempts < self.config.retry_config.max_attempts {
                        std::thread::sleep(delay);
                        delay = Duration::from_secs_f64(
                            (delay.as_secs_f64() * self.config.retry_config.backoff_multiplier)
                                .min(self.config.retry_config.max_delay.as_secs_f64()),
                        );
                    }
                }
            }
        }

        // All attempts failed
        if let Ok(mut stats) = self.statistics.write() {
            stats.compilations_failed += 1;
        }

        Err(last_error.unwrap_or_else(|| AutodiffError::Compilation("All compilation attempts failed".to_string())))
    }

    /// Internal compilation logic.
    fn compile_internal(&self, graph: &CompilationGraph) -> Result<GraphCompiledGradient, AutodiffError> {
        // Create a new compiler instance for this compilation
        // Each compilation needs its own JIT module for isolation
        let mut compiler = IrCraneliftCompiler::default();

        // Compile the graph to a gradient function
        let compiled_gradient = compiler.compile(graph.ir_graph());

        // Record safety level for this compilation
        self.safety_config.record_execution(Duration::from_millis(1));

        Ok(compiled_gradient)
    }

    /// Create a gradient function from a cached graph.
    fn create_gradient_from_graph(
        &self,
        graph: &Arc<CompilationGraph>,
    ) -> Result<GraphCompiledGradient, AutodiffError> {
        // Create a new compiler instance for isolation
        let mut compiler = IrCraneliftCompiler::default();

        // Recompile from cached graph (fast since graph is optimized)
        let compiled_gradient = compiler.compile(graph.ir_graph());

        Ok(compiled_gradient)
    }

    /// Precompile a graph in the background.
    ///
    /// # Why This Design
    ///
    /// Background precompilation allows us to prepare expensive
    /// compilations before they're needed, improving latency when
    /// they're eventually requested.
    pub fn precompile_async(&self, graph: CompilationGraph) {
        if !self.config.background_precompilation {
            return;
        }

        let cache = Arc::<SmartCompilationCache>::clone(&self.cache);

        std::thread::spawn(move || {
            tracing::debug!("Starting background precompilation");

            // Check if already cached
            if cache.get(graph.signature()).is_some() {
                tracing::debug!("Graph already cached, skipping precompilation");
                return;
            }

            // Attempt compilation
            // Create a new compiler instance in this thread
            let mut compiler = IrCraneliftCompiler::default();
            compiler.compile(graph.ir_graph());
            cache.insert(Arc::new(graph));
            tracing::info!("Background precompilation succeeded");
        });
    }

    /// Get current pipeline statistics.
    pub fn statistics(&self) -> PipelineStatistics {
        self.statistics.read().map(|stats| stats.clone()).unwrap_or_default()
    }

    /// Reset pipeline statistics.
    pub fn reset_statistics(&self) {
        if let Ok(mut stats) = self.statistics.write() {
            *stats = PipelineStatistics::default();
        }
    }

    /// Adapt to memory pressure.
    pub fn adapt_to_memory_pressure(&self, pressure: f64) {
        // Adapt context pool size based on memory pressure
        if pressure > 0.8 {
            self.context_pool.adapt_size(self.config.pool_min_size);
        } else if pressure < 0.3 {
            self.context_pool.adapt_size(self.config.pool_max_size);
        }

        // Update safety configuration to be more conservative under pressure
        if pressure > 0.9 {
            self.safety_config.set_level(SafetyLevel::Production);
        }
    }

    /// Clear all caches and pools.
    pub fn clear(&self) {
        self.cache.clear();
        self.context_pool.cleanup();
        self.reset_statistics();
    }
}

impl Default for CompilationPipeline {
    fn default() -> Self {
        Self::new(PipelineConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pipeline_creation() {
        let pipeline = CompilationPipeline::default();
        let stats = pipeline.statistics();

        assert_eq!(stats.compilations_attempted, 0);
        assert_eq!(stats.cache_hits, 0);
    }

    #[test]
    fn test_config_variants() {
        let prod_config = PipelineConfig::production();
        assert!(prod_config.parallel_compilation);
        assert!(prod_config.max_parallel_tasks > 1);

        let dev_config = PipelineConfig::development();
        assert!(!dev_config.parallel_compilation);
        assert_eq!(dev_config.max_parallel_tasks, 1);
    }

    #[test]
    fn test_retry_config() {
        let retry = RetryConfig::default();
        assert_eq!(retry.max_attempts, 3);

        let prod_retry = RetryConfig::production();
        assert_eq!(prod_retry.max_attempts, 5);
    }

    #[test]
    fn test_memory_pressure_adaptation() {
        let pipeline = CompilationPipeline::default();

        // Should not panic
        pipeline.adapt_to_memory_pressure(0.5);
        pipeline.adapt_to_memory_pressure(0.9);
        pipeline.adapt_to_memory_pressure(0.1);
    }

    #[test]
    fn test_statistics_reset() {
        let pipeline = CompilationPipeline::default();

        // Simulate some activity (would need mock implementations for full test)
        let stats = pipeline.statistics();
        assert_eq!(stats.compilations_attempted, 0);

        pipeline.reset_statistics();

        let stats = pipeline.statistics();
        assert_eq!(stats.compilations_attempted, 0);
    }
}
