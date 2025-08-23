//! Immutable compilation graph for safe caching.
//!
//! This module provides the `CompilationGraph` which represents the result of
//! expensive compilation work in a pure data structure that can be safely
//! cached and shared across threads without risk of memory corruption.

use fxhash::FxHashMap;
use std::time::{Duration, Instant};
use tracing::{instrument, warn};

use crate::infrastructure::ir::Graph;
use crate::infrastructure::signature::ModelSignature;

/// Metadata about optimizations applied during compilation.
///
/// This captures information about what optimizations were performed,
/// allowing the cache to make intelligent decisions about eviction
/// and helping with debugging performance issues.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizationMetadata {
    /// Which optimization passes were applied
    pub passes_applied: Vec<String>,
    /// How many nodes were eliminated by optimization
    pub nodes_eliminated: usize,
    /// How many operations were simplified
    pub operations_simplified: usize,
    /// Estimated speedup from optimizations (multiplicative factor)
    pub estimated_speedup: f64,
    /// Time spent on optimization
    pub optimization_time: Duration,
}

impl Default for OptimizationMetadata {
    fn default() -> Self {
        Self {
            passes_applied: Vec::new(),
            nodes_eliminated: 0,
            operations_simplified: 0,
            estimated_speedup: 1.0,
            optimization_time: Duration::ZERO,
        }
    }
}

impl OptimizationMetadata {
    /// Create new optimization metadata.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that an optimization pass was applied.
    pub fn add_pass(&mut self, pass_name: String) {
        self.passes_applied.push(pass_name);
    }

    /// Record nodes eliminated by optimization.
    pub fn add_nodes_eliminated(&mut self, count: usize) {
        self.nodes_eliminated += count;
    }

    /// Record operations simplified by optimization.
    pub fn add_operations_simplified(&mut self, count: usize) {
        self.operations_simplified += count;
    }

    /// Set the estimated speedup from optimizations.
    pub fn set_estimated_speedup(&mut self, speedup: f64) {
        self.estimated_speedup = speedup;
    }

    /// Set the time spent on optimization.
    pub fn set_optimization_time(&mut self, time: Duration) {
        self.optimization_time = time;
    }

    /// Get the total optimization benefit score (for cache weighting).
    pub fn optimization_benefit(&self) -> f64 {
        // Combine multiple factors into a single benefit score
        let node_reduction = self.nodes_eliminated as f64;
        let operation_reduction = self.operations_simplified as f64;
        let speedup_benefit = self.estimated_speedup - 1.0; // Extra speedup above baseline

        speedup_benefit.mul_add(10.0, node_reduction + operation_reduction)
    }
}

/// Complexity score for cache eviction decisions.
///
/// This represents how expensive a compilation was, helping the cache
/// keep expensive compilations and evict cheap ones first.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
#[allow(clippy::struct_field_names)] // Field names are descriptive
pub struct ComplexityScore {
    /// Base complexity based on graph size
    base_complexity: f64,
    /// Additional complexity from optimizations applied
    optimization_complexity: f64,
    /// Compilation time component
    time_complexity: f64,
}

impl ComplexityScore {
    /// Create a complexity score from graph and optimization metadata.
    pub fn from_compilation(graph: &Graph, metadata: &OptimizationMetadata, compilation_time: Duration) -> Self {
        // Base complexity from graph size
        let node_count = graph.nodes.len() as f64;
        let parameter_count = graph.num_parameters as f64;
        let base_complexity = parameter_count.mul_add(2.0, node_count); // Parameters are more expensive

        // Optimization complexity
        let passes_count = metadata.passes_applied.len() as f64;
        let optimization_complexity = passes_count.mul_add(10.0, metadata.optimization_benefit());

        // Time complexity (in milliseconds)
        let time_complexity = compilation_time.as_secs_f64() * 1000.0;

        Self {
            base_complexity,
            optimization_complexity,
            time_complexity,
        }
    }

    /// Get the total complexity score.
    pub fn total(&self) -> f64 {
        self.base_complexity + self.optimization_complexity + self.time_complexity
    }

    /// Get the base complexity component.
    pub fn base(&self) -> f64 {
        self.base_complexity
    }

    /// Get the optimization complexity component.
    pub fn optimization(&self) -> f64 {
        self.optimization_complexity
    }

    /// Get the time complexity component.
    pub fn time(&self) -> f64 {
        self.time_complexity
    }
}

/// Immutable compilation result containing all expensive compilation work.
///
/// This data structure is designed to be safely cached and shared across
/// threads via `Arc`. It contains all the results of expensive compilation
/// work (optimization passes, IR generation, analysis) but no function
/// pointers or mutable state that could be corrupted.
///
/// # Why This Design
///
/// The previous architecture cached `CompiledFunction` objects that contained
/// JIT function pointers. When these pointers were shared via `Arc`, memory
/// corruption in one context could affect all other contexts using the same
/// cached function.
///
/// This design eliminates the corruption vector by:
/// - **Pure data only**: No function pointers, no mutable state
/// - **Immutable sharing**: Safe to share via `Arc` across threads
/// - **Complete compilation work**: Contains all expensive optimization results
/// - **Fast context creation**: JIT compilation from cached graph is ~10x faster
#[derive(Debug, Clone)]
pub struct CompilationGraph {
    /// Unique signature identifying this model structure
    signature: ModelSignature,

    /// Optimized intermediate representation graph
    ir_graph: Graph,

    /// Metadata about optimizations applied
    optimization_metadata: OptimizationMetadata,

    /// When this graph was compiled
    compilation_time: Instant,

    /// How long compilation took
    compilation_duration: Duration,

    /// Complexity score for cache eviction decisions
    complexity_score: ComplexityScore,

    /// Additional compilation statistics
    statistics: FxHashMap<String, f64>,
}

impl CompilationGraph {
    /// Create a new compilation graph.
    ///
    /// # Arguments
    /// * `signature` - Unique model signature
    /// * `ir_graph` - Optimized IR graph
    /// * `optimization_metadata` - Information about optimizations applied
    /// * `compilation_duration` - Time spent compiling
    ///
    /// # Why This Constructor
    ///
    /// We require all components to ensure the graph is complete and
    /// self-contained. This prevents partially-constructed graphs that
    /// could cause issues during cache operations.
    #[instrument(skip(signature, ir_graph, optimization_metadata), fields(
        signature_hash = signature.structure_hash,
        node_count = ir_graph.nodes.len(),
        param_count = ir_graph.num_parameters,
        compilation_ms = compilation_duration.as_millis()
    ))]
    pub fn new(
        signature: ModelSignature,
        ir_graph: Graph,
        optimization_metadata: OptimizationMetadata,
        compilation_duration: Duration,
    ) -> Self {
        let compilation_time = Instant::now();
        let complexity_score =
            ComplexityScore::from_compilation(&ir_graph, &optimization_metadata, compilation_duration);

        tracing::info!(
            parameters = ir_graph.num_parameters,
            nodes = ir_graph.nodes.len(),
            compilation_ms = compilation_duration.as_millis(),
            complexity = complexity_score.total(),
            "Created compilation graph"
        );

        Self {
            signature,
            ir_graph,
            optimization_metadata,
            compilation_time,
            compilation_duration,
            complexity_score,
            statistics: FxHashMap::default(),
        }
    }

    /// Get the model signature.
    pub fn signature(&self) -> &ModelSignature {
        &self.signature
    }

    /// Get the optimized IR graph.
    pub fn ir_graph(&self) -> &Graph {
        &self.ir_graph
    }

    /// Get the optimization metadata.
    pub fn optimization_metadata(&self) -> &OptimizationMetadata {
        &self.optimization_metadata
    }

    /// Get when this graph was compiled.
    pub fn compilation_time(&self) -> Instant {
        self.compilation_time
    }

    /// Get how long compilation took.
    pub fn compilation_duration(&self) -> Duration {
        self.compilation_duration
    }

    /// Get the complexity score.
    pub fn complexity_score(&self) -> ComplexityScore {
        self.complexity_score
    }

    /// Get the age of this compilation.
    pub fn age(&self) -> Duration {
        self.compilation_time.elapsed()
    }

    /// Check if this graph is for the given signature.
    pub fn matches_signature(&self, signature: &ModelSignature) -> bool {
        &self.signature == signature
    }

    /// Get a statistic by name.
    pub fn get_statistic(&self, name: &str) -> Option<f64> {
        self.statistics.get(name).copied()
    }

    /// Set a statistic (internal use only during construction).
    #[allow(dead_code)] // For future use
    pub(crate) fn set_statistic(&mut self, name: String, value: f64) {
        self.statistics.insert(name, value);
    }

    /// Get all statistics.
    pub fn statistics(&self) -> &FxHashMap<String, f64> {
        &self.statistics
    }

    /// Get a content hash for caching purposes.
    ///
    /// This uses the model signature's hash which uniquely identifies the
    /// computation graph structure.
    pub fn content_hash(&self) -> u64 {
        self.signature.structure_hash
    }

    /// Transform parameters from unconstrained to constrained space.
    ///
    /// Used for presenting samples to users in their original constrained space
    /// after NUTS/HMC sampling (which operates in unconstrained space).
    pub fn transform_to_constrained(&self, unconstrained: &[f64]) -> Vec<f64> {
        unconstrained
            .iter()
            .zip(&self.signature.constraints)
            .map(|(value, constraint)| constraint.transform(*value))
            .collect()
    }

    /// Transform parameters from constrained to unconstrained space.
    ///
    /// Used for initializing NUTS/HMC samplers when users provide
    /// initial values in the natural constrained space.
    pub fn transform_to_unconstrained(&self, constrained: &[f64]) -> Vec<f64> {
        constrained
            .iter()
            .zip(&self.signature.constraints)
            .map(|(value, constraint)| constraint.inverse_transform(*value))
            .collect()
    }

    /// Estimate the memory usage of this graph.
    pub fn estimated_memory_usage(&self) -> usize {
        // Rough estimate based on graph size
        let base_size = std::mem::size_of::<Self>();
        let graph_size = self.ir_graph.nodes.len() * 64; // Rough estimate per node
        let metadata_size = self.optimization_metadata.passes_applied.len() * 32;
        let statistics_size = self.statistics.len() * 32;

        base_size + graph_size + metadata_size + statistics_size
    }

    /// Check if this graph should be prioritized in cache eviction.
    ///
    /// Graphs with higher complexity scores should be kept longer since
    /// they were more expensive to compile.
    pub fn eviction_priority(&self) -> f64 {
        // Higher score = lower eviction priority (keep longer)
        self.complexity_score.total()
    }

    /// Get compilation efficiency (speedup per compilation time).
    pub fn compilation_efficiency(&self) -> f64 {
        let speedup = self.optimization_metadata.estimated_speedup;
        let time_ms = self.compilation_duration.as_millis() as f64;

        if time_ms > 0.0 { speedup / time_ms } else { speedup }
    }
}

// CompilationGraph is Send and Sync because:
// - All fields are either Send+Sync or contain only immutable data
// - No shared mutable state
// - No function pointers or raw pointers
// - Safe to share across threads via Arc

impl PartialEq for CompilationGraph {
    fn eq(&self, other: &Self) -> bool {
        // Compare signatures - if they match, graphs should be equivalent
        self.signature == other.signature
    }
}

impl Eq for CompilationGraph {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infrastructure::config::OptLevel;
    use crate::infrastructure::ir::{Graph, GraphBuilder};

    fn create_test_signature() -> ModelSignature {
        ModelSignature {
            structure_hash: 12345,
            constraints: vec![],
            distributions: vec![],
            opt_level: OptLevel::Maximum,
            num_parameters: 2,
        }
    }

    fn create_test_graph() -> Graph {
        let mut builder = GraphBuilder::new();
        let x = builder.add_parameter(0, crate::infrastructure::ir::Constraint::Unconstrained);
        let y = builder.add_parameter(1, crate::infrastructure::ir::Constraint::Unconstrained);
        let sum = builder.add_operation(crate::infrastructure::ir::OpType::Add, vec![x, y]);
        builder.mark_as_direct_output(sum);
        builder.build().unwrap()
    }

    #[test]
    fn test_optimization_metadata() {
        let mut metadata = OptimizationMetadata::new();

        metadata.add_pass("constant_folding".to_string());
        metadata.add_nodes_eliminated(5);
        metadata.add_operations_simplified(3);
        metadata.set_estimated_speedup(1.5);

        assert_eq!(metadata.passes_applied.len(), 1);
        assert_eq!(metadata.nodes_eliminated, 5);
        assert_eq!(metadata.operations_simplified, 3);
        assert_eq!(metadata.estimated_speedup, 1.5);

        // Benefit should be positive
        assert!(metadata.optimization_benefit() > 0.0);
    }

    #[test]
    fn test_complexity_score() {
        let graph = create_test_graph();
        let metadata = OptimizationMetadata::new();
        let duration = Duration::from_millis(100);

        let score = ComplexityScore::from_compilation(&graph, &metadata, duration);

        assert!(score.base() > 0.0);
        assert!(score.time() > 0.0);
        assert!(score.total() > 0.0);
    }

    #[test]
    fn test_compilation_graph_creation() {
        let signature = create_test_signature();
        let graph = create_test_graph();
        let metadata = OptimizationMetadata::new();
        let duration = Duration::from_millis(50);

        let compilation_graph = CompilationGraph::new(signature.clone(), graph, metadata, duration);

        assert_eq!(compilation_graph.signature(), &signature);
        assert_eq!(compilation_graph.compilation_duration(), duration);
        assert!(compilation_graph.complexity_score().total() > 0.0);
        assert!(compilation_graph.age().as_nanos() > 0);
    }

    #[test]
    fn test_compilation_graph_equality() {
        let signature1 = create_test_signature();
        let mut signature2 = create_test_signature();
        signature2.structure_hash = 54321; // Different hash

        let graph = create_test_graph();
        let metadata = OptimizationMetadata::new();
        let duration = Duration::from_millis(50);

        let graph1 = CompilationGraph::new(signature1, graph.clone(), metadata.clone(), duration);

        let graph2 = CompilationGraph::new(signature2, graph, metadata, duration);

        // Should not be equal due to different signatures
        assert_ne!(graph1, graph2);
    }

    #[test]
    fn test_memory_usage_estimation() {
        let signature = create_test_signature();
        let graph = create_test_graph();
        let metadata = OptimizationMetadata::new();
        let duration = Duration::from_millis(50);

        let compilation_graph = CompilationGraph::new(signature, graph, metadata, duration);

        let estimated_size = compilation_graph.estimated_memory_usage();
        assert!(estimated_size > 0);
        assert!(estimated_size < 10_000); // Should be reasonable for test graph
    }

    #[test]
    fn test_compilation_efficiency() {
        let signature = create_test_signature();
        let graph = create_test_graph();
        let mut metadata = OptimizationMetadata::new();
        metadata.set_estimated_speedup(2.0);
        let duration = Duration::from_millis(100);

        let compilation_graph = CompilationGraph::new(signature, graph, metadata, duration);

        let efficiency = compilation_graph.compilation_efficiency();
        assert!(efficiency > 0.0);
        assert_eq!(efficiency, 2.0 / 100.0); // 2.0 speedup / 100ms
    }
}
