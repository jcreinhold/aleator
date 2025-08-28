//! Immutable compilation graph for safe caching.
//!
//! This module provides the `CompilationGraph` which represents the result of
//! expensive compilation work in a pure data structure that can be safely
//! cached and shared across threads without risk of memory corruption.

use tracing::instrument;

use crate::api::config::CompilerConfig;
use crate::infrastructure::ir::Graph;
use crate::infrastructure::signature::ModelSignature;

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

    /// Compiler configuration for JIT compilation
    config: CompilerConfig,
}

impl CompilationGraph {
    /// Create a new compilation graph.
    ///
    /// # Arguments
    /// * `signature` - Unique model signature
    /// * `ir_graph` - Optimized IR graph
    #[allow(dead_code)] // Part of public API, will be used when direct graph construction is needed
    #[instrument(skip(signature, ir_graph), fields(
        signature_hash = signature.structure_hash,
        node_count = ir_graph.nodes().count(),
        param_count = ir_graph.num_parameters()
    ))]
    pub fn new(signature: ModelSignature, ir_graph: Graph) -> Self {
        Self::new_with_config(signature, ir_graph, CompilerConfig::fast())
    }

    /// Create a new compilation graph with specific config.
    pub fn new_with_config(signature: ModelSignature, ir_graph: Graph, config: CompilerConfig) -> Self {
        tracing::info!(
            parameters = ir_graph.num_parameters(),
            nodes = ir_graph.nodes().count(),
            "Created compilation graph"
        );

        Self {
            signature,
            ir_graph,
            config,
        }
    }

    /// Get the optimized IR graph.
    pub fn ir_graph(&self) -> &Graph {
        &self.ir_graph
    }

    /// Get the compiler configuration.
    pub fn config(&self) -> &CompilerConfig {
        &self.config
    }

    /// Get a content hash for caching purposes.
    ///
    /// This uses the model signature's hash which uniquely identifies the
    /// computation graph structure.
    pub fn content_hash(&self) -> u64 {
        self.signature.structure_hash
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
    use crate::api::config::OptLevel;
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
        let x = builder.add_expression(
            crate::infrastructure::ir::Expr::Parameter {
                index: 0,
                constraint: crate::infrastructure::ir::Constraint::Unconstrained,
            },
            vec![],
        );
        let y = builder.add_expression(
            crate::infrastructure::ir::Expr::Parameter {
                index: 1,
                constraint: crate::infrastructure::ir::Constraint::Unconstrained,
            },
            vec![],
        );
        let sum = builder.add_expression(crate::infrastructure::ir::Expr::Add, vec![x, y]);
        builder.mark_as_direct_output(sum);
        builder.build().unwrap()
    }

    #[test]
    fn test_compilation_graph_creation() {
        let signature = create_test_signature();
        let graph = create_test_graph();

        let compilation_graph = CompilationGraph::new(signature.clone(), graph);

        assert_eq!(compilation_graph.signature, signature);
    }

    #[test]
    fn test_compilation_graph_equality() {
        let signature1 = create_test_signature();
        let mut signature2 = create_test_signature();
        signature2.structure_hash = 54321; // Different hash

        let graph = create_test_graph();

        let graph1 = CompilationGraph::new(signature1, graph.clone());
        let graph2 = CompilationGraph::new(signature2, graph);

        // Should not be equal due to different signatures
        assert_ne!(graph1, graph2);
    }
}
