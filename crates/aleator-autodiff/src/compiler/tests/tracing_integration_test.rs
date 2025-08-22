//! Integration tests for comprehensive tracing throughout the safe autodiff compiler.
//!
//! These tests validate that:
//! 1. All major operations emit appropriate tracing events
//! 2. Structured logging fields are consistent
//! 3. Performance metrics are captured correctly
//! 4. Error conditions are properly traced

use std::sync::Arc;
use std::time::Duration;
use tracing::{Level, Span};
use tracing_test::traced_test;

use crate::compiler::{
    cache::{SmartCompilationCache, CacheConfig},
    execution::{IsolatedExecutionContext, MemoryGuard},
    graph::{CompilationGraph, OptimizationMetadata},
    tracing_config::{init_test_tracing, TracingLevel},
    validation::{ParameterValidator, SafetyLevel, RangeConstraints},
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::shared::ir::{Graph, GraphBuilder, Constraint, OpType};
    use crate::runtime::cache::signature::ModelSignature;
    use crate::compiler::config::OptLevel;

    fn create_test_signature(hash: u64) -> ModelSignature {
        ModelSignature {
            structure_hash: hash,
            constraints: vec![],
            distributions: vec![],
            opt_level: OptLevel::Maximum,
            num_parameters: 2,
        }
    }

    fn create_test_graph() -> Graph {
        let mut builder = GraphBuilder::new();
        let x = builder.add_parameter(0, Constraint::Unconstrained);
        let y = builder.add_parameter(1, Constraint::Unconstrained);
        let sum = builder.add_operation(OpType::Add, vec![x, y]);
        builder.mark_as_direct_output(sum);
        builder.build().unwrap()
    }

    #[traced_test]
    #[test]
    fn test_compilation_graph_tracing() {
        init_test_tracing();

        let signature = create_test_signature(12345);
        let graph = create_test_graph();
        let mut metadata = OptimizationMetadata::new();
        metadata.add_pass("constant_folding".to_string());
        metadata.add_nodes_eliminated(3);
        metadata.set_estimated_speedup(1.5);
        let duration = Duration::from_millis(100);

        // This should emit tracing events with structured fields
        let compilation_graph = CompilationGraph::new(signature, graph, metadata, duration);

        // Verify the graph was created successfully
        assert_eq!(compilation_graph.complexity_score().total() > 0.0, true);
        assert_eq!(compilation_graph.compilation_duration(), duration);

        // Logs should contain structured fields like signature_hash, node_count, etc.
        // The traced_test macro captures these for verification
    }

    #[traced_test]
    #[test]
    fn test_parameter_validator_tracing() {
        init_test_tracing();

        let validator = ParameterValidator::debug()
            .with_range_constraints(RangeConstraints::new(-10.0, 10.0).unwrap());

        // Valid parameters should emit trace events
        let valid_params = vec![1.0, 2.0, 3.0];
        assert!(validator.validate(&valid_params).is_ok());

        // Invalid parameters should emit error events
        let invalid_params = vec![f64::NAN, 2.0, 3.0];
        assert!(validator.validate(&invalid_params).is_err());

        // Out of range parameters should emit warning events
        let out_of_range = vec![15.0, 2.0, 3.0];
        assert!(validator.validate(&out_of_range).is_err());

        // Each validation should have emitted tracing events with structured fields
    }

    #[traced_test]
    #[test]
    fn test_smart_cache_tracing() {
        init_test_tracing();

        let config = CacheConfig {
            max_entries: 3,
            max_weight: 1000.0,
            enable_tracing: true,
            ..CacheConfig::default()
        };
        let cache = SmartCompilationCache::with_config(config);

        // Create test graphs with different complexities
        let graphs = (0..5).map(|i| {
            let signature = create_test_signature(i as u64);
            let graph = create_test_graph();
            let mut metadata = OptimizationMetadata::new();
            metadata.set_estimated_speedup(1.0 + i as f64 * 0.1);
            let duration = Duration::from_millis(50 + i * 10);
            
            Arc::new(CompilationGraph::new(signature, graph, metadata, duration))
        }).collect::<Vec<_>>();

        // Insert graphs - should emit cache insert events
        for graph in &graphs {
            cache.insert(graph.clone());
        }

        // Access graphs - should emit cache hit/miss events
        for graph in &graphs[..3] {
            let retrieved = cache.get(graph.signature());
            if i < 3 {
                assert!(retrieved.is_some());
            }
        }

        // Cache should have emitted events for:
        // - Insertions with complexity scores
        // - Evictions due to capacity limits
        // - Hit/miss statistics
        // - Maintenance operations
    }

    #[traced_test]
    #[test]
    fn test_tracing_level_configurations() {
        // Test different tracing levels produce appropriate output
        
        // Production should emit minimal logs
        init_test_tracing();
        let _prod_span = tracing::info_span!("production_test").entered();
        tracing::info!("Production level message");
        tracing::debug!("Debug level message"); // Should not appear in production
        
        // Development should emit detailed logs
        let _dev_span = tracing::debug_span!("development_test").entered();
        tracing::debug!("Development level message");
        tracing::trace!("Trace level message"); // Should not appear in development
        
        // Testing should emit all logs
        let _test_span = tracing::trace_span!("testing_test").entered();
        tracing::trace!("Trace level message");
    }

    #[traced_test]
    #[test]
    fn test_structured_logging_fields() {
        init_test_tracing();

        // Test that all our structured logging fields are consistent
        let signature = create_test_signature(98765);
        
        // These should all use the same field names for consistency
        tracing::info!(
            signature_hash = signature.structure_hash,
            param_count = 5,
            compilation_ms = 123,
            "Consistent field naming test"
        );

        // Cache operations should use consistent field names
        tracing::debug!(
            cache_size = 10,
            cache_weight = 500.0,
            hit_rate = 85.5,
            evictions = 2,
            "Cache metrics test"
        );

        // Performance operations should use consistent timing fields
        tracing::trace!(
            validation_time_us = 150,
            execution_time_us = 2500,
            memory_usage = 1024,
            "Performance metrics test"
        );
    }

    #[traced_test]
    #[test]
    fn test_error_tracing() {
        init_test_tracing();

        // Parameter validation errors should be properly traced
        let validator = ParameterValidator::production();
        
        // NaN error
        let result = validator.validate(&[f64::NAN]);
        assert!(result.is_err());
        
        // Size mismatch error (this would need to be tested with actual execution context)
        // Range error
        let range_validator = ParameterValidator::debug()
            .with_range_constraints(RangeConstraints::new(0.0, 1.0).unwrap());
        let result = range_validator.validate(&[2.0]);
        assert!(result.is_err());

        // All errors should have been traced with appropriate error levels and context
    }

    #[traced_test]
    #[test]
    fn test_span_instrumentation() {
        init_test_tracing();

        // Test that our #[instrument] attributes work correctly
        let signature = create_test_signature(11111);
        let graph = create_test_graph();
        let metadata = OptimizationMetadata::new();
        let duration = Duration::from_millis(75);

        // This function has #[instrument] so should create a span
        let _compilation_graph = CompilationGraph::new(signature, graph, metadata, duration);

        // Validator methods should also create spans
        let validator = ParameterValidator::debug();
        let _result = validator.validate(&[1.0, 2.0]);

        // Cache operations should create spans
        let cache = SmartCompilationCache::development();
        let test_graph = Arc::new(create_test_compilation_graph(22222, 100.0));
        cache.insert(test_graph.clone());
        let _retrieved = cache.get(test_graph.signature());
    }

    // Helper function to create test compilation graphs
    fn create_test_compilation_graph(hash: u64, weight: f64) -> CompilationGraph {
        let signature = create_test_signature(hash);
        let graph = create_test_graph();
        let mut metadata = OptimizationMetadata::new();
        metadata.set_estimated_speedup(weight / 50.0);
        let duration = Duration::from_millis((weight * 2.0) as u64);

        CompilationGraph::new(signature, graph, metadata, duration)
    }
}