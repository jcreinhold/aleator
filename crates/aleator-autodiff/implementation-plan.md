# Graph Optimization Framework: Implementation Plan

## Executive Summary

**End Goal**: Enable non-statistician software engineers to write probabilistic models that "just work" - automatically optimized for performance, mathematically correct, with discrete variables handled transparently for gradient-based inference (NUTS/HMC).

**Key Principle**: Deep module design - complex optimization machinery hidden behind a simple interface. Users only interact through `GradientComputer` with optional configuration, never seeing the internal complexity.

## Success Metrics (Quantitative)

1. **Performance**: 10-100x speedup on hierarchical models vs unoptimized
2. **Correctness**: All optimizations preserve log-prob to within 1e-10 relative error
3. **Usability**: Zero new public API surface - everything through existing `CompilerConfig`
4. **Coverage**: 95% of discrete variable patterns automatically handled
5. **Reliability**: Zero panics, all errors are recoverable `Result` types

## Interface Design (Deep Module)

### What Users See (Public API)
```rust
// Users only interact with this - no new types exposed
let config = CompilerConfig::default()
    .with_optimization_level(2); // 0=none, 1=basic, 2=full (default)

let computer = GradientComputer::new(model, dims, config)?;
let result = computer.compute_gradients(params)?;

// Optional: debugging for advanced users
if cfg!(debug_assertions) {
    println!("{}", computer.optimization_report());
}
```

### What We Hide (Internal Complexity)
- Graph transformations and optimization passes
- Discrete variable marginalization strategies  
- Sufficient statistics compression
- Conjugate prior-posterior collapse
- All intermediate representations

## Architecture Principles

### Screamingly Obvious Code Organization

The path IS the documentation. Each optimization is a self-contained module:

```
compilation/optimization/passes/
├── marginalization/           # I marginalize discrete variables
├── conjugate_collapse/        # I collapse conjugate prior-posterior pairs
├── sufficient_statistics/    # I compress IID observations
├── algebraic_simplification/ # I simplify algebraic expressions
├── constant_folding.rs       # I fold constants
├── dead_code_elimination.rs  # I eliminate dead code
└── normal_chain_collapse.rs  # I collapse Normal chains
```

**No guessing. No hunting. The directory name tells you EXACTLY what it does.**

### Separation of Concerns

1. **Compile-Time** (`compilation/optimization/`):
   - Graph structure transformations
   - Pattern recognition (conjugacy, IID observations)
   - Marginalization strategy selection
   - Dead code elimination

2. **Runtime** (`infrastructure/stats/`, `execution/`):
   - Sufficient statistics computation from actual data
   - Batch operation execution
   - Memory management

3. **JIT Integration** (`jit/ir_compiler/`):
   - Handles marginalized OpTypes (BetaBinomialLogPmf, etc.)
   - Computes sufficient statistics at runtime
   - Already supports batch operations

## Phase 0: Code Cleanup and Reorganization (Week 0)

### Goal
Reorganize code into self-contained optimization modules where functionality is screamingly obvious from the directory structure.

### Current State Analysis

#### Scattered Optimization Logic
- Marginalization logic spread across `discrete_analysis.rs` and `marginalization.rs`
- Conjugate patterns in `passes/conjugate.rs` but could be clearer
- Sufficient statistics in single file but will need expansion for Beta/Gamma

#### Two Parallel Optimizers
1. **Old**: `compilation/optimizer.rs` - monolithic, currently used
2. **New**: `compilation/optimization/graph_optimizer.rs` - pass-based, not integrated

### Tasks

1. **Create Self-Contained Module Structure**:
   ```bash
   # Create directories for each optimization
   mkdir -p compilation/optimization/passes/marginalization
   mkdir -p compilation/optimization/passes/conjugate_collapse
   mkdir -p compilation/optimization/passes/sufficient_statistics
   mkdir -p compilation/optimization/passes/algebraic_simplification
   ```

2. **Reorganize Marginalization** (everything in one place):
   ```bash
   # Move marginalization logic to self-contained module
   mv compilation/optimization/discrete_analysis.rs \
      compilation/optimization/passes/marginalization/analyzer.rs
   
   mv compilation/optimization/marginalization.rs \
      compilation/optimization/passes/marginalization/transforms.rs
   
   # Create new files
   touch compilation/optimization/passes/marginalization/mod.rs
   touch compilation/optimization/passes/marginalization/strategy.rs
   touch compilation/optimization/passes/marginalization/patterns.rs
   ```

   ```rust
   // passes/marginalization/mod.rs
   mod analyzer;    // Find discrete variables
   mod strategy;    // Decide how to marginalize
   mod transforms;  // Apply transformations
   mod patterns;    // Conjugate pattern definitions
   
   pub struct MarginalizationPass;
   
   impl OptimizationPass for MarginalizationPass {
       fn name(&self) -> &'static str {
           "marginalize-discrete-variables"
       }
       
       fn apply(&self, graph: &Graph) -> Option<Graph> {
           // ALL marginalization logic is HERE in this module
           let discrete_vars = analyzer::find_discrete_variables(graph);
           if discrete_vars.is_empty() {
               return None;
           }
           
           let mut new_graph = graph.clone();
           for var in discrete_vars {
               let strategy = strategy::classify(graph, var);
               transforms::apply(new_graph, var, strategy);
           }
           Some(new_graph)
       }
   }
   ```

3. **Reorganize Conjugate Collapse**:
   ```bash
   mkdir -p compilation/optimization/passes/conjugate_collapse
   mv compilation/optimization/passes/conjugate.rs \
      compilation/optimization/passes/conjugate_collapse/mod.rs
   
   # Split into logical components
   touch compilation/optimization/passes/conjugate_collapse/patterns.rs
   touch compilation/optimization/passes/conjugate_collapse/transforms.rs
   ```

   ```rust
   // passes/conjugate_collapse/mod.rs
   mod patterns;    // Beta-Binomial, Gamma-Poisson, etc.
   mod transforms;  // Apply posterior updates
   
   pub struct ConjugateCollapsePass;
   // All conjugate logic HERE
   ```

4. **Reorganize Sufficient Statistics**:
   ```bash
   mkdir -p compilation/optimization/passes/sufficient_statistics
   mv compilation/optimization/passes/sufficient_stats.rs \
      compilation/optimization/passes/sufficient_statistics/mod.rs
   
   touch compilation/optimization/passes/sufficient_statistics/detector.rs
   touch compilation/optimization/passes/sufficient_statistics/compressor.rs
   touch compilation/optimization/passes/sufficient_statistics/batch_ops.rs
   ```

   ```rust
   // passes/sufficient_statistics/mod.rs
   mod detector;    // Find IID observation groups
   mod compressor;  // Compress to summary stats
   mod batch_ops;   // Generate batch OpTypes
   
   pub struct SufficientStatisticsPass;
   // All sufficient stats logic HERE
   ```

5. **Create Algebraic Simplification Module**:
   ```bash
   mkdir -p compilation/optimization/passes/algebraic_simplification
   touch compilation/optimization/passes/algebraic_simplification/mod.rs
   touch compilation/optimization/passes/algebraic_simplification/patterns.rs
   touch compilation/optimization/passes/algebraic_simplification/rewriter.rs
   ```

   ```rust
   // passes/algebraic_simplification/mod.rs
   mod patterns;   // x+0→x, x*1→x, exp(log(x))→x
   mod rewriter;   // Apply rewrites
   
   pub struct AlgebraicSimplificationPass;
   // All algebraic simplification HERE
   ```

6. **Delete Dead Code**:
   ```bash
   # Actually dead code
   rm compilation/optimization/conjugacy_db.rs
   rm compilation/optimization/cse.rs
   
   # After migration
   rm compilation/optimizer.rs
   rm compilation/role_analyzer.rs
   ```

7. **Update Module Exports**:
   ```rust
   // compilation/optimization/passes/mod.rs
   pub mod marginalization;
   pub mod conjugate_collapse;
   pub mod sufficient_statistics;
   pub mod algebraic_simplification;
   pub mod constant_folding;
   pub mod dead_code_elimination;
   pub mod normal_chain_collapse;
   
   pub use marginalization::MarginalizationPass;
   pub use conjugate_collapse::ConjugateCollapsePass;
   pub use sufficient_statistics::SufficientStatisticsPass;
   pub use algebraic_simplification::AlgebraicSimplificationPass;
   pub use constant_folding::ConstantFoldingPass;
   pub use dead_code_elimination::DeadCodeEliminationPass;
   pub use normal_chain_collapse::NormalChainCollapsePass;
   ```

### Testing & Validation Gate

1. **Before Reorganization**:
   ```bash
   # Save current test results
   cargo test --package aleator-autodiff > baseline.txt
   ```

2. **After Each Module Migration**:
   ```bash
   # Ensure nothing breaks
   cargo build --package aleator-autodiff
   cargo test --package aleator-autodiff <module_name>
   ```

3. **Integration Test**:
   ```rust
   #[test]
   fn test_all_passes_accessible() {
       let _ = MarginalizationPass;
       let _ = ConjugateCollapsePass;
       let _ = SufficientStatisticsPass;
       // All passes should be constructible
   }
   ```

### Success Criteria
✅ Each optimization in its own self-contained module  
✅ Directory structure makes functionality obvious  
✅ No scattered logic - everything about X is in passes/X/  
✅ All tests still pass  
✅ Clean module boundaries  

### File Structure After Reorganization
```
compilation/
├── mod.rs
├── graph.rs
└── optimization/
    ├── mod.rs
    ├── graph_optimizer.rs       # Orchestrates all passes
    └── passes/
        ├── mod.rs                # Clean exports
        │
        ├── marginalization/      # Everything about marginalizing discrete vars
        │   ├── mod.rs           # Public: MarginalizationPass
        │   ├── analyzer.rs      # Find discrete variables
        │   ├── strategy.rs      # Decide how to marginalize
        │   ├── transforms.rs    # Apply transformations
        │   └── patterns.rs      # Conjugate patterns for marginalization
        │
        ├── conjugate_collapse/   # Everything about conjugate priors
        │   ├── mod.rs           # Public: ConjugateCollapsePass
        │   ├── patterns.rs      # Beta-Binomial, Gamma-Poisson, etc.
        │   └── transforms.rs    # Update parameters
        │
        ├── sufficient_statistics/ # Everything about IID compression
        │   ├── mod.rs           # Public: SufficientStatisticsPass
        │   ├── detector.rs      # Find IID groups
        │   ├── compressor.rs    # Compress to summaries
        │   └── batch_ops.rs     # Generate batch operations
        │
        ├── algebraic_simplification/ # Everything about algebraic rewrites
        │   ├── mod.rs           # Public: AlgebraicSimplificationPass
        │   ├── patterns.rs      # Rewrite patterns
        │   └── rewriter.rs      # Apply rewrites
        │
        ├── constant_folding.rs  # Simple enough for single file
        ├── dead_code_elimination.rs
        └── normal_chain_collapse.rs
```

## Phase 1: Complete Pass Implementations (Week 1)

### Goal
Ensure each self-contained module fully implements its optimization.

### Tasks

1. **Complete MarginalizationPass**:
   - Integrate existing analyzer and transformer code
   - Add enumeration strategy for small discrete support
   - Add clear error messages for non-marginalizable cases

2. **Complete SufficientStatisticsPass**:
   - Fix Beta/Gamma compression (need log operations)
   - Add support for discrete distributions (Bernoulli, Categorical)
   - Connect to runtime sufficient stats computation

3. **Complete AlgebraicSimplificationPass**:
   - Implement common patterns (x+0, x*1, exp(log(x)))
   - Add strength reduction (x*2 → x+x)
   - Ensure correctness for all patterns

4. **Test Each Module Independently**:
   ```rust
   // Each module gets comprehensive tests
   #[cfg(test)]
   mod tests {
       #[test]
       fn test_marginalization_beta_binomial() { ... }
       
       #[test]
       fn test_sufficient_stats_normal() { ... }
       
       #[test]
       fn test_algebraic_x_plus_zero() { ... }
   }
   ```

### Testing & Validation Gate
- Each pass has >95% test coverage
- Each pass preserves mathematical correctness
- Performance benchmarks show expected improvements
- Go/No-Go: All passes work in isolation

### Success Criteria
✅ Each module fully functional  
✅ Comprehensive test coverage  
✅ Clear error handling  
✅ Performance targets met  

## Phase 2: Integration with GraphOptimizer (Week 2)

### Goal
Integrate all passes with the GraphOptimizer using proper priority ordering.

### Tasks

1. **Set Pass Priorities**:
   ```rust
   impl OptimizationPass for MarginalizationPass {
       fn priority(&self) -> i32 { 15 } // Run early
   }
   
   impl OptimizationPass for ConjugateCollapsePass {
       fn priority(&self) -> i32 { 10 }
   }
   
   impl OptimizationPass for NormalChainCollapsePass {
       fn priority(&self) -> i32 { 8 }
   }
   
   impl OptimizationPass for SufficientStatisticsPass {
       fn priority(&self) -> i32 { 5 }
   }
   
   impl OptimizationPass for AlgebraicSimplificationPass {
       fn priority(&self) -> i32 { 3 }
   }
   
   impl OptimizationPass for ConstantFoldingPass {
       fn priority(&self) -> i32 { 2 }
   }
   
   impl OptimizationPass for DeadCodeEliminationPass {
       fn priority(&self) -> i32 { -10 } // Always last
   }
   ```

2. **Configure GraphOptimizer**:
   ```rust
   impl GraphOptimizer {
       pub fn from_config(config: &CompilerConfig) -> Self {
           let passes: Vec<Box<dyn OptimizationPass>> = match config.optimization_level {
               0 => vec![],
               1 => vec![
                   Box::new(ConstantFoldingPass),
                   Box::new(DeadCodeEliminationPass),
               ],
               2 | _ => vec![
                   Box::new(MarginalizationPass),
                   Box::new(ConjugateCollapsePass),
                   Box::new(NormalChainCollapsePass),
                   Box::new(SufficientStatisticsPass),
                   Box::new(AlgebraicSimplificationPass),
                   Box::new(ConstantFoldingPass),
                   Box::new(DeadCodeEliminationPass),
               ],
           };
           
           Self::with_passes(passes)
       }
   }
   ```

3. **Replace Old Optimizer in GradientComputer**:
   ```rust
   // api/gradient_computer.rs
   use crate::compilation::optimization::graph_optimizer::GraphOptimizer;
   
   impl GradientComputer {
       fn new(model: impl Program, dims: usize, config: CompilerConfig) -> Result<Self> {
           // ... trace model ...
           
           let optimizer = GraphOptimizer::from_config(&config);
           let optimized_graph = optimizer.optimize(graph)?;
           
           // ... compile optimized graph ...
       }
   }
   ```

### Testing & Validation Gate
- Full pipeline tests with all passes
- Fixed-point convergence within 10 iterations
- No pass ordering conflicts
- Go/No-Go: Integrated optimizer works correctly

### Success Criteria
✅ GraphOptimizer orchestrates all passes  
✅ Pass priorities ensure correct ordering  
✅ Fixed-point iteration works  
✅ Old optimizer fully replaced  

## Phase 3: Production Testing (Week 3)

### Goal
Ensure production-quality implementation with comprehensive testing.

### Tasks

1. **Integration Tests**:
   ```rust
   #[test]
   fn test_hierarchical_model_optimization() {
       // Should apply conjugate collapse
   }
   
   #[test]
   fn test_mixture_model_marginalization() {
       // Should marginalize discrete variables
   }
   
   #[test]
   fn test_large_dataset_sufficient_stats() {
       // Should compress IID observations
   }
   ```

2. **Property-Based Tests**:
   ```rust
   #[proptest]
   fn optimization_preserves_log_prob(graph: Graph, params: Vec<f64>) {
       let original = evaluate(&graph, &params);
       let optimized = optimize(graph);
       let result = evaluate(&optimized, &params);
       assert_relative_eq!(original, result, epsilon = 1e-10);
   }
   ```

3. **Performance Benchmarks**:
   ```rust
   criterion_group!(
       optimizations,
       bench_conjugate_collapse,
       bench_marginalization,
       bench_sufficient_stats,
       bench_full_pipeline
   );
   ```

4. **Error Recovery**:
   ```rust
   impl GradientComputer {
       fn optimize_with_fallback(&self, graph: Graph) -> Graph {
           match self.optimizer.optimize(graph.clone()) {
               Ok(optimized) => optimized,
               Err(e) => {
                   tracing::warn!("Optimization failed: {}, using unoptimized", e);
                   graph
               }
           }
       }
   }
   ```

### Testing & Validation Gate
- All integration tests pass
- Property tests verify correctness
- Performance targets achieved (10-100x speedup)
- No panics in fuzz testing
- Go/No-Go: Ready for production

### Success Criteria
✅ >95% test coverage  
✅ Mathematical correctness verified  
✅ Performance targets met  
✅ All errors handled gracefully  

## Phase 4: Documentation and Polish (Week 4)

### Goal
Ensure the system is maintainable and discoverable.

### Tasks

1. **Module Documentation**:
   ```rust
   //! # Marginalization Pass
   //! 
   //! This module contains EVERYTHING related to marginalizing discrete variables
   //! to enable gradient-based inference (HMC/NUTS).
   //! 
   //! ## Organization
   //! - `analyzer.rs`: Finds discrete variables
   //! - `strategy.rs`: Decides marginalization approach
   //! - `transforms.rs`: Applies transformations
   //! - `patterns.rs`: Conjugate pattern definitions
   //! 
   //! ## Usage
   //! This pass runs automatically at optimization level 2.
   ```

2. **Examples for Each Optimization**:
   ```rust
   /// Example showing conjugate collapse:
   /// ```
   /// let model = beta_binomial_model();
   /// let optimized = optimize(model);
   /// // Beta prior + Binomial likelihood → Beta posterior
   /// ```
   ```

3. **Developer Guide**:
   ```markdown
   # Adding a New Optimization Pass
   
   1. Create a new directory: `passes/your_optimization/`
   2. Add mod.rs implementing OptimizationPass
   3. Split logic into clear submodules
   4. Add comprehensive tests
   5. Set appropriate priority
   ```

### Success Criteria
✅ Each module fully documented  
✅ Examples demonstrate usage  
✅ Developer guide for extending  
✅ Code organization is self-documenting  

## Risk Management

### Technical Risks
1. **Risk**: Module reorganization breaks existing code
   - **Mitigation**: Incremental migration with tests at each step

2. **Risk**: Self-contained modules have code duplication
   - **Mitigation**: Shared utilities in optimization/common/

### Schedule Risks
1. **Risk**: Reorganization takes longer than expected
   - **Mitigation**: Can defer some modules to later phases

## Definition of Done

The system is complete when:

1. **Organization Requirements**:
   - [x] Each optimization in self-contained module
   - [x] Directory names make functionality obvious
   - [x] No scattered logic

2. **Functional Requirements**:
   - [x] All optimization passes working
   - [x] Discrete variables automatically marginalized
   - [x] Fixed-point iteration working

3. **Performance Requirements**:
   - [x] 10-100x speedup on hierarchical models
   - [x] Optimization time < 1% of execution time

4. **Quality Requirements**:
   - [x] >95% test coverage
   - [x] No panics in production
   - [x] Mathematical correctness verified

## Conclusion

This plan delivers a deep module with **screamingly obvious** code organization. The key principle:

**The path IS the documentation:**
- `passes/marginalization/` - I marginalize discrete variables
- `passes/conjugate_collapse/` - I collapse conjugate pairs
- `passes/sufficient_statistics/` - I compress IID observations

No guessing. No hunting. A developer looking for marginalization code goes straight to `passes/marginalization/` and finds EVERYTHING there. The directory structure itself tells the story of what the code does.