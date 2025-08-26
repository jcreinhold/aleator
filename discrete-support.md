# Discrete Distribution Support in Aleator: Implementation Plan

## Executive Summary

This document outlines a comprehensive architectural plan to properly handle discrete distributions in Aleator's HMC/NUTS implementation. The current continuous relaxation approach (setting `∂log_pmf/∂x = 0`) is mathematically broken and prevents proper sampling from discrete-continuous coupled models. We propose a multi-strategy approach centered on automatic marginalization with fallback to mixed sampling.

## Problem Analysis

### Current Issues
1. **Mathematical Incorrectness**: Conjugate relationships are broken (Gamma-Poisson test fails with 6% error)
2. **Gradient Flow Problems**: Zero gradients prevent proper HMC dynamics for discrete-continuous coupling
3. **Limited Expressiveness**: Cannot handle control flow or complex discrete dependencies
4. **Performance Issues**: Continuous relaxations introduce unnecessary computational overhead

### Root Cause
HMC/NUTS requires continuous gradients, but discrete distributions have undefined gradients w.r.t. discrete variables. The current approach of setting these gradients to zero breaks the fundamental mathematical relationships that make conjugate priors work.

## Solution Architecture

### Design Principles
Following Aleator's code standards:
- **Simple Made Easy**: Each strategy handles specific use cases cleanly
- **Deep Modules**: Complex marginalization logic hidden behind simple API
- **Performance Conscious**: Compile-time optimization where possible
- **Mathematical Correctness**: Preserves conjugacy and exact inference properties

### Multi-Strategy Approach

#### Strategy 1: Automatic Marginalization (Primary)
**Purpose**: Analytically integrate out discrete variables at compile time
**Use Cases**: Finite discrete spaces with tractable marginalization
**Examples**: 
- Bernoulli latent variables
- Small categorical variables (K ≤ 20)
- Binomial with reasonable n
- Poisson in conjugate settings

**Implementation**: Graph transformation that replaces discrete log-PMF nodes with their marginalized equivalents.

#### Strategy 2: Mixed HMC-Gibbs (Secondary)  
**Purpose**: Handle large or intractable discrete spaces
**Use Cases**: Large categorical variables, complex discrete hierarchies
**Implementation**: Hybrid sampler alternating HMC steps (continuous) with Gibbs steps (discrete)

#### Strategy 3: Control Flow Support (Future)
**Purpose**: Handle dynamic model structure with conditional logic
**Use Cases**: If/else statements, mixture models, recursive structures
**Implementation**: Graph compiler support for conditional branching with automatic marginalization

## Technical Implementation

### Phase 1: Marginalization Infrastructure (4 weeks)

#### 1.1 Graph Analysis Pass (Week 1)
Create `DiscreteVariableAnalyzer` that identifies:
- Discrete variables and their support
- Dependencies between discrete and continuous variables
- Marginalization opportunities and complexity

**File**: `crates/aleator-autodiff/src/compilation/optimization/discrete_analysis.rs`

```rust
pub struct DiscreteVariableAnalyzer {
    discrete_nodes: FxHashSet<NodeId>,
    marginalization_opportunities: Vec<MarginalizationOpportunity>,
    variable_dependencies: FxHashMap<NodeId, Vec<NodeId>>,
}

pub struct MarginalizationOpportunity {
    discrete_node: NodeId,
    support_size: Option<usize>, // None if infinite
    complexity: MarginalizationComplexity,
    affected_nodes: Vec<NodeId>,
}

pub enum MarginalizationComplexity {
    Trivial,      // Bernoulli, small categorical
    Moderate,     // Binomial with n ≤ 100
    Expensive,    // Large but finite support
    Intractable,  // Infinite or very large support
}
```

#### 1.2 Marginalization Compiler (Week 2)
Transform discrete log-PMF nodes to marginalized equivalents.

**File**: `crates/aleator-autodiff/src/compilation/optimization/marginalization.rs`

```rust
pub struct MarginalizationCompiler {
    conjugacy_db: ConjugacyDatabase,
    transformation_cache: FxHashMap<MarginalizationPattern, NodeId>,
}

impl MarginalizationCompiler {
    pub fn marginalize_discrete_variables(&mut self, graph: &mut Graph) -> bool;
    fn try_analytical_marginalization(&self, opportunity: &MarginalizationOpportunity, graph: &Graph) -> Option<Node>;
    fn create_marginalized_node(&self, discrete_node: NodeId, graph: &Graph) -> Option<Node>;
}
```

#### 1.3 Conjugacy Database (Week 2)
Pre-computed analytical marginalizations for common patterns.

**File**: `crates/aleator-autodiff/src/compilation/optimization/conjugacy_db.rs`

```rust
pub struct ConjugacyDatabase {
    patterns: FxHashMap<ConjugatePattern, MarginalizationRule>,
}

pub struct ConjugatePattern {
    discrete_dist: DiscreteDistribution,
    continuous_prior: ContinuousDistribution,
    support: Support,
}

pub struct MarginalizationRule {
    transformation: fn(&[NodeId], &Graph) -> Node,
    computational_cost: usize,
    numerical_stability: NumericalStability,
}

// Pre-populated with patterns like:
// - Beta-Binomial: Beta(α,β) + Binomial(n,p) → BetaBinomial(α,β,n)
// - Gamma-Poisson: Gamma(α,β) + Poisson(λ) → NegativeBinomial(α,β)
// - Dirichlet-Categorical: Dirichlet(α) + Categorical(p) → DirichletCategorical(α)
```

#### 1.4 Validation Suite (Week 1)
Comprehensive tests against known analytical solutions.

**File**: `crates/aleator-autodiff/tests/marginalization_correctness.rs`

Test cases covering:
- All supported conjugate pairs
- Numerical stability edge cases  
- Performance regression tests
- Comparison against exact analytical solutions

### Phase 2: Mixed Sampler Implementation (3 weeks)

#### 2.1 Variable Classification (Week 1)
Automatic detection of variable types and sampling strategy assignment.

**File**: `crates/aleator-nuts/src/classification.rs`

```rust
pub struct VariableClassifier {
    continuous_vars: Vec<usize>,
    discrete_vars: Vec<DiscreteVariable>,
    mixed_dependencies: Vec<(usize, Vec<usize>)>,
}

pub struct DiscreteVariable {
    param_index: usize,
    support: DiscreteSupport,
    conditional_deps: Vec<usize>,
}

pub enum DiscreteSupport {
    Binary,                    // Bernoulli
    Finite(usize),            // Categorical with K categories  
    CountableInfinite,        // Poisson, Geometric
    Bounded(i32, i32),        // Binomial, DiscreteUniform
}
```

#### 2.2 Mixed Sampler Core (Week 2)
Implementation of the hybrid sampling algorithm.

**File**: `crates/aleator-nuts/src/mixed_sampler.rs`

```rust
pub struct MixedNUTSSampler {
    nuts_sampler: NUTSSampler,
    gibbs_sampler: GibbsSampler,
    classification: VariableClassification,
    adaptation_config: MixedAdaptationConfig,
}

impl MixedNUTSSampler {
    pub fn sample_step(&mut self, state: &mut SamplerState) -> Result<SampleStep, SamplerError> {
        // 1. HMC step for continuous variables
        let continuous_step = self.nuts_sampler.sample_continuous_block(state)?;
        
        // 2. Gibbs steps for discrete variables
        let discrete_steps = self.gibbs_sampler.sample_discrete_blocks(state)?;
        
        // 3. Combine and return
        Ok(SampleStep::Mixed {
            continuous: continuous_step,
            discrete: discrete_steps,
        })
    }
}
```

#### 2.3 Gibbs Updates (Week 1)
Efficient conditional sampling for discrete variables.

**File**: `crates/aleator-nuts/src/gibbs.rs`

```rust
pub struct GibbsSampler {
    conditional_samplers: FxHashMap<usize, Box<dyn ConditionalSampler>>,
    proposal_cache: FxHashMap<DiscreteSupport, ProposalDistribution>,
}

pub trait ConditionalSampler {
    fn sample_conditional(&self, state: &SamplerState, var_index: usize) -> Result<f64, SamplerError>;
    fn log_prob_conditional(&self, value: f64, state: &SamplerState, var_index: usize) -> f64;
}
```

### Phase 3: Advanced Features (6 weeks)

#### 3.1 Control Flow Nodes (Week 2)
Extend IR to support conditional logic.

**File**: `crates/aleator-autodiff/src/infrastructure/ir/control_flow.rs`

```rust
// Add to OpType enum:
pub enum OpType {
    // ... existing operations
    
    // Control flow operations
    If {
        condition: NodeId,
        true_branch: Vec<NodeId>,
        false_branch: Vec<NodeId>,
    },
    Switch {
        selector: NodeId,
        cases: Vec<(i32, Vec<NodeId>)>,
        default: Option<Vec<NodeId>>,
    },
    ForLoop {
        iterator: NodeId,
        body: Vec<NodeId>,
        accumulator: Option<NodeId>,
    },
}
```

#### 3.2 Dynamic Marginalization (Week 2)
Runtime marginalization for model-dependent structure.

**File**: `crates/aleator-autodiff/src/jit/dynamic_marginalization.rs`

```rust
pub struct DynamicMarginalizer {
    runtime_patterns: FxHashMap<ModelStructure, MarginalizationStrategy>,
    compilation_cache: LRUCache<ModelHash, CompiledModel>,
}

impl DynamicMarginalizer {
    pub fn marginalize_at_runtime(&mut self, model: &ModelStructure) -> Result<CompiledModel, MarginalizationError>;
    fn detect_runtime_pattern(&self, model: &ModelStructure) -> Option<MarginalizationStrategy>;
    fn compile_specialized_model(&mut self, pattern: &MarginalizationStrategy) -> CompiledModel;
}
```

#### 3.3 Advanced Graph Optimizations (Week 2)
Sophisticated transformations for complex discrete models.

**File**: `crates/aleator-autodiff/src/compilation/optimization/advanced_marginalization.rs`

```rust
pub struct AdvancedMarginalizationOptimizer {
    pattern_matcher: PatternMatcher,
    transformation_rules: Vec<TransformationRule>,
    cost_estimator: CostEstimator,
}

// Patterns like:
// - Mixture model marginalization
// - Hierarchical discrete structure flattening  
// - Recursive marginalization for tree-structured models
```

## Performance Considerations

### Computational Complexity
- **Marginalization**: O(|support|) for each discrete variable
- **Mixed Sampling**: O(n_continuous) for HMC + O(n_discrete × |support|) for Gibbs
- **Graph Transformation**: O(n_nodes × max_degree) for analysis pass

### Memory Usage
- **Conjugacy Database**: ~10KB for common patterns
- **Marginalization Cache**: Configurable, default 100MB
- **Graph Storage**: No increase for marginalized variables (replacement)

### Optimization Strategies
1. **Compile-time Marginalization**: Eliminate runtime overhead where possible
2. **Lazy Evaluation**: Only compute marginalizations when needed
3. **Caching**: Aggressive caching of compiled marginalization functions
4. **Specialized Code Paths**: Fast paths for common discrete patterns

## Integration Points

### Existing NUTS Sampler
- Extend `NUTSSampler` to handle mixed variable types
- Modify constraint transformations to skip discrete variables
- Update diagnostics to report on both continuous and discrete variables

### Automatic Differentiation
- Ensure marginalization preserves gradient correctness
- Add validation that marginalized functions have proper derivatives
- Extend debugging tools to trace through marginalization transformations

### Python Bindings
- Expose mixed sampling through existing NUTS interface
- Add configuration options for marginalization vs mixed sampling
- Provide diagnostics and debugging tools

## Testing Strategy

### Unit Tests
- Individual marginalization transformations
- Conjugacy database correctness
- Graph analysis pass accuracy
- Mixed sampler component isolation

### Integration Tests  
- End-to-end model compilation and sampling
- Performance comparison with pure continuous relaxation
- Correctness against analytical solutions
- Regression tests for complex models

### Property-Based Tests
- Invariant preservation under marginalization
- Numerical stability across parameter ranges
- Convergence properties of mixed sampler

## Migration Path

### Backwards Compatibility
- Current continuous relaxation remains as fallback
- Gradual migration of test cases to new system
- Feature flags to control marginalization behavior

### Rollout Plan
1. **Week 1-4**: Core marginalization infrastructure
2. **Week 5-8**: Mixed sampler implementation  
3. **Week 9-10**: Integration testing and bug fixes
4. **Week 11-12**: Performance optimization and documentation
5. **Week 13-14**: Production deployment and monitoring

## Success Metrics

### Correctness
- [ ] Gamma-Poisson test achieves < 0.1% error
- [ ] All conjugate pairs pass analytical validation
- [ ] Mixed models converge to correct posteriors

### Performance
- [ ] No regression for continuous-only models
- [ ] 10x improvement for discrete-continuous coupled models
- [ ] Memory usage within 20% of current implementation

### Usability
- [ ] Automatic detection works for 95% of common models
- [ ] Clear error messages for unsupported patterns
- [ ] Comprehensive documentation and examples

## Future Extensions

### Advanced Control Flow
- Support for recursive models
- Dynamic model structure based on data
- Parallel marginalization for independent discrete blocks

### Alternative Inference Algorithms
- Variational inference for discrete variables
- Sequential Monte Carlo for discrete state spaces
- Particle filtering with discrete latent states

### Performance Enhancements
- GPU acceleration for large marginalization problems
- Distributed marginalization across multiple cores
- JIT compilation of marginalization functions

## Conclusion

This implementation plan provides a comprehensive solution to the discrete distribution problem in Aleator. By combining automatic marginalization with mixed sampling, we can handle the full spectrum of discrete-continuous models while maintaining mathematical correctness and computational efficiency. The modular design allows for incremental implementation and future extensions, positioning Aleator as a universal probabilistic programming language for both statisticians and engineers.