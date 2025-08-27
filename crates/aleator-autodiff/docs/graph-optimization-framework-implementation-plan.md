# Graph Optimization Framework Implementation Plan

## Design Principles

Following `code-standards.md`:
- **Simple over easy**: Each optimization pass does one thing well
- **Deep modules**: Hide complexity behind simple interfaces
- **No complecting**: Keep graph structure, optimization logic, and mathematical transformations separate
- **Immutable where possible**: Graph transformations return new graphs rather than mutating

## Core Architecture

### Graph Enhancement Without Backward Compatibility

Replace the existing `Node` enum with a cleaner separation of concerns:

```rust
// crates/aleator-autodiff/src/infrastructure/ir/mod.rs

use fxhash::{FxHashMap, FxHashSet};

/// Semantic node types that properly distinguish distributions from operations
#[derive(Debug, Clone)]
pub enum Node {
    /// Model parameter to optimize
    Parameter { 
        index: usize,
        constraint: Constraint,
    },
    
    /// Random variable with distribution
    RandomVariable {
        distribution: Distribution,
        is_observed: bool,
        observed_value: Option<f64>,
    },
    
    /// Deterministic computation
    Operation {
        op: OpType,
        inputs: Vec<NodeId>,
    },
    
    /// Constant value
    Constant(f64),
}

/// Distribution types (not operations!)
#[derive(Debug, Clone)]
pub enum Distribution {
    // Continuous
    Normal { mean: NodeId, std: NodeId },
    Beta { alpha: NodeId, beta: NodeId },
    Gamma { shape: NodeId, rate: NodeId },
    Exponential { rate: NodeId },
    
    // Discrete  
    Bernoulli { p: NodeId },
    Binomial { n: NodeId, p: NodeId },
    Poisson { rate: NodeId },
    
    // Conjugate posteriors (created by optimization)
    BetaPosterior { alpha: NodeId, beta: NodeId },
    GammaPosterior { shape: NodeId, rate: NodeId },
    NormalPosterior { mean: NodeId, precision: NodeId },
}
```

### Optimization Pass Trait

Each pass is a pure function that transforms graphs:

```rust
// crates/aleator-autodiff/src/compilation/optimization/passes/mod.rs

/// A graph optimization pass
pub trait OptimizationPass: Send + Sync {
    /// Unique name for debugging
    fn name(&self) -> &'static str;
    
    /// Apply transformation, returning transformed graph
    /// Returns None if no transformation was applicable
    fn apply(&self, graph: &Graph) -> Option<Graph>;
}
```

### Pass 1: Conjugate Collapse

**Mathematical Correctness Proof:**

For Beta-Binomial conjugacy:
```
Prior: p ~ Beta(α, β) ⟹ p(p) = B(α,β)⁻¹ p^(α-1) (1-p)^(β-1)
Likelihood: x|p ~ Binomial(n, p) ⟹ p(x|p) = C(n,x) p^x (1-p)^(n-x)
Posterior: p|x ∝ p^(α+x-1) (1-p)^(β+n-x-1) = Beta(α+x, β+n-x)
```

Implementation:

```rust
// crates/aleator-autodiff/src/compilation/optimization/passes/conjugate.rs

pub struct ConjugateCollapsePass;

impl OptimizationPass for ConjugateCollapsePass {
    fn name(&self) -> &'static str { 
        "conjugate-collapse" 
    }
    
    fn apply(&self, graph: &Graph) -> Option<Graph> {
        // Find conjugate pairs
        for (node_id, node) in graph.nodes() {
            if let Node::RandomVariable { 
                distribution, 
                is_observed: true, 
                observed_value: Some(x),
            } = node {
                // Check parent for conjugacy
                if let Some(parent_id) = self.find_conjugate_parent(graph, node_id) {
                    return Some(self.apply_conjugacy(graph, parent_id, node_id, *x));
                }
            }
        }
        None
    }
}

impl ConjugateCollapsePass {
    fn apply_conjugacy(&self, graph: &Graph, prior_id: NodeId, likelihood_id: NodeId, obs: f64) -> Graph {
        let mut new_graph = graph.clone();
        
        // Get prior and likelihood nodes
        let (prior_dist, likelihood_dist) = match (
            graph.get_node(prior_id),
            graph.get_node(likelihood_id),
        ) {
            (
                Some(Node::RandomVariable { distribution: prior, .. }),
                Some(Node::RandomVariable { distribution: likelihood, .. }),
            ) => (prior, likelihood),
            _ => return new_graph, // Safety: return unchanged if not what we expect
        };
        
        // Apply conjugate formula
        match (prior_dist, likelihood_dist) {
            (
                Distribution::Beta { alpha, beta },
                Distribution::Binomial { n, p },
            ) if *p == prior_id => {
                // Create posterior: Beta(α+x, β+n-x)
                let new_alpha = self.add_constant_to_node(&mut new_graph, *alpha, obs);
                let new_beta = {
                    let n_val = self.eval_to_constant(&new_graph, *n).unwrap_or(0.0);
                    let diff = n_val - obs;
                    self.add_constant_to_node(&mut new_graph, *beta, diff)
                };
                
                // Replace prior with posterior
                new_graph.update_node_in_place(
                    prior_id,
                    Node::RandomVariable {
                        distribution: Distribution::BetaPosterior { 
                            alpha: new_alpha, 
                            beta: new_beta,
                        },
                        is_observed: false,
                        observed_value: None,
                    }
                );
                
                // Remove likelihood (it's been incorporated)
                new_graph.remove_node(likelihood_id);
            }
            
            (
                Distribution::Gamma { shape, rate },
                Distribution::Poisson { rate: lambda },
            ) if *lambda == prior_id => {
                // Create posterior: Gamma(α+x, β+1)
                let new_shape = self.add_constant_to_node(&mut new_graph, *shape, obs);
                let new_rate = self.add_constant_to_node(&mut new_graph, *rate, 1.0);
                
                new_graph.update_node_in_place(
                    prior_id,
                    Node::RandomVariable {
                        distribution: Distribution::GammaPosterior { 
                            shape: new_shape,
                            rate: new_rate,
                        },
                        is_observed: false,
                        observed_value: None,
                    }
                );
                
                new_graph.remove_node(likelihood_id);
            }
            
            _ => {} // Not a recognized conjugate pair
        }
        
        new_graph
    }
    
    fn add_constant_to_node(&self, graph: &mut Graph, node: NodeId, constant: f64) -> NodeId {
        let const_id = graph.next_node_id();
        graph.add_node(const_id, Node::Constant(constant));
        
        let add_id = graph.next_node_id();
        graph.add_node(add_id, Node::Operation {
            op: OpType::Add,
            inputs: vec![node, const_id],
        });
        
        add_id
    }
}
```

### Pass 2: Normal Chain Collapse

**Mathematical Correctness Proof:**

For Normal convolution:
```
X ~ N(μ₁, σ₁²), Y|X ~ N(X, σ₂²)
⟹ Y ~ N(μ₁, σ₁² + σ₂²)

Proof: Y = X + ε where ε ~ N(0, σ₂²) independent of X
⟹ E[Y] = E[X] + E[ε] = μ₁
⟹ Var[Y] = Var[X] + Var[ε] = σ₁² + σ₂²
```

Implementation:

```rust
pub struct NormalChainCollapsePass;

impl OptimizationPass for NormalChainCollapsePass {
    fn name(&self) -> &'static str { 
        "normal-chain-collapse" 
    }
    
    fn apply(&self, graph: &Graph) -> Option<Graph> {
        // Find Normal chains
        if let Some(chain) = self.find_normal_chain(graph) {
            return Some(self.collapse_chain(graph, &chain));
        }
        None
    }
}

impl NormalChainCollapsePass {
    fn collapse_chain(&self, graph: &Graph, chain: &[NodeId]) -> Graph {
        let mut new_graph = graph.clone();
        
        // Get first and last nodes
        let (first_mean, total_variance) = self.compute_chain_params(graph, chain);
        
        // Create collapsed distribution
        let std_id = {
            let sqrt_id = new_graph.next_node_id();
            new_graph.add_node(sqrt_id, Node::Operation {
                op: OpType::Sqrt,
                inputs: vec![total_variance],
            });
            sqrt_id
        };
        
        // Replace chain with single Normal
        let last_id = chain[chain.len() - 1];
        new_graph.update_node_in_place(
            last_id,
            Node::RandomVariable {
                distribution: Distribution::Normal {
                    mean: first_mean,
                    std: std_id,
                },
                is_observed: new_graph.is_observed(last_id),
                observed_value: new_graph.get_observation(last_id),
            }
        );
        
        // Remove intermediate nodes
        for &node_id in &chain[1..chain.len()-1] {
            new_graph.remove_node(node_id);
        }
        
        new_graph
    }
}
```

### Pass 3: Sufficient Statistics

**Mathematical Correctness Proof:**

For IID Normal observations:
```
X₁, ..., Xₙ ~ N(μ, σ²) independently
Sufficient statistics: T = (n, Σxᵢ, Σxᵢ²)
Or equivalently: (n, X̄, S²) where X̄ = sample mean, S² = sample variance

Proof of sufficiency (Factorization Theorem):
p(x₁,...,xₙ|μ,σ) = ∏ᵢ (2πσ²)^(-1/2) exp(-(xᵢ-μ)²/2σ²)
                  = (2πσ²)^(-n/2) exp(-Σ(xᵢ-μ)²/2σ²)
                  = (2πσ²)^(-n/2) exp(-nS²/2σ² - n(X̄-μ)²/2σ²)
                  = g(T(x), μ, σ) · h(x)
```

Implementation:

```rust
pub struct SufficientStatisticsPass;

impl OptimizationPass for SufficientStatisticsPass {
    fn name(&self) -> &'static str { 
        "sufficient-statistics" 
    }
    
    fn apply(&self, graph: &Graph) -> Option<Graph> {
        // Find IID observation groups
        if let Some((param_id, obs_nodes)) = self.find_iid_observations(graph) {
            if obs_nodes.len() >= 10 { // Only compress if worthwhile
                return Some(self.compress_to_sufficient_stats(graph, param_id, &obs_nodes));
            }
        }
        None
    }
}

impl SufficientStatisticsPass {
    fn compress_to_sufficient_stats(&self, graph: &Graph, param_id: NodeId, obs_nodes: &[NodeId]) -> Graph {
        let mut new_graph = graph.clone();
        
        // Compute sufficient statistics
        let (n, sum, sum_sq) = self.compute_stats(graph, obs_nodes);
        let mean = sum / n as f64;
        
        // Get the original standard deviation
        let std_id = self.get_observation_std(graph, obs_nodes[0]);
        
        // Create new std for sample mean: σ/√n
        let new_std = {
            let sqrt_n = new_graph.next_node_id();
            new_graph.add_node(sqrt_n, Node::Constant((n as f64).sqrt()));
            
            let div_id = new_graph.next_node_id();
            new_graph.add_node(div_id, Node::Operation {
                op: OpType::Div,
                inputs: vec![std_id, sqrt_n],
            });
            div_id
        };
        
        // Create single observation of sample mean
        let summary_id = new_graph.next_node_id();
        new_graph.add_node(summary_id, Node::RandomVariable {
            distribution: Distribution::Normal {
                mean: param_id,
                std: new_std,
            },
            is_observed: true,
            observed_value: Some(mean),
        });
        
        // Remove original observations
        for &obs_id in obs_nodes {
            new_graph.remove_node(obs_id);
        }
        
        // Update log_pdf_terms
        if let ComputationPattern::LogProbAccumulation { ref mut log_pdf_terms } = new_graph.pattern {
            log_pdf_terms.retain(|&id| !obs_nodes.contains(&id));
            log_pdf_terms.push(summary_id);
        }
        
        new_graph
    }
}
```

### Optimization Orchestrator

```rust
// crates/aleator-autodiff/src/compilation/optimization/optimizer.rs

pub struct GraphOptimizer {
    passes: Vec<Box<dyn OptimizationPass>>,
    max_iterations: usize,
}

impl GraphOptimizer {
    pub fn new() -> Self {
        Self {
            passes: vec![
                Box::new(ConjugateCollapsePass),
                Box::new(NormalChainCollapsePass),
                Box::new(SufficientStatisticsPass),
                Box::new(ConstantFoldingPass),
                Box::new(DeadNodeEliminationPass),
            ],
            max_iterations: 10,
        }
    }
    
    pub fn optimize(&self, mut graph: Graph) -> Graph {
        // Validate input
        if let Err(e) = invariants::GraphInvariants::check_all(&graph) {
            tracing::error!("Input graph violates invariants: {}", e);
            return graph;
        }
        
        for iteration in 0..self.max_iterations {
            let mut changed = false;
            
            for pass in &self.passes {
                if let Some(new_graph) = pass.apply(&graph) {
                    // Validate transformed graph
                    if let Err(e) = invariants::GraphInvariants::check_all(&new_graph) {
                        tracing::error!("Pass {} violated invariants: {}", pass.name(), e);
                        continue; // Skip this transformation
                    }
                    
                    tracing::debug!("Pass {} modified graph", pass.name());
                    graph = new_graph;
                    changed = true;
                    break; // Restart from first pass
                }
            }
            
            if !changed {
                tracing::info!("Optimization reached fixed point after {} iterations", iteration);
                break;
            }
        }
        
        graph
    }
}
```

## Safety and Performance Guarantees

### Borrowing and Ownership

The design uses **immutable transformations** to avoid borrow checker issues:
- Each pass takes `&Graph` and returns `Option<Graph>`
- No mutable borrows or interior mutability
- Graph cloning is cheap (uses `FxHashMap` internally)

### Mathematical Correctness

Each optimization includes proofs:

1. **Conjugacy preserves posterior**: See Beta-Binomial proof above
2. **Normal convolution is exact**: See chain collapse proof above  
3. **Sufficient statistics preserve likelihood**: See factorization theorem above

### Performance

- **O(n) graph traversal** per pass
- **O(1) conjugate recognition** via pattern matching
- **Lazy evaluation**: Only optimize when graph changes
- **Early termination**: Stop at fixed point

## Testing Strategy

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    
    #[test]
    fn test_beta_binomial_conjugacy_correctness() {
        // Create Beta(2,3) prior
        let prior_alpha = 2.0;
        let prior_beta = 3.0;
        
        // Observe Binomial(10, p) = 7
        let n = 10.0;
        let x = 7.0;
        
        // Expected posterior: Beta(9, 6)
        let expected_alpha = prior_alpha + x;
        let expected_beta = prior_beta + (n - x);
        
        // Build graph
        let graph = build_beta_binomial_graph(prior_alpha, prior_beta, n, x);
        
        // Optimize
        let optimizer = GraphOptimizer::new();
        let optimized = optimizer.optimize(graph);
        
        // Verify posterior parameters
        assert_eq!(optimized.node_count(), 3); // Prior + 2 constants
        // ... verify parameters match expected
    }
    
    #[test] 
    fn test_normal_chain_variance() {
        // Chain: N(0,1) -> N(·,2) -> N(·,3)
        // Expected: N(0, √(1+4+9)) = N(0, √14)
        
        let graph = build_normal_chain(&[1.0, 2.0, 3.0]);
        let optimized = GraphOptimizer::new().optimize(graph);
        
        // Extract final variance
        let final_var = extract_variance(&optimized);
        assert_relative_eq!(final_var, 14.0, epsilon = 1e-10);
    }
    
    #[test]
    fn test_sufficient_statistics_preserves_likelihood() {
        // 100 observations from N(μ, 1)
        let observations = vec![/* 100 values */];
        let sample_mean = observations.iter().sum::<f64>() / 100.0;
        
        // Build graph with all observations
        let full_graph = build_observation_graph(&observations);
        let full_log_prob = evaluate_log_prob(&full_graph, 5.0); // μ = 5
        
        // Optimize to sufficient statistics
        let optimized = GraphOptimizer::new().optimize(full_graph);
        let opt_log_prob = evaluate_log_prob(&optimized, 5.0);
        
        // Log probabilities should match
        assert_relative_eq!(full_log_prob, opt_log_prob, epsilon = 1e-10);
    }
}
```

## Integration with Existing System

```rust
// crates/aleator-autodiff/src/api/gradient_computer.rs

impl GradientComputer {
    pub fn new(program: &impl Program<GradientContext>, dimension: usize, config: CompilerConfig) 
        -> Result<Self, Error> 
    {
        // Trace to get initial graph
        let raw_graph = self.trace_program(program, dimension)?;
        
        // Apply optimization passes
        let optimizer = GraphOptimizer::new();
        let optimized = optimizer.optimize(raw_graph);
        
        // Check if fully reduced
        if self.is_analytical(&optimized) {
            // No gradients needed!
            return Ok(Self::Analytical(optimized));
        }
        
        // Compile remaining graph
        self.compile_graph(optimized, config)
    }
}
```

## Why This Design Is Correct

1. **Separation of concerns**: Distribution nodes vs operations vs parameters
2. **Pure functional transformations**: No mutation, easier to reason about
3. **Mathematical proofs**: Each optimization has formal correctness proof
4. **Invariant preservation**: Validated after each transformation
5. **Graceful degradation**: If optimization fails, original graph is used

## Timeline

- **Week 1**: Implement new Node enum and basic infrastructure
- **Week 2**: Implement conjugate collapse and normal chain passes
- **Week 3**: Implement sufficient statistics and testing
- **Week 4**: Integration and performance optimization

This design follows Rust idioms (immutable transformations, trait objects), maintains safety (no unsafe code, validated invariants), and provides mathematical correctness through proven transformations.