# Next Steps: Simplifying Distribution Types

## Core Principle

Keep the `Distribution` enum simple - only fundamental mathematical distributions. No special types for posteriors or marginalizations.

## Step 1: Remove Posterior Distribution Variants

### What to Remove

```rust
// REMOVE these from Distribution enum:
BetaPosterior { alpha: NodeId, beta: NodeId }
GammaPosterior { shape: NodeId, rate: NodeId }  
NormalPosterior { mean: NodeId, precision: NodeId }
InverseGammaPosterior { shape: NodeId, scale: NodeId }
```

### Why

A Beta distribution with parameters (α+x, β+n-x) is just a Beta distribution. The fact that we computed these parameters via conjugacy is irrelevant to downstream code.

### Implementation

```rust
// In conjugate.rs, instead of:
Distribution::BetaPosterior { alpha: new_alpha, beta: new_beta }

// Just use:
Distribution::Beta { alpha: new_alpha, beta: new_beta }
```

No other code needs to change - anything that handles Beta distributions already works.

## Step 2: Remove Marginalized Distribution Variants

### What to Remove

```rust
// REMOVE these from Distribution enum:
BetaBinomial { x: NodeId, alpha: NodeId, beta: NodeId, n: NodeId }
GammaPoisson { x: NodeId, alpha: NodeId, beta: NodeId }
StudentTMarginal { x: NodeId, df: NodeId, loc: NodeId, scale_squared: NodeId }
```

### Why

These aren't distributions in our graph - they're **log-probability computations**. When we marginalize p ~ Beta(α,β) from Binomial(x|n,p), we get:

```
log P(x | α, β, n) = log B(x+α, n-x+β) - log B(α, β) + log C(n,x)
```

This is a scalar function of the hyperparameters (α, β) that we need gradients for.

### Implementation Using Existing Operations

```rust
impl LatentMarginalizationPass {
    /// Marginalize p ~ Beta(α,β) from x ~ Binomial(n,p)
    /// Result: log P(x | α, β, n) 
    fn marginalize_beta_binomial(
        &self, 
        graph: &mut Graph,
        prior_id: NodeId,     // Beta(α, β)
        likelihood_id: NodeId, // Binomial(x | n, p)
        x_value: f64,         // observed value
        n_node: NodeId,       // binomial n parameter
    ) -> NodeId {
        // Extract α, β from the Beta prior
        let (alpha, beta) = match graph.get_node(prior_id) {
            Some(Node::RandomVariable { 
                distribution: Distribution::Beta { alpha, beta }, .. 
            }) => (*alpha, *beta),
            _ => panic!("Expected Beta distribution"),
        };
        
        // Create constants for observed value
        let x = graph.next_node_id();
        graph.add_node(x, Node::Constant(x_value));
        
        // Compute log B(x+α, n-x+β)
        let x_plus_alpha = graph.next_node_id();
        graph.add_node(x_plus_alpha, Node::Operation {
            op: OpType::Add,
            inputs: vec![x, alpha],
        });
        
        let n_minus_x = graph.next_node_id();
        graph.add_node(n_minus_x, Node::Operation {
            op: OpType::Sub,
            inputs: vec![n_node, x],
        });
        
        let n_minus_x_plus_beta = graph.next_node_id();
        graph.add_node(n_minus_x_plus_beta, Node::Operation {
            op: OpType::Add,
            inputs: vec![n_minus_x, beta],
        });
        
        let log_beta_posterior = graph.next_node_id();
        graph.add_node(log_beta_posterior, Node::Operation {
            op: OpType::LogBeta,  // We need to add this OpType
            inputs: vec![x_plus_alpha, n_minus_x_plus_beta],
        });
        
        // Compute log B(α, β)
        let log_beta_prior = graph.next_node_id();
        graph.add_node(log_beta_prior, Node::Operation {
            op: OpType::LogBeta,
            inputs: vec![alpha, beta],
        });
        
        // Compute log C(n, x) - binomial coefficient
        let log_binom_coeff = graph.next_node_id();
        graph.add_node(log_binom_coeff, Node::Operation {
            op: OpType::LogBinomialCoeff,  // We need to add this OpType
            inputs: vec![n_node, x],
        });
        
        // Combine: log_beta_posterior - log_beta_prior + log_binom_coeff
        let diff = graph.next_node_id();
        graph.add_node(diff, Node::Operation {
            op: OpType::Sub,
            inputs: vec![log_beta_posterior, log_beta_prior],
        });
        
        let marginal_log_prob = graph.next_node_id();
        graph.add_node(marginal_log_prob, Node::Operation {
            op: OpType::Add,
            inputs: vec![diff, log_binom_coeff],
        });
        
        // Remove the prior and likelihood nodes
        graph.remove_node(prior_id);
        graph.remove_node(likelihood_id);
        
        marginal_log_prob
    }
}
```

## Step 3: Add Missing Mathematical Operations

We need a few special functions for marginalization:

```rust
pub enum OpType {
    // ... existing operations ...
    
    // Special functions for marginalization
    /// Log beta function: log B(a,b) = log Γ(a) + log Γ(b) - log Γ(a+b)
    LogBeta,
    
    /// Log binomial coefficient: log C(n,k) = log(n!/(k!(n-k)!))
    LogBinomialCoeff,
    
    // Already have LogGamma, which we need
}
```

These have well-defined gradients:
- `∂/∂a log B(a,b) = ψ(a) - ψ(a+b)` where ψ is digamma
- `∂/∂b log B(a,b) = ψ(b) - ψ(a+b)`

## Step 4: Alternative - Direct Marginal Operations

If computing marginals with basic operations becomes too complex, add specific marginal operations:

```rust
pub enum OpType {
    // ... existing operations ...
    
    /// Marginal log-probability after integrating out Beta from Binomial
    /// Inputs: [x, alpha, beta, n]
    /// Output: log P(x | alpha, beta, n) after marginalizing p
    BetaBinomialMarginalLogProb,
    
    /// Marginal log-probability after integrating out Gamma from Poisson  
    /// Inputs: [x, alpha, beta]
    /// Output: log P(x | alpha, beta) after marginalizing lambda
    GammaPoissonMarginalLogProb,
}
```

But prefer the decomposed approach (Step 2) because:
1. Fewer operations to implement and test
2. Reuses existing gradient implementations
3. More composable
4. CSE can optimize redundant computations

## Summary

1. **Remove all `*Posterior` variants** - they're just regular distributions with updated parameters
2. **Remove all marginalized distribution variants** - they're log-probability computations, not distributions
3. **Compute marginals using basic operations** - log-beta, log-gamma, arithmetic
4. **Result of marginalization**: A scalar log-probability that depends on hyperparameters (not a constant!)

This keeps our `Distribution` enum focused on fundamental mathematical distributions, while marginalization becomes a graph transformation that produces ordinary operations.