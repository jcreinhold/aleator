# Code Organization Proposal: Screamingly Obvious Structure

## Current Problem
- Marginalization logic spread across multiple files at different levels
- Not obvious where to find/add functionality
- Developers have to hunt through `discrete_analysis.rs`, `marginalization.rs`, etc.

## Proposed Structure: Self-Contained Optimization Modules

Each optimization should be a self-contained module with all its logic in one place:

```
compilation/optimization/
├── passes/
│   ├── marginalization/               # Everything about marginalizing discrete variables
│   │   ├── mod.rs                    # Public interface: MarginalizationPass
│   │   ├── analyzer.rs               # Find discrete variables and patterns
│   │   ├── strategy.rs               # Decide how to marginalize (analytical/enumerate/fail)
│   │   ├── transforms.rs             # Apply the actual transformations
│   │   └── patterns.rs               # Conjugate pattern definitions
│   │
│   ├── conjugate_collapse/           # Everything about conjugate prior-posterior pairs
│   │   ├── mod.rs                    # Public interface: ConjugateCollapsePass
│   │   ├── patterns.rs               # Beta-Binomial, Gamma-Poisson, etc.
│   │   └── transforms.rs             # Update parameters, remove likelihood
│   │
│   ├── sufficient_statistics/        # Everything about IID observation compression
│   │   ├── mod.rs                    # Public interface: SufficientStatisticsPass
│   │   ├── detector.rs               # Find IID observation groups
│   │   ├── compressor.rs             # Compress to summary statistics
│   │   └── batch_ops.rs              # Generate batch OpTypes
│   │
│   ├── algebraic_simplification/     # Everything about algebraic rewrites
│   │   ├── mod.rs                    # Public interface: AlgebraicSimplificationPass
│   │   ├── patterns.rs               # x+0→x, x*1→x, exp(log(x))→x, etc.
│   │   └── rewriter.rs               # Apply rewrites
│   │
│   ├── constant_folding.rs           # Simple enough to be single file
│   ├── dead_code_elimination.rs      # Simple enough to be single file
│   └── normal_chain_collapse.rs      # Simple enough to be single file
│
├── graph_optimizer.rs                 # Orchestrates all passes
└── mod.rs                            # Clean exports
```

## Benefits of This Structure

### 1. Screamingly Obvious
- Looking for marginalization? → `passes/marginalization/`
- Looking for conjugate stuff? → `passes/conjugate_collapse/`
- Looking for sufficient stats? → `passes/sufficient_statistics/`

### 2. Self-Contained
Each directory contains EVERYTHING about that optimization:
- Detection logic
- Pattern matching
- Transformation logic
- Tests

### 3. Easy to Add New Optimizations
Create a new directory with the same structure:
```
passes/new_optimization/
├── mod.rs       # Implement OptimizationPass trait
├── detector.rs  # Find opportunities
└── transform.rs # Apply optimization
```

### 4. Easy to Test
Each module can have its own test submodule:
```rust
// passes/marginalization/mod.rs
#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_beta_binomial_marginalization() { ... }
    
    #[test]
    fn test_enumeration_strategy() { ... }
}
```

## Example: Marginalization Module

```rust
// passes/marginalization/mod.rs

mod analyzer;
mod strategy;
mod transforms;
mod patterns;

use analyzer::DiscreteVariableAnalyzer;
use strategy::{MarginalizationStrategy, classify_marginalization};
use transforms::apply_marginalization;

/// Pass that marginalizes discrete variables to enable HMC/NUTS.
/// 
/// This is the ONLY public interface. All marginalization logic lives here.
pub struct MarginalizationPass;

impl OptimizationPass for MarginalizationPass {
    fn name(&self) -> &'static str {
        "marginalize-discrete-variables"
    }
    
    fn apply(&self, graph: &Graph) -> Option<Graph> {
        // All logic is in this module - no hunting required
        let discrete_vars = analyzer::find_discrete_variables(graph);
        if discrete_vars.is_empty() {
            return None;
        }
        
        let mut new_graph = graph.clone();
        let mut changed = false;
        
        for var in discrete_vars {
            let strategy = strategy::classify_marginalization(&new_graph, var);
            if transforms::apply_marginalization(&mut new_graph, var, strategy) {
                changed = true;
            }
        }
        
        if changed { Some(new_graph) } else { None }
    }
}
```

```rust
// passes/marginalization/analyzer.rs

/// Finds all discrete variables in the graph.
/// This is INTERNAL to the marginalization pass.
pub(super) fn find_discrete_variables(graph: &Graph) -> Vec<DiscreteVariable> {
    // All discrete detection logic here
}
```

```rust
// passes/marginalization/strategy.rs

/// Determines how to marginalize a discrete variable.
pub(super) enum MarginalizationStrategy {
    Analytical(OpType),  // Use analytical form
    Enumerate,           // Sum over support
    CannotMarginalize,   // Give up
}

pub(super) fn classify_marginalization(graph: &Graph, var: DiscreteVariable) -> MarginalizationStrategy {
    // All strategy logic here
}
```

## Migration Plan

### Phase 0.5: Reorganize Before Cleanup

1. **Create new structure**:
   ```bash
   mkdir -p passes/marginalization
   mkdir -p passes/conjugate_collapse  
   mkdir -p passes/sufficient_statistics
   ```

2. **Move and rename**:
   ```bash
   # Marginalization
   mv discrete_analysis.rs passes/marginalization/analyzer.rs
   mv marginalization.rs passes/marginalization/transforms.rs
   
   # Conjugate (already exists as passes/conjugate.rs)
   mv passes/conjugate.rs passes/conjugate_collapse/mod.rs
   
   # Sufficient stats (already exists)
   mv passes/sufficient_stats.rs passes/sufficient_statistics/mod.rs
   ```

3. **Update imports**:
   Each module is now self-contained with clear internal structure.

## Alternative: Function-Based Naming

If you prefer even MORE obvious naming at the file level:

```
optimization/
├── marginalize_discrete_variables.rs    # THE place for discrete marginalization
├── collapse_conjugate_priors.rs         # THE place for conjugate patterns
├── compress_sufficient_statistics.rs    # THE place for IID compression
├── simplify_algebraic_expressions.rs    # THE place for algebraic rewrites
├── fold_constants.rs                    # THE place for constant folding
├── eliminate_dead_code.rs               # THE place for dead code removal
└── optimizer.rs                          # Orchestrates everything
```

This is even more explicit - the filename tells you EXACTLY what it does.

## Recommendation

I recommend the **self-contained module approach** because:
1. Related logic stays together
2. Internal complexity is hidden
3. Public interface is minimal
4. Directory name = functionality name
5. Easy to find, easy to extend, easy to test

The key principle: **The path IS the documentation**. 
- `passes/marginalization/` - I marginalize discrete variables
- `passes/conjugate_collapse/` - I collapse conjugate prior-posterior pairs
- `passes/sufficient_statistics/` - I compress IID observations

No guessing. No hunting. Screamingly obvious.