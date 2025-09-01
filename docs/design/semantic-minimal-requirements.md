## Minimal Mathematical Foundation for Probabilistic Programming with Counterfactuals

### 1. Core Mathematical Objects

```
Four fundamental mappings:

1. R: Label → Value                    (Persistent randomness)
2. I: Label ⇀ Value                    (Interventions - partial map)
3. P: (R, I) → ℝ                       (Probability density)
4. G: (R, I, Label) → ℝ                (Gradient mapping)

The key insight: R persists across worlds, I defines the world
```

### 2. Required Properties

```
Property 1 (Randomness Persistence):
  R remains fixed across all evaluations (factual and counterfactual)

Property 2 (Intervention Priority):
  eval(ℓ) = I(ℓ) if ℓ ∈ dom(I), else R(ℓ)

Property 3 (Probability Factorization):
  P(R, I) = Π_{ℓ ∉ dom(I)} P(R(ℓ)) × Π observations

Property 4 (Gradient Computability):
  For continuous ℓ ∉ dom(I): G(R, I, ℓ) = ∂P(R, I)/∂R(ℓ)

Property 5 (Counterfactual Consistency):
  CF(obs, I, query) uses same R constrained by obs, modified by I
```

### 3. Minimal Operational Semantics

```
State:
  σ = (R, I, P, G?)  where G is optional/lazy

Core Operations:

sample(ℓ, d):
  if ℓ ∈ dom(I): return I(ℓ)                    # Intervention
  if ℓ ∈ dom(R): return R(ℓ)                    # Cached
  R(ℓ) := draw(d); P *= d.density(R(ℓ))        # Fresh
  return R(ℓ)

observe(e, d):
  P *= d.density(e)

intervene(ℓ, v):
  I(ℓ) := v

counterfactual(obs, int, query):
  σ₁ = (R, ∅, 1, _)         # Start fresh
  exec(obs, σ₁)             # Condition R on observations
  σ₂ = (R, int, 1, _)       # Same R, add interventions
  return exec(query, σ₂)    # Evaluate under intervention
```

### 4. Key Abstractions

```
Abstraction 1: Evaluation Context
  A context is a pair (R, I) determining evaluation
  - Factual: I = ∅
  - Counterfactual: I ≠ ∅

Abstraction 2: Gradient Capability
  Must compute ∂P/∂R(ℓ) for ℓ ∉ dom(I)
  Implementation-agnostic (tape, closure, replay, etc.)

Abstraction 3: Execution Semantics
  Programs are functions: Context → (Value, Context')
  Counterfactuals compose executions with shared R
```

### 5. Minimal Type Structure for Rust

```rust
use std::collections::HashMap;
use std::any::Any;

// ============================================================================
// Core Types
// ============================================================================

/// Label for persistent randomness
#[derive(Clone, Hash, Eq, PartialEq)]
pub struct Label(pub &'static str);

/// Persistent randomness mapping
pub struct Randomness {
    values: HashMap<Label, Box<dyn Any>>,
}

/// Intervention mapping (defines counterfactual world)
pub struct Interventions {
    overrides: HashMap<Label, Box<dyn Any>>,
}

/// Abstract gradient capability
pub trait GradientCapability {
    /// Record a sampling operation
    fn record_sample(&mut self, label: Label, log_density: f64, log_grad: f64);

    /// Compute gradient w.r.t. a label
    fn gradient(&mut self, label: Label) -> f64;
}

/// Evaluation context (factual or counterfactual)
pub struct Context<G: GradientCapability> {
    randomness: Randomness,      // R: persistent
    interventions: Interventions, // I: defines world
    log_prob: f64,               // P: accumulated
    gradients: Option<G>,        // G: when needed
}

// ============================================================================
// Core Operations
// ============================================================================

impl<G: GradientCapability> Context<G> {
    /// Sample or intervene
    pub fn sample<T>(&mut self, label: Label, dist: impl Distribution<T>) -> T
    where
        T: Clone + 'static
    {
        // Check intervention first
        if let Some(v) = self.interventions.get::<T>(&label) {
            return v;
        }

        // Check cached randomness
        if let Some(v) = self.randomness.get::<T>(&label) {
            return v;
        }

        // Sample fresh
        let value = dist.sample();
        self.randomness.set(label.clone(), value.clone());
        let log_p = dist.log_prob(&value);
        self.log_prob += log_p;

        // Record for gradients if needed
        if let Some(grad) = &mut self.gradients {
            if let Some(log_grad) = dist.log_prob_grad(&value) {
                grad.record_sample(label, log_p, log_grad);
            }
        }

        value
    }

    /// Observe evidence
    pub fn observe<T>(&mut self, value: T, dist: impl Distribution<T>) {
        self.log_prob += dist.log_prob(&value);
    }

    /// Add intervention
    pub fn intervene<T: 'static>(&mut self, label: Label, value: T) {
        self.interventions.set(label, value);
    }

    /// Create counterfactual context (preserves R, clears I)
    pub fn fork_counterfactual(&self) -> Self {
        Context {
            randomness: self.randomness.clone(),  // Preserve R
            interventions: Interventions::new(),   // Clear I
            log_prob: 0.0,                        // Reset P
            gradients: None,                      // Reset G
        }
    }
}

// ============================================================================
// Program Execution
// ============================================================================

/// A probabilistic program
pub trait Program<T> {
    fn execute<G: GradientCapability>(&self, ctx: &mut Context<G>) -> T;
}

/// Counterfactual query
pub struct CounterfactualQuery<Obs, Int, Qry> {
    pub observation: Obs,
    pub intervention: Int,
    pub query: Qry,
}

impl<Obs, Int, Qry, T> CounterfactualQuery<Obs, Int, Qry>
where
    Obs: Program<()>,
    Int: Program<()>,
    Qry: Program<T>,
{
    pub fn execute<G: GradientCapability>(&self, ctx: &mut Context<G>) -> T {
        // Step 1: Condition on observations (updates R)
        self.observation.execute(ctx);

        // Step 2: Fork with interventions (preserves R, adds I)
        let mut cf_ctx = ctx.fork_counterfactual();
        self.intervention.execute(&mut cf_ctx);

        // Step 3: Evaluate query (uses R and I)
        self.query.execute(&mut cf_ctx)
    }
}

// ============================================================================
// Distribution Trait
// ============================================================================

pub trait Distribution<T> {
    fn sample(&self) -> T;
    fn log_prob(&self, value: &T) -> f64;
    fn log_prob_grad(&self, value: &T) -> Option<f64>;  // Only for continuous
}

// ============================================================================
// Helper Methods for Randomness and Interventions
// ============================================================================

impl Randomness {
    pub fn get<T: 'static>(&self, label: &Label) -> Option<T>
    where
        T: Clone
    {
        self.values.get(label)
            .and_then(|v| v.downcast_ref::<T>())
            .cloned()
    }

    pub fn set<T: 'static>(&mut self, label: Label, value: T) {
        self.values.insert(label, Box::new(value));
    }

    pub fn clone(&self) -> Self {
        // Deep clone all values
        todo!("Implementation depends on concrete types")
    }
}

impl Interventions {
    pub fn new() -> Self {
        Interventions { overrides: HashMap::new() }
    }

    pub fn get<T: 'static>(&self, label: &Label) -> Option<T>
    where
        T: Clone
    {
        self.overrides.get(label)
            .and_then(|v| v.downcast_ref::<T>())
            .cloned()
    }

    pub fn set<T: 'static>(&mut self, label: Label, value: T) {
        self.overrides.insert(label, Box::new(value));
    }
}
```

## Summary

This specification provides:

1. **Minimal objects**: Just R (randomness), I (interventions), P (probability), G (gradients)
2. **Clear semantics**: Interventions override randomness; randomness persists across worlds
3. **Abstract gradients**: Gradient computation is a capability, not a prescribed structure
4. **Counterfactual-first**: The design naturally supports both probabilistic and counterfactual inference
5. **Implementation flexibility**: Can use tapes, closures, replay, or any other strategy for gradients

The key insight is that counterfactuals are just **evaluation with shared randomness and local overrides**.
