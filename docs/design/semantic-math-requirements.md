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
