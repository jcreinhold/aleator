## Two-Phase Operational Semantics

### Phase 1: Probabilistic Inference

#### 1.1 Syntax

```
Labels:
  ℓ ∈ Label                       (randomness labels)

Values:
  v ∈ Val                         (concrete values)

Variables:
  x, y, z ∈ Var                   (program variables)

Expressions:
  e ::= v                         (value)
      | x                         (variable)
      | λx.e                      (abstraction)
      | e₁ e₂                     (application)
      | let x = e₁ in e₂          (sequencing)
      | sample(ℓ, d)              (labeled sampling)
      | observe(e₁ = e₂)          (conditioning)
      | if e then e₁ else e₂      (conditional)
```

#### 1.2 Semantic Domain

```
State:
  σ ∈ Σ = Rand × Env × Weight

where:
  Rand = Label ⇀ Val             (sampled randomness - partial map)
  Env = Var ⇀ Val                (variable bindings - partial map)
  Weight = ℝ                     (observation weight)
```

#### 1.3 Operational Rules

**Variable Lookup**

```
         x ∈ dom(σ.env)    σ.env(x) = v
         ────────────────────────────────────
         ⟨x, σ⟩ → ⟨v, σ⟩
```

**Labeled Sampling (Key Rule)**

```
         ℓ ∉ dom(σ.rand)    v ~ d
         σ' = σ[rand(ℓ) := v]
         ────────────────────────────────────
         ⟨sample(ℓ, d), σ⟩ → ⟨v, σ'⟩
```

```
         ℓ ∈ dom(σ.rand)    σ.rand(ℓ) = v
         ────────────────────────────────────
         ⟨sample(ℓ, d), σ⟩ → ⟨v, σ⟩
```

**Observation**

```
         ⟨e₁, σ⟩ →* ⟨v₁, σ₁⟩    ⟨e₂, σ₁⟩ →* ⟨v₂, σ₂⟩
         v₁ = v₂    w = likelihood(v₁ | σ₂.rand)
         ────────────────────────────────────────────────
         ⟨observe(e₁ = e₂), σ⟩ → ⟨(), σ₂[weight := σ₂.weight × w]⟩
```

**Let Binding**

```
         ⟨e₁, σ⟩ →* ⟨v₁, σ₁⟩
         ⟨e₂, σ₁[env(x) := v₁]⟩ →* ⟨v₂, σ₂⟩
         ────────────────────────────────────────
         ⟨let x = e₁ in e₂, σ⟩ → ⟨v₂, σ₂[env := σ₂.env \ x]⟩
```

#### 1.4 Query Evaluation

```
⟨E[e | e_obs], σ₀⟩ =
    let states = [σᵢ | ⟨e_obs, σ₀⟩ →* ⟨true, σᵢ⟩]
    let values = [vᵢ | σᵢ ∈ states, ⟨e, σᵢ⟩ →* ⟨vᵢ, _⟩]
    in Σᵢ(vᵢ × σᵢ.weight) / Σᵢ(σᵢ.weight)
```

### Phase 2: Counterfactual Inference (Extends Phase 1)

#### 2.1 Syntax Extensions

```
Expressions:
  e ::= ... (all from Phase 1)
      | do(x₁ = v₁, ..., xₙ = vₙ) in e    (intervention)
      | cf(e_obs, e_int, e_query)          (counterfactual query)
```

#### 2.2 Semantic Domain (Unchanged!)

```
State:
  σ ∈ Σ = Rand × Env × Weight    (same as Phase 1)
```

#### 2.3 New Operational Rules

**Intervention**

```
         σ' = σ[env(x₁) := v₁, ..., env(xₙ) := vₙ]
         ⟨e, σ'⟩ →* ⟨v, σ''⟩
         ────────────────────────────────────────────
         ⟨do(x₁ = v₁, ..., xₙ = vₙ) in e, σ⟩ → ⟨v, σ''[env := σ.env]⟩
```

**Counterfactual Query**

```
         // Step 1: Abduction - condition on observations
         ⟨e_obs, σ₀⟩ →* ⟨true, σ_obs⟩

         // Step 2: Action - apply intervention with SAME randomness
         σ_int = σ_obs[env := σ₀.env, weight := 1]
         ⟨e_int, σ_int⟩ →* ⟨_, σ_mod⟩

         // Step 3: Prediction - evaluate query
         ⟨e_query, σ_mod⟩ →* ⟨v, σ_final⟩
         ────────────────────────────────────────────
         ⟨cf(e_obs, e_int, e_query), σ₀⟩ → ⟨v, σ_final⟩
```

#### 2.4 Derived Forms

```
// Standard Pearl counterfactual notation
Y_x ≜ cf(true, do(X = x) in Y, Y)

// Effect of treatment on treated
ETT ≜ E[cf(X = 1, do(X = 1) in Y, Y) -
         cf(X = 1, do(X = 0) in Y, Y)]

// Natural direct effect
NDE ≜ E[cf(true, do(X = x') in Y, Y) -
         cf(true, do(X = x) in Y, Y)]
```

### Key Properties

#### Preserved Across Both Phases

**Property 1 (Randomness Persistence)**

```
If ℓ ∈ dom(σ.rand) before evaluation,
then σ.rand(ℓ) remains unchanged during evaluation
```

**Property 2 (Sampling Determinism)**

```
Given fixed σ.rand, evaluation is deterministic
```

#### New in Phase 2

**Property 3 (Intervention Consistency)**

```
do(X = x) in X ≡ x
```

**Property 4 (Null Intervention)**

```
do() in e ≡ e
```

**Property 5 (Counterfactual Consistency)**

```
cf(true, do() in e, e) ≡ e
```

### Why This Design Works

#### Minimal Core

The entire system rests on just two key ideas:

1. **Labeled sampling**: `sample(ℓ, d)` with persistent labels
2. **Environment override**: `do(x = v)` modifies bindings

#### Natural Extension

Phase 2 adds only:

- One new expression form (`do`)
- One new compound operation (`cf`)
- Zero changes to state representation
- Zero changes to existing rules

#### Implementation Flexibility

This semantics permits multiple implementation strategies:

- **Forward sampling**: Generate fresh `Rand` for each run
- **MCMC**: Modify specific labels in `Rand`
- **Importance sampling**: Track weights through observations
- **Variational inference**: Optimize over `Rand` distributions

### Example: Causal Model Encoding

Without any built-in notion of structural equations or graphs:

```
// Phase 1: Probabilistic model
let model = λ().
  let ux = sample("ux", Normal(0, 1)) in
  let x = ux in
  let uy = sample("uy", Normal(0, 1)) in
  let y = x + uy in
  let uz = sample("uz", Uniform(0, 1)) in
  let z = y * uz in
  (x, y, z)

// Phase 2: Counterfactual query
let att = cf(
  let (x,y,z) = model() in x = 1,     // observe X = 1
  do(x = 0) in model(),                // intervene X := 0
  let (_,y,_) = model() in y           // query Y
)
```

The model naturally encodes causal relationships through the program structure, without requiring an explicit graph. The labeled randomness ensures consistency across counterfactual worlds.

### The Essential Insight

This formulation shows that counterfactual inference requires only:

1. **Persistent randomness** (via labels)
2. **Value override** (via intervention)
3. **The same program** evaluated multiple times

Everything else—graphs, structural equations, exogenous/endogenous distinctions—are useful organizing principles but not fundamental to the semantics.

---

## Complete Operational Semantics for Probabilistic Counterfactual Inference

### 1. Syntax

```
Variables:
  x, y, z ∈ Var           (endogenous variables)
  u ∈ UVar                (exogenous variables)

Values:
  v ∈ Val                 (concrete values)

Regimes:
  a, b ∈ Regime = P(Var × Val)    (intervention sets)
  ∅                               (empty intervention)
  {x₁ = v₁, ..., xₙ = vₙ}          (concrete intervention)

Expressions:
  e ::= v                          (value)
      | x                          (variable)
      | x(a)                       (counterfactual variable)
      | u                          (exogenous variable)
      | f(e₁,...,eₙ)               (deterministic function)
      | e₁ ⊕ e₂                    (arithmetic operations)
      | if e then e₁ else e₂       (conditional)
      | let x = e₁ in e₂           (let binding)
      | sample(d)                  (sample from distribution)
      | observe(e₁ = e₂)           (conditioning)

Programs:
  P ::= model M where Q            (model with query)

Models:
  M ::= {x₁ := φ₁, ..., xₙ := φₙ}  (structural equations)

Mechanisms:
  φ ::= f(pa, u)                   (structural function)
      where pa ⊆ Var, u ∈ UVar

Queries:
  Q ::= E[e]                       (expectation)
      | P(e₁ | e₂)                 (conditional probability)
      | e                          (direct evaluation)
```

### 2. Semantic Domains

```
State:
  σ ∈ Σ = Exog × Endog × Graph × Weight

where:
  Exog = UVar → Val               (exogenous assignment)
  Endog = (Var × Regime) → Val    (counterfactual values)
  Graph = Var → P(Var)            (causal structure)
  Weight = ℝ                      (probability weight for conditioning)

Evaluation Context:
  K ::= U | M | (σ, M)
  where:
    U : UVar → Distribution        (exogenous distributions)
    M : Model                      (structural equations)

Measure:
  μ ∈ Measure(A) = (A → ℝ₊) with appropriate σ-algebra
```

### 3. Operational Semantics Rules

#### 3.1 Model Initialization

```
                    U ⊢ uᵢ ~ dᵢ for all uᵢ ∈ dom(U)
         ───────────────────────────────────────────────────
         ⟨model M where Q, ∅⟩ → ⟨Q, (λu.vᵤ, ∅, G(M), 1)⟩

where G(M) extracts the causal graph from structural equations
```

#### 3.2 Counterfactual Evaluation

```
         x ∉ dom(a)    φₓ = f(pa, u) ∈ M
         σ.endog ⊢ ∀y ∈ pa : y(a) ↓ vᵧ    σ.exog(u) = vᵤ
         ─────────────────────────────────────────────────
         ⟨x(a), (σ, M)⟩ → ⟨f(v_pa, vᵤ), (σ', M)⟩

where σ' = σ[endog ↦ σ.endog[(x,a) ↦ f(v_pa, vᵤ)]]
```

```
         x ∈ dom(a)    a(x) = v
         ────────────────────────
         ⟨x(a), (σ, M)⟩ → ⟨v, (σ', M)⟩

where σ' = σ[endog ↦ σ.endog[(x,a) ↦ v]]
```

#### 3.3 Factual Variable (Empty Regime)

```
         ────────────────────
         ⟨x, (σ, M)⟩ → ⟨x(∅), (σ, M)⟩
```

#### 3.4 Exogenous Sampling

```
         σ.exog(u) undefined
         ──────────────────────────────────
         ⟨u, (σ, M)⟩ → ⟨v, (σ', M)⟩

where v ~ P(u) and σ' = σ[exog ↦ σ.exog[u ↦ v]]
```

#### 3.5 Conditioning (Observe)

```
         ⟨e₁, (σ, M)⟩ →* ⟨v₁, (σ₁, M)⟩
         ⟨e₂, (σ₁, M)⟩ →* ⟨v₂, (σ₂, M)⟩
         v₁ = v₂
         ─────────────────────────────────────
         ⟨observe(e₁ = e₂), (σ, M)⟩ → ⟨(), (σ'', M)⟩

where σ'' = σ₂[weight ↦ σ₂.weight × ℙ(e₁ = v₁ | σ.exog)]
```

```
         v₁ ≠ v₂
         ─────────────────────────────────────
         ⟨observe(e₁ = e₂), (σ, M)⟩ → ⟨⊥, (σ[weight ↦ 0], M)⟩
```

#### 3.6 Deterministic Operations

```
         ⟨e₁, (σ, M)⟩ →* ⟨v₁, (σ₁, M)⟩
         ...
         ⟨eₙ, (σₙ₋₁, M)⟩ →* ⟨vₙ, (σₙ, M)⟩
         ─────────────────────────────────────
         ⟨f(e₁,...,eₙ), (σ, M)⟩ → ⟨f(v₁,...,vₙ), (σₙ, M)⟩
```

#### 3.7 Let Binding

```
         ⟨e₁, (σ, M)⟩ →* ⟨v₁, (σ₁, M)⟩
         ⟨e₂[x ↦ v₁], (σ₁, M)⟩ →* ⟨v₂, (σ₂, M)⟩
         ─────────────────────────────────────────
         ⟨let x = e₁ in e₂, (σ, M)⟩ → ⟨v₂, (σ₂, M)⟩
```

### 4. Query Evaluation

#### 4.1 Expectation

```
         σᵢ ~ P(Σ)    ⟨e, (σᵢ, M)⟩ →* ⟨vᵢ, (σᵢ', M)⟩
         ─────────────────────────────────────────────
         ⟨E[e], M⟩ → Σᵢ (vᵢ × σᵢ'.weight) / Σᵢ σᵢ'.weight
```

#### 4.2 Conditional Probability

```
         ⟨P(e₁ | e₂), M⟩ → E[𝟙_{e₁} | e₂]
```

where evaluation conditions on e₂ being true via observe

### 5. Abduction Semantics

For conditioning on observations:

```
         ⟨e_obs, (σ, M)⟩ →* ⟨true, (σ', M)⟩
         ─────────────────────────────────────
         P(U | e_obs) ∝ σ'.weight × P(σ'.exog)
```

### 6. Core Properties

#### 6.1 Consistency

```
∀x ∈ Var : x = x(∅)
```

#### 6.2 Effectiveness

```
∀x ∈ Var, v ∈ Val : x({x = v}) = v
```

#### 6.3 Composition

```
If a ∩ b = ∅ and no path from vars(b) to vars(a):
  x(a ∪ b) = x(a)(b)
```

#### 6.4 Recursiveness

```
x(a) = f_x(pa_x(a), u_x) where x ∉ a
```

#### 6.5 Exogenous Invariance

```
∀a,b ∈ Regime, u ∈ UVar :
  ⟨u, (σ, M)⟩ in context of x(a) yields same value as in context of x(b)
```

### 7. Derived Operations

#### 7.1 Do-Operator

```
do(x = v) in e ≜ let _ = x({x = v}) in e[x ↦ x({x = v})]
```

#### 7.2 Natural Direct Effect

```
NDE(x→y)(v,v') ≜ y({x = v'}) - y({x = v})
```

#### 7.3 Effect of Treatment on Treated

```
ETT ≜ E[y({x = 1}) - y({x = 0}) | x = 1]
```

### 8. Type System (Optional but Recommended)

```
Γ ⊢ e : τ

τ ::= Real | Bool | τ₁ → τ₂ | Dist(τ) | CF(τ)

─────────────
Γ ⊢ v : Real

Γ(x) = τ
─────────────
Γ ⊢ x : τ

Γ ⊢ x : τ
─────────────────
Γ ⊢ x(a) : CF(τ)

Γ ⊢ e₁ : τ    Γ, x:τ ⊢ e₂ : τ'
───────────────────────────────
Γ ⊢ let x = e₁ in e₂ : τ'
```

### 9. Algorithmic Interpretation

For implementation, the operational semantics suggests:

1. **Forward Sampling**: Evaluate with σ.weight = 1, ignore observe failures
2. **Rejection Sampling**: Reject traces where observe fails
3. **Importance Sampling**: Use σ.weight for reweighting
4. **MCMC**: Modify σ.exog, recompute affected counterfactuals

### 10. Minimal Complete Language

The absolute minimum for counterfactual reasoning:

```
e ::= x(a) | f(e₁,...,eₙ) | u
M ::= {x := φ(pa, u)}
P ::= model M where e
```

With just these three constructs and the evaluation rules, we can express:

- Any causal query (via counterfactual indexing)
- Any intervention (via regimes)
- Conditioning (via importance weighting in multiple runs)

This is the mathematical essence: **counterfactuals indexed by regime, evaluated lazily through structural equations with persistent exogenous randomness**.
